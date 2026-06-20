"""BPE-guided insertion for byte-level BPE tokenizer surgery.

The core rule is the Dorofeeva/GPT-OSS Ukrainian path: do not copy donor merge
chains. Simulate the target tokenizer's current BPE merge state, then add the
merge that is actually reachable under that ordering.
"""

from __future__ import annotations

from collections.abc import Callable


def merge_parts(merge) -> tuple[str, str] | None:
    """Return ``(left, right)`` for a tokenizer.json merge row."""
    if isinstance(merge, str):
        parts = merge.split()
    else:
        parts = list(merge)
    if len(parts) != 2:
        return None
    return str(parts[0]), str(parts[1])


def merge_like(left: str, right: str, template):
    """Create a merge row preserving the tokenizer's existing merge format."""
    if isinstance(template, str):
        return f"{left} {right}"
    return [left, right]


def build_merge_ranks(merges: list) -> dict[tuple[str, str], int]:
    """Map merge pairs to ranks."""
    ranks: dict[tuple[str, str], int] = {}
    for rank, merge in enumerate(merges):
        parts = merge_parts(merge)
        if parts is not None:
            ranks[parts] = rank
    return ranks


def simulate_bpe(byte_level_str: str, merge_ranks: dict[tuple[str, str], int]) -> list[str]:
    """Run greedy BPE over a byte-level vocab key with current merge ranks."""
    tokens = list(byte_level_str)
    if len(tokens) <= 1:
        return tokens

    while len(tokens) > 1:
        possible: list[tuple[int, int, tuple[str, str]]] = []
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            rank = merge_ranks.get(pair)
            if rank is not None:
                possible.append((rank, i, pair))
        if not possible:
            break
        _, pos, (left, right) = min(possible)
        tokens = tokens[:pos] + [left + right] + tokens[pos + 2:]
    return tokens


class SlotAllocator:
    """Allocate pre-freed token ids to newly inserted BPE vocab entries."""

    def __init__(self, free_ids: list[int]):
        self.free_ids = list(free_ids)
        self.index = 0

    @property
    def remaining(self) -> int:
        return len(self.free_ids) - self.index

    @property
    def used(self) -> int:
        return self.index

    def allocate(self) -> int:
        if self.index >= len(self.free_ids):
            raise RuntimeError("No free token ids left for BPE-guided insertion")
        token_id = int(self.free_ids[self.index])
        self.index += 1
        return token_id


def ensure_token_exists(
    byte_level_token: str,
    vocab: dict[str, int],
    merges: list,
    merge_ranks: dict[tuple[str, str], int],
    allocator: SlotAllocator,
    *,
    merge_template=None,
    on_add: Callable[[str, int, bool], None] | None = None,
    depth: int = 0,
    max_depth: int = 50,
    max_iterations: int = 30,
) -> tuple[bool, int]:
    """Ensure ``byte_level_token`` is a reachable one-id BPE token.

    Returns ``(created_final, added_count)``. ``created_final`` is ``True`` only
    when this call inserted ``byte_level_token`` itself; recursive intermediate
    insertions contribute to ``added_count`` but not to this flag.
    """
    if byte_level_token in vocab:
        return False, 0
    if len(byte_level_token) <= 1:
        return False, 0
    if depth > max_depth:
        return False, 0

    added = 0
    result = simulate_bpe(byte_level_token, merge_ranks)
    if len(result) == 1:
        return False, 0

    iteration = 0
    while len(result) > 2 and iteration < max_iterations:
        iteration += 1
        intermediate = result[0] + result[1]
        _, sub_added = ensure_token_exists(
            intermediate,
            vocab,
            merges,
            merge_ranks,
            allocator,
            merge_template=merge_template,
            on_add=on_add,
            depth=depth + 1,
            max_depth=max_depth,
            max_iterations=max_iterations,
        )
        added += sub_added

        if intermediate not in vocab and len(result) > 2:
            intermediate = result[-2] + result[-1]
            _, sub_added = ensure_token_exists(
                intermediate,
                vocab,
                merges,
                merge_ranks,
                allocator,
                merge_template=merge_template,
                on_add=on_add,
                depth=depth + 1,
                max_depth=max_depth,
                max_iterations=max_iterations,
            )
            added += sub_added
            if intermediate not in vocab:
                break

        result = simulate_bpe(byte_level_token, merge_ranks)

    if len(result) != 2:
        return False, added

    left, right = result
    token_id = allocator.allocate()
    vocab[byte_level_token] = token_id
    merge = merge_like(left, right, merge_template)
    merges.append(merge)
    merge_ranks[(left, right)] = len(merges) - 1
    if on_add is not None:
        on_add(byte_level_token, token_id, depth > 0)
    return True, added + 1


def verify_vocab_atomic(
    vocab: dict[str, int],
    merge_ranks: dict[tuple[str, str], int],
    *,
    tokens: set[str] | list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Verify that selected multi-character vocab keys BPE-simulate to themselves.

    When ``tokens`` is ``None``, every vocab key is checked. For tokenizer
    surgery validation, pass only newly inserted BPE nodes: removing donor slots
    can intentionally make some old, retained low-priority vocab entries
    unreachable, while the construction invariant is about inserted tokens.
    """
    broken = []
    checked = 0
    items = (
        ((token, vocab[token]) for token in tokens if token in vocab)
        if tokens is not None else vocab.items()
    )
    for token, token_id in items:
        if len(token) <= 1:
            continue
        checked += 1
        result = simulate_bpe(token, merge_ranks)
        if result != [token]:
            broken.append({
                "token": token,
                "token_id": int(token_id),
                "pieces": result[:20],
                "piece_count": len(result),
            })
    return {
        "checked": checked,
        "broken": len(broken),
        "ok": len(broken) == 0,
        "examples": broken[:50],
    }
