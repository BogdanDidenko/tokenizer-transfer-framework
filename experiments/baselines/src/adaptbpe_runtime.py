from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from tokenizers.models import BPE
from transformers import AutoTokenizer, PreTrainedTokenizerFast


def _pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    return set(zip(word, word[1:]))


class AdaptBPERuntimeTokenizer:
    """Generic byte-level BPE port of Balde et al.'s AdaptBPE runtime patch.

    The official implementation modifies the slow RoBERTa/BART tokenizer and
    initializes BPE with a recursive longest-substring cover over the appended
    vocabulary.  This class applies the same initialization rule to the pinned
    Nemotron/GPT-OSS fast-tokenizer pre-tokenizers, whose official code does
    not support those model families.
    """

    def __init__(self, base_source: str | Path, spec_path: str | Path):
        common = {
            "use_fast": True,
            "trust_remote_code": True,
            "local_files_only": Path(base_source).is_absolute(),
        }
        tokenizer_config_path = Path(base_source) / "tokenizer_config.json"
        tokenizer_config = (
            json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
            if tokenizer_config_path.exists()
            else {}
        )
        if tokenizer_config.get("tokenizer_class") == "TokenizersBackend":
            self.base = PreTrainedTokenizerFast.from_pretrained(
                base_source,
                **common,
            )
        else:
            self.base = AutoTokenizer.from_pretrained(
                base_source,
                **common,
            )
        self.spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
        tokenizer_json = json.loads(
            (Path(base_source) / "tokenizer.json").read_text(encoding="utf-8")
        )
        model = tokenizer_json["model"]
        original_base_vocab = {
            str(token): int(token_id)
            for token, token_id in model["vocab"].items()
        }
        self.ignore_merges = bool(model.get("ignore_merges", False))
        removed_token_ids = {
            int(token_id) for token_id in self.spec.get("removed_token_ids", [])
        }
        self.base_vocab = {
            token: token_id
            for token, token_id in original_base_vocab.items()
            if token_id not in removed_token_ids
        }
        self.merge_ranks: dict[tuple[str, str], int] = {}
        filtered_merges: list[tuple[str, str]] = []
        for rank, merge in enumerate(model.get("merges", [])):
            parts = merge.split() if isinstance(merge, str) else list(merge)
            if len(parts) == 2:
                left, right = str(parts[0]), str(parts[1])
                if (
                    left in self.base_vocab
                    and right in self.base_vocab
                    and left + right in self.base_vocab
                ):
                    self.merge_ranks.setdefault((left, right), rank)
                    filtered_merges.append((left, right))

        donor_tokens = [str(token) for token in self.spec["donor_model_tokens"]]
        replacement_ids = self.spec.get("replacement_token_ids")
        if replacement_ids is not None:
            replacement_ids = [int(token_id) for token_id in replacement_ids]
            if len(replacement_ids) != len(donor_tokens):
                raise ValueError(
                    "replacement_token_ids and donor_model_tokens must have equal length"
                )
            self.added_vocab = {
                token: token_id
                for token, token_id in zip(donor_tokens, replacement_ids)
                if token not in self.base_vocab
            }
        else:
            next_id = max(
                max(self.base_vocab.values(), default=-1),
                max((int(value) for value in self.base.all_special_ids), default=-1),
            ) + 1
            self.added_vocab = {
                token: next_id + index
                for index, token in enumerate(donor_tokens)
                if token not in self.base_vocab
            }
        if len(self.added_vocab) != len(donor_tokens):
            raise ValueError("AdaptBPE spec contains duplicate or retained donor tokens")
        self.full_vocab = {**self.base_vocab, **self.added_vocab}
        if len(set(self.full_vocab.values())) != len(self.full_vocab):
            raise ValueError("AdaptBPE spec assigns duplicate vocabulary IDs")
        self.standard_model = BPE(
            vocab=self.full_vocab,
            merges=filtered_merges,
            ignore_merges=self.ignore_merges,
        )
        self.added_token_trie: dict[str, dict] = {}
        for token in self.added_vocab:
            node = self.added_token_trie
            for character in token:
                node = node.setdefault(character, {})
            node[""] = {}

        # The official code adds ASCII letters, numbers, and Ġ to the search
        # dictionary.  For a writing-system transfer we use the equivalent
        # complete byte alphabet already present in a byte-level BPE vocab, so
        # every pre-tokenized byte string has a valid cover.
        helper_tokens = {
            token for token in self.base_vocab
            if len(token) == 1
        }
        self.adaptation_vocab = set(self.added_vocab) | helper_tokens
        self.adaptation_token_trie: dict[str, dict] = {}
        for token in self.adaptation_vocab:
            node = self.adaptation_token_trie
            for character in token:
                node = node.setdefault(character, {})
            node[""] = {}
        self._initialization_cache: dict[str, tuple[str, ...]] = {}
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

    def _has_added_substring(self, piece: str) -> bool:
        for start in range(len(piece)):
            node = self.added_token_trie
            for character in piece[start:]:
                node = node.get(character)
                if node is None:
                    break
                if "" in node:
                    return True
        return False

    def _longest_cover(self, piece: str) -> tuple[str, ...]:
        cached = self._initialization_cache.get(piece)
        if cached is not None:
            return cached

        occupied = [False] * len(piece)
        matches: dict[int, str] = {}
        while True:
            best: tuple[int, int, str] | None = None
            for start in range(len(piece)):
                if occupied[start]:
                    continue
                node = self.adaptation_token_trie
                for end in range(start, len(piece)):
                    if occupied[end]:
                        break
                    node = node.get(piece[end])
                    if node is None:
                        break
                    if "" in node:
                        length = end - start + 1
                        if (
                            best is None
                            or length > best[1]
                            or (length == best[1] and start < best[0])
                        ):
                            best = (start, length, piece[start:end + 1])
            if best is None:
                break
            start, length, candidate = best
            matches[start] = candidate
            for index in range(start, start + length):
                occupied[index] = True

        if matches and all(occupied):
            initialized = tuple(matches[index] for index in sorted(matches))
        else:
            initialized = tuple(piece)
        self._initialization_cache[piece] = initialized
        return initialized

    def _bpe(self, piece: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(piece)
        if cached is not None:
            return cached
        if self.ignore_merges and piece in self.full_vocab:
            result = (piece,)
            self._bpe_cache[piece] = result
            return result
        if not self._has_added_substring(piece):
            result = tuple(token.value for token in self.standard_model.tokenize(piece))
            self._bpe_cache[piece] = result
            return result

        word = self._longest_cover(piece)
        pairs = _pairs(word)
        while pairs:
            bigram = min(
                pairs,
                key=lambda pair: self.merge_ranks.get(pair, float("inf")),
            )
            if bigram not in self.merge_ranks:
                break
            first, second = bigram
            new_word: list[str] = []
            index = 0
            while index < len(word):
                try:
                    match = word.index(first, index)
                except ValueError:
                    new_word.extend(word[index:])
                    break
                new_word.extend(word[index:match])
                index = match
                if (
                    word[index] == first
                    and index < len(word) - 1
                    and word[index + 1] == second
                ):
                    new_word.append(first + second)
                    index += 2
                else:
                    new_word.append(word[index])
                    index += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _pairs(word)

        missing = [token for token in word if token not in self.full_vocab]
        if missing:
            raise RuntimeError(
                f"AdaptBPE simulation produced tokens outside the expanded vocab: {missing[:5]}"
            )
        self._bpe_cache[piece] = word
        return word

    def _encode_one(self, text: str, add_special_tokens: bool) -> list[int]:
        tokens: list[str] = []
        for piece, _ in self.base.backend_tokenizer.pre_tokenizer.pre_tokenize_str(text):
            tokens.extend(self._bpe(piece))
        ids = [self.full_vocab[token] for token in tokens]
        if add_special_tokens:
            special_count = int(self.base.num_special_tokens_to_add(pair=False))
            if special_count:
                raise NotImplementedError(
                    "AdaptBPE counting wrapper currently supports causal "
                    "tokenizers that add no per-sequence special tokens; "
                    f"this tokenizer adds {special_count}."
                )
        return ids

    def __call__(
        self,
        texts: str | Iterable[str],
        *,
        add_special_tokens: bool = True,
        padding: bool = False,
        truncation: bool = False,
        **_: Any,
    ) -> dict[str, list[list[int]] | list[int]]:
        if padding or truncation:
            raise ValueError("AdaptBPE counting wrapper does not pad or truncate")
        if isinstance(texts, str):
            return {
                "input_ids": self._encode_one(texts, add_special_tokens),
            }
        return {
            "input_ids": [
                self._encode_one(text, add_special_tokens)
                for text in texts
            ],
        }
