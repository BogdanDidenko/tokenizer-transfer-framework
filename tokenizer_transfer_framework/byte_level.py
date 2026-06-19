"""GPT-2 style byte-level encoding helpers.

These are the exact byte<->unicode maps used by byte-level BPE tokenizers
(GPT-2, Llama-3, Nemotron, GPT-OSS). The implementation matches the reference
algorithm used across the workshop tokenizer scripts so that decoded token
strings line up byte-for-byte with what the fast tokenizer stores in its vocab.
"""

from __future__ import annotations


def get_byte2uni() -> dict[int, str]:
    """Return the GPT-2 byte -> printable-unicode-char mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b)
            cs.append(2 ** 8 + n)
            n += 1
    cs = [chr(c) for c in cs]
    return dict(zip(bs, cs))


BYTE2UNI = get_byte2uni()
UNI2BYTE = {u: b for b, u in BYTE2UNI.items()}


def encode_to_byte_level(text: str) -> str:
    """Encode a normal Python string into a byte-level BPE vocab key."""
    return "".join(BYTE2UNI[b] for b in text.encode("utf-8"))


def decode_byte_level(token_str: str) -> str:
    """Decode a byte-level BPE vocab key back into a Python string.

    Bytes that do not form valid UTF-8 are rendered with the U+FFFD
    replacement character (``errors="replace"``); callers that care about
    safe round-tripping should inspect the result for U+FFFD.
    """
    byte_array = bytearray()
    for char in token_str:
        if char in UNI2BYTE:
            byte_array.append(UNI2BYTE[char])
        else:
            byte_array.extend(char.encode("utf-8"))
    return byte_array.decode("utf-8", errors="replace")


def byte_level_is_clean(token_str: str) -> bool:
    """True if a byte-level key decodes to valid UTF-8 without replacement."""
    byte_array = bytearray()
    for char in token_str:
        if char in UNI2BYTE:
            byte_array.append(UNI2BYTE[char])
        else:
            byte_array.extend(char.encode("utf-8"))
    try:
        byte_array.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False
