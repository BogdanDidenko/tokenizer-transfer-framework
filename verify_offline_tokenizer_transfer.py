"""Offline verification for the tokenizer transfer framework.

Checks syntax, imports, and unit behaviour that need no network or models:
byte-level round-trip, script classification, donor loading, analyze/select on
a synthetic byte-level BPE tokenizer, unsafe-surface detection, and that
SentencePiece backends are analysed/selected but refused by adapt_tokenizer.
"""
import glob, sys, tempfile, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 1) Syntax check every package module.
files = sorted(glob.glob(str(ROOT / 'tokenizer_transfer_framework' / '*.py')))
for f in files:
    compile(open(f, encoding='utf-8').read(), f, 'exec')
print("syntax: OK (%d files)" % len(files))

# 2) Import the package.
sys.path.insert(0, str(ROOT))
import tokenizer_transfer_framework as ttf
print("import: OK, version", ttf.__version__)

# 3) Byte-level roundtrip (reference algorithm).
for s in [" привіт", "BRCA1", " hello", "Україна"]:
    bl = ttf.encode_to_byte_level(s)
    assert ttf.decode_byte_level(bl) == s, (s, bl)
print("byte-level roundtrip: OK")

# 4) Script classification.
assert ttf.classify_scripts("привіт") == {"Cyrillic"}
assert "Latin" in ttf.classify_scripts("BRCA1")
assert "Han" in ttf.classify_scripts("中文")
print("script classification: OK")

# 5) Donor marker conversion + load_donor_tokens from a surface list.
assert ttf.donor_marker_to_raw_space("▁привіт") == " привіт"
toks = ttf.load_donor_tokens(["BRCA1", "TP53", "x"], keep=ttf.make_script_predicate({"Latin"}), min_surface_len=2)
assert [t.surface for t in toks] == ["BRCA1", "TP53"], toks
print("donor loading: OK (%d kept)" % len(toks))

# 6) analyze + select on a tiny synthetic byte-level BPE tokenizer.json (no network).
def bl(s):
    return ttf.encode_to_byte_level(s)
vocab = {}
nid = 0
for ch in set("".join(bl(c) for c in ["a"," ","中","文","ä","BRCA1"])):
    vocab[ch] = nid; nid += 1
for w in ["中", "文", "中文", "ä"]:
    k = bl(w)
    if k not in vocab:
        vocab[k] = nid; nid += 1
data = {
    "version": "1.0",
    "added_tokens": [],
    "normalizer": None,
    "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
    "post_processor": None,
    "decoder": {"type": "ByteLevel"},
    "model": {"type": "BPE", "vocab": vocab, "merges": [[bl("中"), bl("文")]]},
}
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "tokenizer.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    rep = ttf.analyze_tokenizer(str(p))
    assert rep.is_byte_level_bpe, rep.family
    assert rep.removable_count >= 1, rep.to_dict()
    man = ttf.select_replacement_slots(str(p), {"Han": "all"})
    assert man.slot_budget >= 1, man.report()
    assert man.merge_positions_available
    # The merged token 中文 should report a merge position.
    han_slots = [s for s in man.slots if "Han" in s.scripts]
    assert any(s.merge_positions for s in han_slots), [s.merge_positions for s in han_slots]
print("analyze/select on synthetic byte-level BPE: OK (%d slots)" % man.slot_budget)

# 7) Special-token donor insertion on a synthetic HF-loadable byte-level BPE
# tokenizer. This is the bio/gene-tokenizer path: donor symbols do not need a
# BPE merge path, but must still encode to exactly one assigned id.
try:
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast
except ImportError:
    print("special donor-token insertion: skipped (tokenizers/transformers missing)")
else:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        from tokenizers import decoders, models, pre_tokenizers

        tok = Tokenizer(models.BPE(
            vocab=vocab,
            merges=[(bl("中"), bl("文"))],
            unk_token=None,
        ))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        hf = PreTrainedTokenizerFast(
            tokenizer_object=tok,
            bos_token="<s>",
            eos_token="</s>",
            unk_token="<unk>",
        )
        base_dir = root / "base"
        hf.save_pretrained(base_dir)
        man = ttf.select_replacement_slots(str(base_dir), {"Han": 1})
        result = ttf.adapt_tokenizer(
            str(base_dir),
            ["BRCA1"],
            man,
            out_dir=root / "special_out",
            donor_tokens_as_special=True,
        )
        rep = result.replacements[0]
        ids = result.tokenizer.encode("BRCA1", add_special_tokens=False)
        assert ids == [rep.new_token_id], (ids, rep)
        patched = json.loads((root / "special_out" / "tokenizer.json").read_text())
        row = next(
            at for at in patched["added_tokens"]
            if at.get("content") == "BRCA1" and int(at.get("id")) == rep.new_token_id
        )
        assert row["special"] is True, row
        assert result.info["donor_tokens_as_special"] is True, result.info
        print("special donor-token insertion: OK")

# 8) Unsafe-surface detection for validation exclusions.
assert ttf.is_unsafe_surface("ok")[0] is False
assert ttf.is_unsafe_surface("a�b")[0] is True
print("unsafe-surface detection: OK")

# 9) SentencePiece-style backend: analyze/select work, adapt refuses. Use a
# real Unigram-style list vocab shape here, because many Gemma/SentencePiece
# tokenizer.json files store vocab as [[token, score], ...], not a dict.
sp_data = {
    "version": "1.0", "added_tokens": [], "normalizer": None,
    "pre_tokenizer": {"type": "Metaspace", "replacement": "▁"},
    "decoder": {"type": "Metaspace", "replacement": "▁"},
    "model": {"type": "Unigram", "vocab": [["▁中文", -1.0], ["a", -2.0], ["▁привіт", -3.0]], "unk_id": 0},
}
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "tokenizer.json"
    p.write_text(json.dumps(sp_data, ensure_ascii=False), encoding="utf-8")
    rep = ttf.analyze_tokenizer(str(p))
    assert rep.is_sentencepiece_like, rep.family
    man = ttf.select_replacement_slots(str(p), {"Han": "all"})
    raised = False
    try:
        ttf.adapt_tokenizer(str(p), ["x"], man, out_dir=str(Path(d) / "out"))
    except NotImplementedError as e:
        raised = True
        assert "byte-level" in str(e)
    assert raised, "adapt_tokenizer must refuse SentencePiece backends"
print("sentencepiece analyze/select OK, adapt raises NotImplementedError: OK")

print("\nOFFLINE VERIFICATION PASSED")
