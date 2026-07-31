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
boundary_toks = ttf.load_donor_tokens({"на": 10, "▁на": 11}, min_surface_len=2)
assert [t.raw_text for t in boundary_toks] == ["на", " на"], boundary_toks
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

        # BPE-guided insertion is the natural-language path. It must create
        # real vocab keys and merge rows, not pin donor surfaces via
        # added_tokens.
        byte_vocab = {ch: i for i, ch in enumerate(ttf.BYTE2UNI.values())}
        bpe_merges = []
        next_id = len(byte_vocab)
        for codepoint in range(0x4E00, 0x4E00 + 80):
            key = bl(chr(codepoint))
            if len(key) >= 2:
                intermediate = key[0] + key[1]
                if intermediate not in byte_vocab:
                    byte_vocab[intermediate] = next_id
                    next_id += 1
                    bpe_merges.append((key[0], key[1]))
            if key not in byte_vocab:
                byte_vocab[key] = next_id
                next_id += 1
                if len(key) == 2:
                    bpe_merges.append((key[0], key[1]))
                elif len(key) >= 3:
                    bpe_merges.append((key[:-1], key[-1]))

        bpe_tok = Tokenizer(models.BPE(
            vocab=byte_vocab,
            merges=bpe_merges,
            unk_token=None,
        ))
        bpe_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        bpe_tok.decoder = decoders.ByteLevel()
        bpe_hf = PreTrainedTokenizerFast(
            tokenizer_object=bpe_tok,
            bos_token="<s>",
            eos_token="</s>",
            unk_token="<unk>",
        )
        bpe_base_dir = root / "bpe_base"
        bpe_hf.save_pretrained(bpe_base_dir)
        bpe_manifest = ttf.select_replacement_slots(str(bpe_base_dir), {"Han": 39})
        bpe_result = ttf.adapt_tokenizer(
            str(bpe_base_dir),
            [" привіт", " Україна", " мовлення"],
            bpe_manifest,
            out_dir=root / "bpe_guided_out",
            insertion="bpe_guided",
        )
        assert bpe_result.inserted >= 1, bpe_result.info
        patched = json.loads((root / "bpe_guided_out" / "tokenizer.json").read_text())
        added_contents = {at.get("content") for at in patched.get("added_tokens", [])}
        for rep in bpe_result.replacements:
            ids = bpe_result.tokenizer.encode(rep.raw_text, add_special_tokens=False)
            assert ids == [rep.new_token_id], (rep.raw_text, ids, rep)
            assert rep.model_token in patched["model"]["vocab"], rep
            assert rep.raw_text not in added_contents, rep
        assert bpe_result.info["insertion"] == "bpe_guided", bpe_result.info
        assert bpe_result.info["donor_order"] == "as_provided", bpe_result.info
        assert bpe_result.replacements[0].raw_text == "привіт", bpe_result.replacements
        assert bpe_result.info["bpe_tokens_inserted_total"] >= bpe_result.inserted
        assert bpe_result.info["inserted_bpe_atomic_validation"]["ok"], bpe_result.info
        assert bpe_result.info[
            "operational_donor_surface_validation_default"
        ]["ok"], bpe_result.info
        assert bpe_result.info[
            "operational_donor_surface_validation_ignore_merges_false"
        ]["ok"], bpe_result.info
        assert (
            bpe_result.info["strict_inserted_graph_simulation"]["protocol"]
            == (
                "pure-Python greedy merge-graph simulation; this does "
                "not call Tokenizer.encode"
            )
        ), bpe_result.info
        print("BPE-guided donor-token insertion: OK (%d donor surfaces, %d BPE nodes)" % (
            bpe_result.inserted,
            bpe_result.info["bpe_tokens_inserted_total"],
        ))

        base_rebuild_manifest = ttf.select_replacement_slots(str(bpe_base_dir), {"Han": 6})
        base_rebuild_result = ttf.adapt_tokenizer(
            str(bpe_base_dir),
            ["на"],
            base_rebuild_manifest,
            out_dir=root / "bpe_guided_base_rebuild_out",
            insertion="bpe_guided",
            target_script_base_rebuild="cyrillic",
            target_script_base_letters=["н", "а"],
        )
        assert base_rebuild_result.info["base_rebuild"]["tokens_inserted"] == 5
        assert base_rebuild_result.inserted == 1
        rep = base_rebuild_result.replacements[0]
        assert rep.raw_text == "на"
        ids = base_rebuild_result.tokenizer.encode("на", add_special_tokens=False)
        assert ids == [rep.new_token_id], (ids, rep)
        assert base_rebuild_result.info["bpe_tokens_inserted_total"] == 6
        print("Cyrillic base rebuild before BPE-guided insertion: OK")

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
