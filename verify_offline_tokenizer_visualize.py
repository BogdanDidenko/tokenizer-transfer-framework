"""Offline verification for the tokenizer-analysis visualization API.

Checks that ``visualize_tokenizer_analysis`` imports, runs on a synthetic
byte-level BPE tokenizer and on a bare ``TokenizerReport``, and produces a
figure/axes/table structure. No network, no models, no image assertions.

Forces a headless matplotlib backend so it runs in CI / a plain terminal.
"""
import json
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: no display required

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import tokenizer_transfer_framework as ttf  # noqa: E402


def _records(table) -> list:
    """Rows as a list of dicts, whether table is a DataFrame or a list."""
    if isinstance(table, list):
        return table
    return table.to_dict(orient="records")


def _column(table, name) -> list:
    """Values of one column, whether table is a DataFrame or a list of dicts."""
    return [row[name] for row in _records(table)]


def _synthetic_byte_level_tokenizer_json(d: Path) -> Path:
    """Write a tiny multi-script byte-level BPE tokenizer.json."""
    bl = ttf.encode_to_byte_level
    vocab: dict[str, int] = {}
    nid = 0
    seed = ["a", "b", " ", "中", "文", "ä", "п", "р", "и"]
    for ch in sorted(set("".join(bl(c) for c in seed))):
        vocab[ch] = nid
        nid += 1
    for w in ["中", "文", "中文", "ä", "при", "ab"]:
        k = bl(w)
        if k not in vocab:
            vocab[k] = nid
            nid += 1
    data = {
        "version": "1.0",
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
        "post_processor": None,
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab, "merges": [[bl("中"), bl("文")]]},
    }
    p = d / "tokenizer.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return p


# 1) Syntax check the new module.
viz_file = ROOT / "tokenizer_transfer_framework" / "visualize.py"
compile(viz_file.read_text(encoding="utf-8"), str(viz_file), "exec")
print("syntax: OK")

# 2) Public exports are present.
for name in [
    "visualize_tokenizer_analysis",
    "visualise_tokenizer_analysis",
    "tokenizer_examples_dataframe",
    "TokenizerVisualization",
]:
    assert hasattr(ttf, name), f"missing export: {name}"
assert ttf.visualise_tokenizer_analysis is ttf.visualize_tokenizer_analysis
print("exports: OK")

# 3) Visualize from a live (synthetic) tokenizer source.
with tempfile.TemporaryDirectory() as tmp:
    p = _synthetic_byte_level_tokenizer_json(Path(tmp))

    viz = ttf.visualize_tokenizer_analysis(str(p), show=False)

    # Figure + axes structure.
    assert viz.figure is not None
    assert len(viz.axes) >= 4, f"expected >=4 axes, got {len(viz.axes)}"

    # Report passthrough.
    assert isinstance(viz.report, ttf.TokenizerReport)
    assert viz.report.is_byte_level_bpe, viz.report.family

    # Summary table has the key fields.
    summary_fields = _column(viz.summary_table, "field")
    for needed in ["Family", "Byte-level BPE", "vocab_size", "removable tokens"]:
        assert needed in summary_fields, (needed, summary_fields)

    # Script + removable tables sorted descending by count.
    counts = _column(viz.script_table, "tokens")
    assert counts == sorted(counts, reverse=True), counts

    # Example tokens exist and carry the documented columns.
    ex = _records(viz.examples_table)
    assert len(ex) >= 1, "expected example tokens from a live tokenizer"
    for col in ["script", "token_id", "token", "decoded", "scripts", "status", "reason"]:
        assert col in ex[0], (col, ex[0])
    # Han tokens should be flagged removable under the default policy.
    han = [r for r in ex if r["script"] == "Han"]
    assert han and any(r["status"] == "removable" for r in han), han
    print("live-source visualization: OK (%d example tokens)" % len(ex))

    # 4) Strict pandas table helper works on the same source.
    try:
        import pandas as pd  # noqa: F401
        df = ttf.tokenizer_examples_dataframe(str(p))
        assert df.shape[0] == len(ex), (df.shape, len(ex))
        print("tokenizer_examples_dataframe: OK")
    except ImportError:
        print("tokenizer_examples_dataframe: skipped (pandas not installed)")

    # 5) Visualize from a bare TokenizerReport: charts work, examples skipped.
    report = ttf.analyze_tokenizer(str(p))
    viz2 = ttf.visualize_tokenizer_analysis(report, show=False)
    assert viz2.figure is not None
    assert len(viz2.axes) >= 4
    assert len(_records(viz2.examples_table)) == 0
    assert any("Example-token table skipped" in n for n in viz2.notes), viz2.notes
    print("report-only visualization: OK")

# Clean up figures.
matplotlib.pyplot.close("all")
print("\nVISUALIZATION OFFLINE VERIFICATION PASSED")
