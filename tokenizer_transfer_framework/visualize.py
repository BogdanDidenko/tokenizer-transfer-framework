"""Notebook-friendly visualization for :func:`analyze_tokenizer` output.

``visualize_tokenizer_analysis`` turns the structured :class:`TokenizerReport`
(plus, when a live tokenizer is available, example vocab tokens) into a clean,
workshop-ready figure: compact summary cards, a writing-system distribution
(donut and sorted bar), a removable-token distribution bar, and a table of
example tokens grouped by writing system.

Design goals:
  * matplotlib + pandas only, no seaborn or plotly,
  * works inline in Jupyter / Colab and returns a structured result for tests,
  * degrades gracefully when pandas is absent (tables become lists of dicts),
  * never requires network access on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .analyze import analyze_tokenizer
from .loading import load_tokenizer
from .scripts import (
    DEFAULT_PROTECTED_SCRIPTS,
    DEFAULT_REMOVABLE_SCRIPTS,
    SPECIAL_LIKE,
    classify_vocab,
)
from .types import TokenizerReport


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass
class TokenizerVisualization:
    """Structured result of :func:`visualize_tokenizer_analysis`.

    Attributes:
        report: the underlying :class:`TokenizerReport`.
        figure: the matplotlib ``Figure`` holding summary + charts.
        summary_table / script_table / removable_table / examples_table:
            either pandas ``DataFrame`` objects (when pandas is installed) or
            plain ``list[dict]`` fallbacks carrying the same rows.
        notes: short human-readable notes about what could / could not be shown.
    """

    report: TokenizerReport
    figure: Any
    summary_table: Any
    script_table: Any
    removable_table: Any
    examples_table: Any
    notes: list[str] = field(default_factory=list)

    @property
    def axes(self) -> list:
        """All axes on the figure (convenience for inspection / testing)."""
        return list(self.figure.axes) if self.figure is not None else []

    def __repr__(self) -> str:  # keep notebook reprs compact, not a Figure dump
        n_examples = (
            len(self.examples_table)
            if isinstance(self.examples_table, list)
            else int(getattr(self.examples_table, "shape", [0])[0])
        )
        return (
            "TokenizerVisualization("
            f"source={self.report.source!r}, family={self.report.family!r}, "
            f"axes={len(self.axes)}, examples={n_examples})"
        )


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def visualize_tokenizer_analysis(
    tokenizer_report_or_source: Any,
    *,
    protected_scripts=DEFAULT_PROTECTED_SCRIPTS,
    removable_scripts=DEFAULT_REMOVABLE_SCRIPTS,
    max_examples_per_script: int = 4,
    top_scripts: int = 10,
    figsize: tuple[float, float] = (12.0, 14.5),
    show: bool = True,
    title: str | None = None,
) -> TokenizerVisualization:
    """Visualize what :func:`analyze_tokenizer` reports about a tokenizer.

    Args:
        tokenizer_report_or_source: either an existing :class:`TokenizerReport`,
            or anything :func:`analyze_tokenizer` accepts (a tokenizer object, a
            Hugging Face id, a saved directory, or a ``tokenizer.json`` path).
            When a live source is given, example vocab tokens are also shown;
            when only a report is given, the example-token table is skipped with
            a note (the report carries counts, not individual tokens).
        protected_scripts / removable_scripts: writing-system policy, forwarded
            to :func:`analyze_tokenizer` / :func:`classify_vocab` so the picture
            matches the policy you intend to use.
        max_examples_per_script: example tokens to show per writing system.
        top_scripts: keep this many largest scripts in the donut; the rest are
            grouped into an "Other" slice.
        figsize: figure size in inches.
        show: when True, display the example/summary tables inline if IPython is
            available (the figure itself renders via the notebook backend).
        title: optional figure suptitle; defaults to the tokenizer source.

    Returns:
        A :class:`TokenizerVisualization` with the figure and the tables.

    Raises:
        ImportError: if matplotlib is not installed (it is required for the
            charts). Pandas is optional; without it the tables are lists of
            dicts. Use :func:`tokenizer_examples_dataframe` for a strict
            pandas-only table helper.
    """
    plt = _require_matplotlib()

    # 1) Obtain the report (and, when possible, the classified vocab rows).
    report, classified, notes = _resolve_report(
        tokenizer_report_or_source,
        protected_scripts=protected_scripts,
        removable_scripts=removable_scripts,
    )

    # 2) Build the row tables (script_counts, removable_script_counts, examples).
    summary_rows = _summary_rows(report)
    script_rows = _counts_to_rows(report.script_counts, "script", "tokens")
    removable_rows = _counts_to_rows(
        report.removable_script_counts, "script", "removable_tokens"
    )
    example_rows = _example_rows(
        classified,
        protected_scripts=frozenset(protected_scripts),
        removable_scripts=frozenset(removable_scripts),
        max_per_script=max_examples_per_script,
    )
    if classified is None:
        notes.append(
            "Example-token table skipped: pass a tokenizer id/path/object "
            "(not just a TokenizerReport) to list individual tokens."
        )

    # 3) Lay out the figure: summary card, donut, sorted bars.
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(
        nrows=3, ncols=2, height_ratios=[1.05, 1.25, 1.0],
        hspace=0.85, wspace=0.25,
    )
    ax_summary = fig.add_subplot(gs[0, :])
    ax_donut = fig.add_subplot(gs[1, 0])
    ax_script_bar = fig.add_subplot(gs[1, 1])
    ax_removable_bar = fig.add_subplot(gs[2, :])

    _draw_summary_card(ax_summary, summary_rows)
    _draw_donut(ax_donut, report.script_counts, top=top_scripts)
    _draw_barh(
        ax_script_bar, report.script_counts,
        title="Writing systems by token count", color="#3b7dd8", top=14,
    )
    _draw_barh(
        ax_removable_bar, report.removable_script_counts,
        title="Removable tokens by writing system", color="#d8743b", top=14,
    )

    fig.suptitle(
        title or f"Tokenizer analysis — {report.source}",
        fontsize=14, fontweight="bold",
    )

    # 4) Wrap tables (pandas when present, else list-of-dicts) and assemble.
    viz = TokenizerVisualization(
        report=report,
        figure=fig,
        summary_table=_wrap_table(summary_rows),
        script_table=_wrap_table(script_rows),
        removable_table=_wrap_table(removable_rows),
        examples_table=_wrap_table(example_rows),
        notes=notes,
    )

    if show:
        _maybe_display(viz)
    return viz


# Spelling-friendly alias.
visualise_tokenizer_analysis = visualize_tokenizer_analysis


def tokenizer_examples_dataframe(
    tokenizer_source: Any,
    *,
    protected_scripts=DEFAULT_PROTECTED_SCRIPTS,
    removable_scripts=DEFAULT_REMOVABLE_SCRIPTS,
    max_examples_per_script: int = 4,
):
    """Return a pandas DataFrame of example tokens grouped by writing system.

    This is the strict table helper: it requires both a live tokenizer source
    (not a bare report) and pandas. It raises a clear ImportError if pandas is
    missing, rather than degrading to a list of dicts.
    """
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - dependency hint
        raise ImportError(
            "tokenizer_examples_dataframe requires pandas. Install it with: "
            "pip install pandas (or use visualize_tokenizer_analysis, whose "
            "tables degrade to plain lists of dicts without pandas)."
        ) from exc

    loaded = load_tokenizer(tokenizer_source)
    classified = classify_vocab(
        loaded.vocab,
        is_byte_level=loaded.is_byte_level,
        protected_scripts=protected_scripts,
        removable_scripts=removable_scripts,
    )
    rows = _example_rows(
        classified,
        protected_scripts=frozenset(protected_scripts),
        removable_scripts=frozenset(removable_scripts),
        max_per_script=max_examples_per_script,
    )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Report / classification resolution
# --------------------------------------------------------------------------- #
def _resolve_report(
    obj: Any, *, protected_scripts, removable_scripts
) -> tuple[TokenizerReport, "list[dict] | None", list[str]]:
    """Return ``(report, classified_rows_or_None, notes)`` for any input."""
    notes: list[str] = []
    if isinstance(obj, TokenizerReport):
        return obj, None, notes

    report = analyze_tokenizer(
        obj,
        protected_scripts=protected_scripts,
        removable_scripts=removable_scripts,
    )
    classified: list[dict] | None
    try:
        loaded = load_tokenizer(obj)
        classified = classify_vocab(
            loaded.vocab,
            is_byte_level=loaded.is_byte_level,
            protected_scripts=protected_scripts,
            removable_scripts=removable_scripts,
        )
    except Exception as exc:  # pragma: no cover - defensive, keep charts working
        classified = None
        notes.append(f"Could not classify vocab for example tokens: {exc}")
    return report, classified, notes


# --------------------------------------------------------------------------- #
# Row builders
# --------------------------------------------------------------------------- #
def _summary_rows(report: TokenizerReport) -> list[dict]:
    """Compact label/value pairs for the summary card."""
    def yn(flag: bool) -> str:
        return "yes" if flag else "no"

    return [
        {"field": "Source", "value": _shorten(report.source, 46)},
        {"field": "Family", "value": report.family or "unknown"},
        {"field": "Model type", "value": report.model_type or "—"},
        {"field": "Byte-level BPE", "value": yn(report.is_byte_level_bpe)},
        {"field": "SentencePiece-like", "value": yn(report.is_sentencepiece_like)},
        {"field": "len(tokenizer)", "value": f"{report.len_tokenizer:,}"},
        {"field": "vocab_size", "value": f"{report.vocab_size:,}"},
        {"field": "model vocab entries", "value": f"{report.model_vocab_entries:,}"},
        {"field": "merges", "value": f"{report.merges_count:,}"},
        {"field": "special tokens", "value": f"{report.num_special_tokens:,}"},
        {"field": "added tokens", "value": f"{report.num_added_tokens:,}"},
        {"field": "removable tokens", "value": f"{report.removable_count:,}"},
        {"field": "protected tokens", "value": f"{report.protected_count:,}"},
    ]


def _counts_to_rows(counts: dict, key_name: str, value_name: str) -> list[dict]:
    """Sort a ``{label: count}`` map descending into table rows."""
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{key_name: str(k), value_name: int(v)} for k, v in items]


def _example_rows(
    classified: "list[dict] | None",
    *,
    protected_scripts: frozenset[str],
    removable_scripts: frozenset[str],
    max_per_script: int,
) -> list[dict]:
    """Pick a few representative tokens per writing system, grouped by script."""
    if not classified:
        return []

    # Group rows by primary script.
    by_script: dict[str, list[dict]] = {}
    for row in classified:
        by_script.setdefault(row["primary_script"], []).append(row)

    # Largest scripts first; within a script prefer removable then protected so
    # students see both sides of the policy.
    ordered_scripts = sorted(
        by_script, key=lambda s: (-len(by_script[s]), s)
    )

    rows: list[dict] = []
    for script in ordered_scripts:
        members = by_script[script]
        members.sort(key=lambda r: (not r["removable"], r["token_id"]))
        for row in members[:max_per_script]:
            rows.append({
                "script": script,
                "token_id": row["token_id"],
                "token": _shorten(row["token"], 24),
                "decoded": _shorten(row["decoded"], 24),
                "scripts": row["scripts"],
                "status": _status(row),
                "reason": _reason(row, protected_scripts, removable_scripts),
            })
    return rows


def _status(row: dict) -> str:
    if row["removable"]:
        return "removable"
    if row["protected"]:
        return "protected"
    return "kept"


def _reason(
    row: dict, protected_scripts: frozenset[str], removable_scripts: frozenset[str]
) -> str:
    """Short, workshop-readable explanation of a token's status."""
    decoded = row["decoded"]
    if SPECIAL_LIKE.match(decoded):
        return "special / reserved token"
    primary = row["primary_script"]
    if row["removable"]:
        return f"{primary} is in the removable set"
    if row["protected"]:
        if primary in protected_scripts:
            return f"{primary} is a protected writing system"
        return "protected (special-like surface)"
    if row.get("common_class"):
        return f"{row['common_class']} token; kept as shared tokenizer infrastructure"
    return f"{primary} is neither protected nor removable"


# --------------------------------------------------------------------------- #
# Matplotlib drawing helpers
# --------------------------------------------------------------------------- #
def _draw_summary_card(ax, summary_rows: list[dict]) -> None:
    ax.axis("off")
    ax.text(
        0.0, 1.0, "Tokenizer summary",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="top",
    )
    if not summary_rows:
        ax.text(0.5, 0.5, "no summary available", ha="center", va="center")
        return

    cells = [[r["field"], str(r["value"])] for r in summary_rows]
    table = ax.table(
        cellText=cells,
        colLabels=["field", "value"],
        cellLoc="left",
        colLoc="left",
        bbox=[0.0, 0.0, 1.0, 0.86],
        colWidths=[0.42, 0.58],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.25)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if r == 0:
            cell.set_facecolor("#2f4b7c")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f4f6fb")


def _draw_donut(ax, counts: dict, *, top: int) -> None:
    ax.set_title("Writing-system distribution", fontsize=12, fontweight="bold")
    items = _top_with_other(counts, top=top)
    if not items:
        ax.axis("off")
        ax.text(0.5, 0.5, "no classified tokens", ha="center", va="center")
        return

    labels = [k for k, _ in items]
    sizes = [v for _, v in items]
    wedges, _texts, autotexts = ax.pie(
        sizes,
        labels=None,
        autopct=lambda pct: f"{pct:.0f}%" if pct >= 4 else "",
        pctdistance=0.78,
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.42, "edgecolor": "white"},
    )
    for t in autotexts:
        t.set_fontsize(8)
    total = sum(sizes)
    ax.legend(
        wedges,
        [f"{lab} ({val:,})" for lab, val in items],
        title=f"{total:,} tokens",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=2,
        fontsize=8,
        title_fontsize=9,
        frameon=False,
    )
    ax.set_aspect("equal")


def _draw_barh(ax, counts: dict, *, title: str, color: str, top: int | None = None) -> None:
    ax.set_title(title, fontsize=12, fontweight="bold")
    raw_items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if top is not None and len(raw_items) > top:
        shown = raw_items[:top]
        other = sum(int(v) for _, v in raw_items[top:])
        if other:
            shown.append(("Other", other))
        raw_items = shown
    items = sorted(raw_items, key=lambda kv: (kv[1], kv[0]))  # asc for barh
    if not items:
        ax.axis("off")
        ax.text(0.5, 0.5, "none", ha="center", va="center")
        return

    labels = [_shorten(str(k), 22) for k, _ in items]
    values = [int(v) for _, v in items]
    ypos = range(len(labels))
    bars = ax.barh(list(ypos), values, color=color)
    ax.set_yticks(list(ypos))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("tokens", fontsize=9)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    span = max(values) or 1
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width() + span * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value:,}",
            va="center", fontsize=8,
        )
    ax.margins(x=0.12)


def _top_with_other(counts: dict, *, top: int) -> list[tuple[str, int]]:
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    items = [(str(k), int(v)) for k, v in items if v]
    if len(items) <= top:
        return items
    head = items[:top]
    other = sum(v for _, v in items[top:])
    if other:
        head.append(("Other", other))
    return head


# --------------------------------------------------------------------------- #
# Table wrapping + notebook display
# --------------------------------------------------------------------------- #
def _wrap_table(rows: list[dict]):
    """Return a pandas DataFrame when available, else the rows unchanged."""
    try:
        import pandas as pd
    except ImportError:
        return rows
    return pd.DataFrame(rows)


def _maybe_display(viz: TokenizerVisualization) -> None:
    try:
        from IPython.display import display
    except Exception:  # not in a notebook; nothing to do
        return
    # Only auto-display DataFrames; plain lists are left for the caller.
    for table in (viz.summary_table, viz.examples_table):
        if _is_dataframe(table) and len(table) > 0:
            display(table)


def _is_dataframe(obj: Any) -> bool:
    return type(obj).__name__ == "DataFrame" and hasattr(obj, "shape")


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - dependency hint
        raise ImportError(
            "visualize_tokenizer_analysis requires matplotlib. Install it with: "
            "pip install matplotlib"
        ) from exc
    return plt


def _shorten(text: str, limit: int) -> str:
    text = str(text)
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"
