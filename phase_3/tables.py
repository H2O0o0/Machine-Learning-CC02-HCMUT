"""Tiny markdown / LaTeX table writers (no tabulate / jinja2 needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _fmt(v, floatfmt):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if isinstance(v, (float, np.floating)):
        return floatfmt.format(v)
    return str(v)


def _best_mask(df, highlight):
    """Boolean frame marking the max (or min) of each numeric column."""
    mask = pd.DataFrame(False, index=df.index, columns=df.columns)
    if highlight:
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any():
                best = df[c].max() if highlight == "max" else df[c].min()
                mask[c] = df[c] == best
    return mask


def to_markdown(df: pd.DataFrame, floatfmt="{:.4f}", index=True, highlight=None) -> str:
    d = df.reset_index() if index else df.copy()
    m = _best_mask(d, highlight)
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    rows = []
    for i, r in d.iterrows():
        cells = []
        for c in d.columns:
            s = _fmt(r[c], floatfmt)
            cells.append(f"**{s}**" if m.loc[i, c] else s)
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *rows])


def _tex_escape(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def to_latex(df: pd.DataFrame, caption="", label="", floatfmt="{:.4f}", index=True, highlight=None) -> str:
    d = df.reset_index() if index else df.copy()
    m = _best_mask(d, highlight)
    align = "l" * (1 if index else 0) + "".join("r" if pd.api.types.is_numeric_dtype(d[c]) else "l"
                                                for c in d.columns[(1 if index else 0):])
    if index:
        align = "l" + align[1:]
    lines = [r"\begin{table}[ht]", r"\centering", rf"\begin{{tabular}}{{{align}}}", r"\hline",
             " & ".join(_tex_escape(str(c)) for c in d.columns) + r" \\", r"\hline"]
    for i, r in d.iterrows():
        cells = []
        for c in d.columns:
            s = _tex_escape(_fmt(r[c], floatfmt))
            cells.append(rf"\textbf{{{s}}}" if m.loc[i, c] else s)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    if caption:
        lines.append(rf"\caption{{{_tex_escape(caption)}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines)
