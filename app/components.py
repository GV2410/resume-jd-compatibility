"""Component library.

One rule: **a view never writes raw HTML.** Views compose these functions;
components own their markup, escaping, states and accessibility. Every component
that can be empty, loading or failing says so here rather than in a view.

Components render through `st.markdown(..., unsafe_allow_html=True)` or return
HTML for composition. All user-derived text passes through `esc`.
"""
from __future__ import annotations

import html
from typing import Iterable, Sequence

import pandas as pd
import streamlit as st

from tokens import STATUS, STATUS_OF


def esc(value) -> str:
    return html.escape("" if value is None else str(value))


def _write(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


# ---------------------------------------------------------------- shell

def skip_link() -> None:
    _write('<a class="skip" href="#main">Skip to main content</a>')


def top_bar(context: str | None, detail: str | None = None) -> None:
    """Document context; the anchor the skip link targets."""
    ctx = f"<b>{esc(context)}</b>" if context else "<b>No analysis yet</b>"
    if detail:
        ctx += f" · {esc(detail)}"
    _write(f'<div id="main" class="topbar"><div class="ctx">{ctx}</div></div>')


def page_header(title: str, lede: str | None = None) -> None:
    _write(f"<h1>{esc(title)}</h1>"
           + (f'<p class="lede">{esc(lede)}</p>' if lede else ""))


def section_header(title: str, tight: bool = False, anchor: str | None = None) -> None:
    a = f' id="{esc(anchor)}"' if anchor else ""
    _write(f'<div class="section-head{" tight" if tight else ""}"{a}><h2>{esc(title)}</h2></div>')


# ---------------------------------------------------------------- status

def status_chip(status: str) -> str:
    """Colour + glyph + word. Never colour alone."""
    key = STATUS_OF.get(status, status if status in STATUS else "neutral")
    colour, glyph, word, _ = STATUS[key]
    return (f'<span class="chip" style="color:{colour};border-color:{colour}40">'
            f'<span aria-hidden="true">{glyph}</span> {esc(word)}</span>')


def skill_badge(skill: str, importance: str | None = None) -> str:
    cls = "badge req" if importance == "required" else "badge"
    label = f"{esc(skill)}" + (f" · {esc(importance)}" if importance else "")
    return f'<span class="{cls}">{label}</span>'


# ---------------------------------------------------------------- metrics

def metric(label: str, value, explanation: str = "", tone: str = "") -> str:
    shown = "—" if value is None else esc(value)
    return (f'<div class="metric {esc(tone)}"><div class="label">{esc(label)}</div>'
            f'<div class="value">{shown}</div><div class="exp">{esc(explanation)}</div></div>')


def metric_row(items: Sequence[tuple]) -> None:
    """items: (label, value, explanation, tone). Wraps to one column on mobile."""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        label, value, *rest = item
        col.markdown(metric(label, value, rest[0] if rest else "",
                            rest[1] if len(rest) > 1 else ""), unsafe_allow_html=True)


def meta(text: str) -> None:
    """Small supporting text — the only way a view emits secondary prose."""
    _write(f'<p class="meta">{esc(text)}</p>')


def badge_row(required: Iterable[str], preferred: Iterable[str]) -> None:
    badges = [skill_badge(s, "required") for s in required] + [skill_badge(s) for s in preferred]
    _write("<div>" + ("".join(badges) if badges else
                      '<span class="meta">No skills recognised in this ad.</span>') + "</div>")


def insight_card(title: str, body: str, action: str | None = None, kind: str = "") -> None:
    extra = f'<div class="meta" style="margin-top:6px">{esc(action)}</div>' if action else ""
    _write(f'<div class="alert {esc(kind)}"><b>{esc(title)}</b>{esc(body)}{extra}</div>')


# ---------------------------------------------------------------- states

def empty_state(title: str, body: str, hint: str = "") -> None:
    _write(f'<div class="empty" role="status"><div class="t">{esc(title)}</div><p>{esc(body)}</p>'
           + (f'<div class="hint">{esc(hint)}</div>' if hint else "") + "</div>")


def error_state(message: str, next_action: str = "") -> None:
    """Human-readable failure with a way forward. Never a stack trace."""
    _write(f'<div class="alert bad" role="alert"><b>{esc(message)}</b>{esc(next_action)}</div>')


def analysis_progress(steps: Sequence[str], done_upto: int) -> str:
    out = []
    for i, name in enumerate(steps):
        state = "done" if i < done_upto else ("live" if i == done_upto else "")
        glyph = "✓" if state == "done" else ("▸" if state == "live" else "·")
        out.append(f'<li class="{state}"><span aria-hidden="true">{glyph}</span> {esc(name)}</li>')
    return f'<ul class="stages" role="status">{"".join(out)}</ul>'


# ---------------------------------------------------------------- charts

def chart_container(title: str, body: str, unit: str = "", source: str = "",
                    alt: str = "") -> None:
    """Every chart states what it encodes and carries a text alternative."""
    _write(f'<div class="chart"><div class="title">{esc(title)}</div>'
           + (f'<div class="unit">{esc(unit)}</div>' if unit else "")
           + (f'<div class="sr-only" style="position:absolute;left:-9999px">{esc(alt)}</div>' if alt else "")
           + body
           + (f'<div class="src">{esc(source)}</div>' if source else "") + "</div>")


def hbar(label: str, value: float | None, maximum: float = 100.0, colour: str = "var(--accent)",
         suffix: str = "", unavailable: str = "not stated") -> str:
    if value is None:
        return (f'<div class="hbar"><div class="n">{esc(label)}</div><div class="track"></div>'
                f'<div class="v na">{esc(unavailable)}</div></div>')
    pct = 0 if not maximum else max(0.0, min(100.0, 100 * value / maximum))
    shown = f"{value:.0f}" if abs(value) >= 1 or value == 0 else f"{value:.2f}"
    return (f'<div class="hbar"><div class="n">{esc(label)}</div>'
            f'<div class="track"><div class="fill" style="width:{pct:.0f}%;background:{colour}"></div></div>'
            f'<div class="v">{shown}{esc(suffix)}</div></div>')


def strength_bar(label: str, score: float, partial: float, match: float,
                 status: str, importance: str = "") -> str:
    """The encoding requirement scores lacked: value, calibration bands, status."""
    key = STATUS_OF.get(status, "neutral")
    colour = STATUS[key][0]
    pct, p_tick, m_tick = score * 100, partial * 100, match * 100
    ticks = (f'<div style="position:absolute;left:{p_tick:.0f}%;top:0;bottom:0;width:1px;'
             f'background:var(--border)"></div>'
             f'<div style="position:absolute;left:{m_tick:.0f}%;top:0;bottom:0;width:1px;'
             f'background:var(--border)"></div>')
    return (f'<div class="hbar"><div class="n">{esc(label)}'
            + (f' <span class="meta">{esc(importance)}</span>' if importance else "")
            + f'</div><div class="track" style="position:relative">'
              f'<div class="fill" style="width:{pct:.0f}%;background:{colour}"></div>{ticks}</div>'
              f'<div class="v">{score:.2f}</div></div>')


def distribution_strip(scores: Iterable[float], partial: float, match: float) -> str:
    """Shape of the evidence: uniformly weak, or strong with two holes?"""
    scores = list(scores)
    if not scores:
        return ""
    dots = "".join(
        f'<circle cx="{4 + s * 292:.1f}" cy="11" r="4" fill="{STATUS["strong" if s >= match else ("partial" if s >= partial else "weak")][0]}" opacity=".85"/>'
        for s in scores)
    return (f'<svg width="100%" viewBox="0 0 300 22" role="img" preserveAspectRatio="none" '
            f'aria-label="Distribution of {len(scores)} requirement strengths">'
            f'<line x1="4" y1="11" x2="296" y2="11" stroke="var(--chart-grid)" stroke-width="1"/>'
            f'<line x1="{4 + partial * 292:.0f}" y1="3" x2="{4 + partial * 292:.0f}" y2="19" stroke="var(--border)"/>'
            f'<line x1="{4 + match * 292:.0f}" y1="3" x2="{4 + match * 292:.0f}" y2="19" stroke="var(--border)"/>'
            f'{dots}</svg>')


def match_indicator(value: float | None, caption: str, size: int = 132) -> None:
    if value is None:
        empty_state("No indicator", "Not enough information in these two documents to score.")
        return
    r, stroke = size / 2 - 9, 8
    circ = 2 * 3.14159 * r
    dash = circ * max(0.0, min(1.0, value / 100))
    _write(f'''<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" role="img"
  aria-label="Evidence indicator {value:.0f} out of 100">
 <circle cx="{size/2}" cy="{size/2}" r="{r}" fill="none" stroke="var(--hairline)" stroke-width="{stroke}"/>
 <circle cx="{size/2}" cy="{size/2}" r="{r}" fill="none" stroke="var(--accent)" stroke-width="{stroke}"
   stroke-dasharray="{dash:.1f} {circ:.1f}" transform="rotate(-90 {size/2} {size/2})"/>
 <text x="50%" y="49%" text-anchor="middle" font-family="IBM Plex Sans" font-size="{size*0.27:.0f}"
   font-weight="600" fill="var(--ink)">{value:.0f}</text>
 <text x="50%" y="65%" text-anchor="middle" font-family="IBM Plex Sans" font-size="11"
   fill="var(--ink-subtle)">/ 100</text></svg>
 <div class="meta" style="max-width:15rem;margin-top:6px">{esc(caption)}</div>''')


def slope_chart(rows: Sequence[tuple], width: int = 460, height: int = 190) -> str:
    """Before/after per item: which requirement actually moved. rows: (label, before, after)."""
    if not rows:
        return ""
    pad, x1, x2 = 26, 90, width - 120
    lines = []
    for i, (label, before, after) in enumerate(rows[:8]):
        y1 = pad + (1 - before) * (height - 2 * pad)
        y2 = pad + (1 - after) * (height - 2 * pad)
        colour = STATUS["strong"][0] if after > before else (
            STATUS["weak"][0] if after < before else STATUS["neutral"][0])
        lines.append(
            f'<line x1="{x1}" y1="{y1:.1f}" x2="{x2}" y2="{y2:.1f}" stroke="{colour}" stroke-width="1.6"/>'
            f'<circle cx="{x1}" cy="{y1:.1f}" r="3" fill="{colour}"/>'
            f'<circle cx="{x2}" cy="{y2:.1f}" r="3" fill="{colour}"/>'
            f'<text x="{x2 + 8}" y="{y2 + 4:.1f}" font-size="11" fill="var(--ink)">{esc(label[:22])}</text>')
    return (f'<svg width="100%" viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="Change in requirement strength, before and after">'
            f'<text x="{x1}" y="14" font-size="11" text-anchor="middle" fill="var(--ink-subtle)">before</text>'
            f'<text x="{x2}" y="14" font-size="11" text-anchor="middle" fill="var(--ink-subtle)">after</text>'
            + "".join(lines) + "</svg>")


# ---------------------------------------------------------------- data

def ledger_row(requirement: str, evidence: str | None, status: str, importance: str,
               score: float | None = None,
               missing_text: str = "No line in the CV came close to this requirement.") -> str:
    key = STATUS_OF.get(status, "neutral")
    colour, glyph, word, _ = STATUS[key]
    meta = f"{esc(word)} · {esc(importance)}"
    if score is not None:
        meta += f" · strength {score:.2f}"
    ev = (f'<div class="ev">“{esc(evidence)}”</div>' if evidence
          else f'<div class="ev none">{esc(missing_text)}</div>')
    return (f'<div class="lrow"><div class="mark" style="color:{colour}" aria-hidden="true">{glyph}</div>'
            f'<div><div class="req">{esc(requirement)}</div>'
            f'<div class="meta">{meta}</div>{ev}</div></div>')


def ledger(rows: Iterable[str]) -> None:
    body = "".join(rows)
    _write(f'<div class="ledger">{body}</div>' if body else "")


def skill_matrix(df: pd.DataFrame, caption: str) -> None:
    """Skills × (resume, ad, importance, status). A grid, not a chart."""
    if df.empty:
        empty_state("No skills to show", "This job ad names no skills our taxonomy recognises.")
        return
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    body = []
    for _, r in df.iterrows():
        gap = str(r.get("Status", "")) in ("Missing", "Partial")
        cells = []
        for c in df.columns:
            v = r[c]
            if c == "Status":
                cells.append(f'<td class="c">{status_chip(str(v))}</td>')
            elif c in ("In resume", "In job ad"):
                mark = "✓" if str(v) == "Yes" else "—"
                cells.append(f'<td class="c" aria-label="{esc(c)}: {esc(v)}">{mark}</td>')
            else:
                cells.append(f"<td>{esc(v)}</td>")
        body.append(f'<tr class="{"gap" if gap else ""}">{"".join(cells)}</tr>')
    _write(f'<table class="matrix"><caption>{esc(caption)}</caption><thead><tr>{head}</tr></thead>'
           f'<tbody>{"".join(body)}</tbody></table>')


def data_table(df: pd.DataFrame, caption: str = "", emphasis: str | None = None,
               column_config: dict | None = None, height: int | None = None) -> None:
    """One place where tables get their formatting, caption and accessible name."""
    if df.empty:
        empty_state("Nothing to show", "No rows match the current filters.", "Clear a filter above.")
        return
    if caption:
        _write(f'<div class="meta" style="margin-bottom:4px">{esc(caption)}</div>')
    config = dict(column_config or {})
    if emphasis and emphasis in df.columns:
        config.setdefault(emphasis, st.column_config.TextColumn(width="large"))
    kwargs = {"height": height} if height else {}      # Streamlit rejects height=None
    st.dataframe(df, width="stretch", hide_index=True, column_config=config, **kwargs)


def filter_panel(specs: Sequence[dict], key_prefix: str) -> dict:
    """specs: {key, label, options} for selects, or {key, label, placeholder} for search."""
    values, cols = {}, st.columns(len(specs))
    for col, spec in zip(cols, specs):
        k = f"{key_prefix}_{spec['key']}"
        if "options" in spec:
            values[spec["key"]] = col.selectbox(spec["label"], spec["options"], key=k)
        else:
            values[spec["key"]] = col.text_input(spec["label"], key=k,
                                                 placeholder=spec.get("placeholder", ""))
    return values


def detail_panel(title: str, rows: Sequence[tuple], quote: str | None = None) -> None:
    """Detail on demand without losing the reader's place in the list."""
    body = "".join(f'<div class="meta">{esc(k)}</div><div class="body">{esc(v)}</div>'
                   for k, v in rows)
    q = f'<div class="ev" style="font-family:var(--serif);margin-top:8px">“{esc(quote)}”</div>' if quote else ""
    _write(f'<div class="card"><h3>{esc(title)}</h3>{body}{q}</div>')


def upload_zone(label: str, key: str, types: Sequence[str], paste_label: str,
                paste_key: str, help_text: str, height: int = 190) -> tuple:
    """Upload or paste, with the constraint stated before the user acts."""
    file = st.file_uploader(label, type=list(types), key=key, help=help_text)
    pasted = st.text_area(paste_label, height=height, key=paste_key,
                          placeholder="Paste the text here…")
    return file, pasted
