"""Design tokens — the single source of truth for the interface.

Values are declared once as CSS custom properties and mirrored as Python
constants only where SVG or Streamlit configuration cannot read a CSS variable.
Nothing outside this module hard-codes a colour, a size or a spacing step.

Contrast was computed, not estimated (tests/test_ui.py re-checks it):
every text token is >= 4.5:1 on all three surfaces and every control border is
>= 3:1 on the page surface, per WCAG 2.1 SC 1.4.3 and 1.4.11.
"""
from __future__ import annotations

# ---------------------------------------------------------------- palette
SURFACE = "#FFFFFF"
SURFACE_RAISED = "#FAFAF9"
SURFACE_SUNKEN = "#F4F4F2"
INK = "#14181F"
INK_MUTED = "#5A6472"
INK_SUBTLE = "#646D7A"
ACCENT = "#1F3A6E"
ACCENT_WEAK = "#EAF0FA"

STRONG = "#1A6B4C"
PARTIAL = "#8A5E10"
WEAK = "#A6372B"
INFO = "#2A4E8F"
NEUTRAL = "#646D7A"
STRONG_TINT = "#EAF3EE"
PARTIAL_TINT = "#FBF2E0"
WEAK_TINT = "#FBECEA"
INFO_TINT = "#EAF0FA"

HAIRLINE = "#E2E0DC"        # decorative dividers only (1.32:1)
BORDER = "#8F8D85"          # interactive edges (3.32:1)
CHART_GRID = "#E8E7E3"

TEXT_TOKENS = {"ink": INK, "ink-muted": INK_MUTED, "ink-subtle": INK_SUBTLE,
               "accent": ACCENT, "strong": STRONG, "partial": PARTIAL,
               "weak": WEAK, "info": INFO, "neutral": NEUTRAL}
SURFACES = {"surface": SURFACE, "raised": SURFACE_RAISED, "sunken": SURFACE_SUNKEN}

# One status vocabulary: colour + glyph + word, used in every surface and the PDF.
STATUS = {
    "strong": (STRONG, "●", "Strong", STRONG_TINT),
    "partial": (PARTIAL, "◐", "Partial", PARTIAL_TINT),
    "weak": (WEAK, "○", "Weak", WEAK_TINT),
    "info": (INFO, "▪", "Note", INFO_TINT),
    "neutral": (NEUTRAL, "·", "Not assessed", SURFACE_SUNKEN),
}
# Analysis vocabulary maps onto it; nothing else may invent words for these.
STATUS_OF = {"Matched": "strong", "Partial": "partial", "Missing": "weak",
             "Not assessed": "neutral", "Additional": "info",
             "covers it": "strong", "stronger": "partial",
             "no change": "neutral", "addresses something else": "neutral"}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:ital,wght@0,400;1,400&display=swap');

:root {{
  --surface:{SURFACE}; --raised:{SURFACE_RAISED}; --sunken:{SURFACE_SUNKEN};
  --ink:{INK}; --ink-muted:{INK_MUTED}; --ink-subtle:{INK_SUBTLE};
  --accent:{ACCENT}; --accent-weak:{ACCENT_WEAK};
  --strong:{STRONG}; --partial:{PARTIAL}; --weak:{WEAK}; --info:{INFO}; --neutral:{NEUTRAL};
  --strong-tint:{STRONG_TINT}; --partial-tint:{PARTIAL_TINT}; --weak-tint:{WEAK_TINT};
  --info-tint:{INFO_TINT};
  --hairline:{HAIRLINE}; --border:{BORDER}; --chart-grid:{CHART_GRID};
  --s-1:4px; --s-2:8px; --s-3:12px; --s-4:16px; --s-5:24px; --s-6:32px; --s-7:48px;
  --r-sm:2px; --r-md:4px; --r-lg:6px;
  --shadow-1:0 1px 2px rgba(20,24,31,.06);
  --shadow-2:0 8px 24px rgba(20,24,31,.10);
  --motion-fast:120ms; --motion-base:180ms; --ease:cubic-bezier(.2,0,.2,1);
  --sans:'IBM Plex Sans',system-ui,-apple-system,'Segoe UI',sans-serif;
  --serif:'IBM Plex Serif',Georgia,serif;
}}

/* ---------------------------------------------------------------- base */
html, body, [class*="st-"], button, input, textarea, select {{ font-family: var(--sans); }}
[data-testid="stIconMaterial"], span.material-icons, span[class*="material-symbols"] {{
  font-family:'Material Symbols Rounded','Material Icons' !important; }}
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"],
footer, #MainMenu {{ display:none; }}
[data-testid="stAppViewContainer"] {{ background:var(--surface); }}
.block-container {{ max-width:1080px; padding-top:var(--s-5); padding-bottom:var(--s-7); }}
/* Streamlit ships its own heading sizes with high specificity; ours must win, and
   its auto-generated heading anchors do not belong in a workspace. */
.block-container h1, .block-container h2, .block-container h3,
[data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {{ color:var(--ink); letter-spacing:-.015em;
  font-family:var(--sans); }}
.block-container h1, [data-testid="stMarkdownContainer"] h1 {{
  font-size:30px !important; line-height:34px !important; font-weight:600; margin:0 0 var(--s-2); padding:0; }}
.block-container h2, [data-testid="stMarkdownContainer"] h2 {{
  font-size:19px !important; line-height:26px !important; font-weight:600; margin:0; padding:0; }}
.block-container h3, [data-testid="stMarkdownContainer"] h3 {{
  font-size:15.5px !important; line-height:22px !important; font-weight:600; margin:0 0 var(--s-1); padding:0; }}
[data-testid="stHeaderActionElements"], .stMarkdown h1 a, .stMarkdown h2 a, .stMarkdown h3 a {{ display:none; }}
p, li, .body {{ font-size:14.5px; line-height:22px; color:var(--ink); max-width:72ch; }}
.meta {{ font-size:12.5px; line-height:17px; color:var(--ink-subtle); }}
.lede {{ font-size:15.5px; line-height:23px; color:var(--ink-muted); max-width:70ch; }}
a {{ color:var(--accent); }}
:focus-visible {{ outline:2px solid var(--accent); outline-offset:2px; border-radius:var(--r-sm); }}
.skip {{ position:absolute; left:-9999px; }}
.skip:focus {{ left:var(--s-4); top:var(--s-2); z-index:100; background:var(--surface);
  padding:var(--s-2) var(--s-3); border:1px solid var(--border); border-radius:var(--r-md); }}

/* ---------------------------------------------------------------- shell */
[data-testid="stSidebar"] {{ background:var(--raised); border-right:1px solid var(--hairline); }}
[data-testid="stSidebar"] .block-container {{ padding-top:var(--s-4); }}
.rail-title {{ font-size:13px; font-weight:600; color:var(--ink); letter-spacing:.01em; }}
.topbar {{ display:flex; justify-content:space-between; align-items:baseline; gap:var(--s-4);
  border-bottom:1px solid var(--hairline); padding-bottom:var(--s-3); margin-bottom:var(--s-5); }}
.topbar .ctx {{ font-size:13px; color:var(--ink-muted); }}
.topbar .ctx b {{ color:var(--ink); font-weight:600; }}

/* ---------------------------------------------------------------- pieces */
.section-head {{ display:flex; align-items:center; gap:var(--s-3); margin:var(--s-6) 0 var(--s-3); }}
.section-head h2 {{ margin:0; }}
.section-head:after {{ content:""; flex:1; height:1px; background:var(--hairline); }}
.section-head.tight {{ margin:var(--s-5) 0 var(--s-2); }}
.section-head.tight h2 {{ font-size:15.5px; }}

.metric {{ border-left:2px solid var(--hairline); padding:2px 0 2px var(--s-3); }}
.metric .label {{ font-size:12.5px; color:var(--ink-subtle); }}
.metric .value {{ font-size:26px; line-height:30px; font-weight:600;
  font-variant-numeric:tabular-nums; color:var(--ink); }}
.metric .exp {{ font-size:12.5px; line-height:17px; color:var(--ink-subtle); max-width:26ch; }}
.metric.strong {{ border-left-color:var(--strong); }}
.metric.partial {{ border-left-color:var(--partial); }}
.metric.weak {{ border-left-color:var(--weak); }}

.chip {{ display:inline-block; border:1px solid; border-radius:var(--r-sm);
  padding:1px var(--s-2); font-size:12.5px; font-weight:500; white-space:nowrap; }}
.badge {{ display:inline-block; border:1px solid var(--hairline); border-radius:var(--r-sm);
  padding:1px var(--s-2); font-size:12.5px; color:var(--ink-muted); margin:2px 2px 2px 0;
  background:var(--surface); }}
.badge.req {{ border-color:var(--accent); color:var(--accent); }}

.card {{ background:var(--raised); border:1px solid var(--hairline); border-radius:var(--r-lg);
  padding:var(--s-5); box-shadow:var(--shadow-1); }}
.card h3 {{ margin-bottom:var(--s-2); }}
.alert {{ border-left:3px solid var(--info); background:var(--info-tint);
  padding:var(--s-3) var(--s-4); border-radius:0 var(--r-md) var(--r-md) 0; font-size:14px; }}
.alert.warn {{ border-left-color:var(--partial); background:var(--partial-tint); }}
.alert.bad {{ border-left-color:var(--weak); background:var(--weak-tint); }}
.alert b {{ display:block; margin-bottom:2px; }}

.empty {{ border:1px dashed var(--border); border-radius:var(--r-lg); padding:var(--s-5);
  background:var(--sunken); }}
.empty .t {{ font-weight:600; margin-bottom:var(--s-1); }}
.empty p {{ margin:0; color:var(--ink-muted); font-size:14px; }}
.empty .hint {{ color:var(--accent); font-size:13px; margin-top:var(--s-2); }}

.stages {{ list-style:none; padding:0; margin:var(--s-2) 0; }}
.stages li {{ font-size:13.5px; padding:2px 0; color:var(--ink-subtle); }}
.stages li.done {{ color:var(--strong); }}
.stages li.live {{ color:var(--ink); font-weight:500; }}

/* evidence ledger — the product's memorable element */
.ledger {{ border-top:1px solid var(--hairline); }}
.lrow {{ display:grid; grid-template-columns:auto 1fr; gap:var(--s-3);
  padding:var(--s-3) 0; border-bottom:1px solid var(--hairline); }}
.lrow .req {{ font-weight:500; color:var(--ink); }}
.lrow .meta {{ margin-top:2px; }}
.lrow .ev {{ font-family:var(--serif); color:var(--ink); border-left:2px solid var(--hairline);
  padding-left:var(--s-3); margin-top:var(--s-2); max-width:68ch; }}
.lrow .ev.none {{ color:var(--ink-subtle); font-style:italic; border-left-style:dotted; }}

/* charts */
.chart {{ margin:var(--s-2) 0 var(--s-4); }}
.chart .title {{ font-size:13px; font-weight:600; color:var(--ink); }}
.chart .unit {{ font-size:12.5px; color:var(--ink-subtle); margin-bottom:var(--s-2); }}
.chart .src {{ font-size:12px; color:var(--ink-subtle); margin-top:var(--s-1); }}
.hbar {{ display:grid; grid-template-columns:minmax(7rem,11rem) 1fr 3.4rem; align-items:center;
  gap:var(--s-3); padding:3px 0; }}
.hbar .n {{ font-size:14px; color:var(--ink); }}
.hbar .track {{ height:7px; background:var(--sunken); border:1px solid var(--chart-grid);
  border-radius:var(--r-sm); overflow:hidden; }}
.hbar .fill {{ height:100%; background:var(--accent); }}
.hbar .v {{ text-align:right; font-size:14px; font-variant-numeric:tabular-nums; color:var(--ink); }}
.hbar .v.na {{ font-size:12px; color:var(--ink-subtle); }}

/* matrix */
table.matrix {{ border-collapse:collapse; width:100%; font-size:13.5px; }}
table.matrix caption {{ text-align:left; font-size:12.5px; color:var(--ink-subtle);
  padding-bottom:var(--s-2); }}
table.matrix th {{ text-align:left; font-weight:600; font-size:12.5px; color:var(--ink-muted);
  background:var(--sunken); padding:var(--s-2); border-bottom:1px solid var(--border); }}
table.matrix td {{ padding:var(--s-2); border-bottom:1px solid var(--hairline);
  vertical-align:top; color:var(--ink); }}
table.matrix tr.gap td {{ background:var(--weak-tint); }}
table.matrix td.c {{ text-align:center; }}

/* ---------------------------------------------------------------- widgets */
.stButton > button {{ border-radius:var(--r-md); border:1px solid var(--accent);
  background:var(--accent); color:#fff; font-weight:500; padding:7px 16px; font-size:14px;
  transition:background var(--motion-fast) var(--ease); }}
.stButton > button:hover {{ background:#182d56; border-color:#182d56; color:#fff; }}
.stButton > button[kind="secondary"] {{ background:transparent; color:var(--accent);
  border-color:var(--border); }}
.stButton > button:disabled {{ opacity:1; background:var(--sunken); color:var(--ink-subtle);
  border-color:var(--border); }}
.stDownloadButton > button {{ border-radius:var(--r-md); border:1px solid var(--border);
  background:transparent; color:var(--accent); font-weight:500; }}
.stTextArea textarea, .stTextInput input, [data-baseweb="select"] > div {{
  background:var(--sunken) !important; border:1px solid var(--border) !important;
  border-radius:var(--r-md) !important; font-size:14px !important; color:var(--ink) !important; }}
[data-testid="stFileUploaderDropzone"] {{ background:var(--sunken); border:1px dashed var(--border);
  border-radius:var(--r-lg); }}
[data-testid="stWidgetLabel"] p {{ font-size:13px; color:var(--ink-muted); font-weight:500; }}
[data-testid="stDataFrame"] {{ border:1px solid var(--hairline); border-radius:var(--r-md); }}
div[data-testid="stExpander"] details {{ border:1px solid var(--hairline);
  border-radius:var(--r-md); background:var(--surface); }}
div[data-testid="stExpander"] summary {{ font-size:14px; color:var(--ink); }}
[data-testid="stRadio"] label p {{ font-size:14px; }}
[data-baseweb="tab-list"] {{ gap:var(--s-5); border-bottom:1px solid var(--hairline); }}

/* ---------------------------------------------------------------- responsive */
@media (max-width:1079px) {{
  .block-container {{ padding-left:var(--s-4); padding-right:var(--s-4); }}
}}
@media (max-width:719px) {{
  h1 {{ font-size:24px; line-height:29px; }}
  .hbar {{ grid-template-columns:minmax(6rem,8rem) 1fr 2.8rem; }}
  .lrow {{ grid-template-columns:1fr; }}
  .lrow .mark {{ margin-bottom:2px; }}
  .topbar {{ flex-direction:column; gap:var(--s-2); }}
  /* mobile hierarchy: triage first — gaps above strengths */
  .st-key-pair_gaps_strengths [data-testid="stHorizontalBlock"] {{ flex-direction:column-reverse; }}
  .st-key-pair_gaps_strengths [data-testid="stColumn"] {{ width:100% !important; }}
  table.matrix th:nth-child(2), table.matrix td:nth-child(2) {{ display:none; }}
}}
@media (prefers-reduced-motion:reduce) {{ * {{ transition:none !important; animation:none !important; }} }}
</style>
"""
