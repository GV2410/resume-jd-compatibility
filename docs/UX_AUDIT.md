# UI/UX and architecture audit

Audit of the application as it exists on 23 September 2026. Nothing was changed.
Every claim below was checked against the code, and measurements were taken on
this machine. Where the documentation and the code disagree, the code wins and
the disagreement is recorded.

Scope note: the product has **no monetisation component**, and nothing in the
recommendations introduces one.

---

# A. Current architecture summary

## A1. Project structure

| Layer | Files | Lines | Role |
|---|---|---|---|
| Interface | `app/app.py`, `app/views.py`, `app/design.py` | 62 / 512 / 288 | router, screens, design system |
| Analysis library | `src/` — 20 modules | ~2,600 | all parsing, matching, scoring, explanation |
| Research | `scripts/` (8), `notebooks/` (9), `paper/`, `results/` | ~1,300 | Study 1 pipeline and outputs |
| Tests | `tests/` (3 files) | ~420 | 41 tests |

Total ≈ 6,200 lines of Python. The interface is 14% of it; the analysis library
is shared unchanged between the app, the scripts and the paper, which is why
screen numbers and paper numbers cannot drift apart.

## A2. Frontend framework

Streamlit 1.64, server-rendered. There is no JavaScript build, no component
framework, no client-side router. The visual layer is hand-written HTML/CSS
injected through `st.markdown(..., unsafe_allow_html=True)`.

Measured widget mix in `app/`:

```
st.markdown 61   st.columns 8   st.error 7   st.expander 6   st.dataframe 6
st.button 6      st.text_area 4 st.success 4  st.spinner 3    st.file_uploader 3
st.radio 2       st.selectbox 1 st.data_editor 1 st.warning 1  st.info 1
```

**49 of the 61 markdown calls inject raw HTML.** The interface is therefore
mostly bespoke markup hosted inside Streamlit, with native widgets only where
input is required.

## A3. Backend architecture

There is no backend. One Python process does everything: parsing, embedding,
scoring and rendering. No database, no queue, no REST/GraphQL layer, no
authentication, no user records. The sentence encoder (all-MiniLM-L6-v2, ONNX,
~90 MB) is loaded once per process and cached with `st.cache_resource`.

Measured on this machine: **engine load 12.4 s cold**, **first analysis 1.61 s**,
**repeat analysis 0.07 s** (12 CV sentences × 9 requirements).

## A4. Routes and pages

There is no URL routing. Two navigation mechanisms coexist:

1. `st.radio` in the sidebar selects one of three pages — *Check my CV*,
   *Method and evidence*, *Settings* (`app/app.py`, `PAGES`).
2. Inside *Check my CV*, `st.session_state.step` (1, 2, 3) selects one of three
   screens: CV entry, job-ad entry, report.

Consequences: no deep links, no browser back/forward, no shareable state, and a
refresh returns the user to step 1 with everything lost.

## A5. Components

Reusable presentation components live in `app/design.py` as functions returning
HTML strings:

| Component | Defined | Used in views |
|---|---|---|
| `esc` (escaping) | ✓ | ✓ (4 call sites) |
| `rule` (section divider with label) | ✓ | ✓ |
| `score_dial` (SVG ring) | ✓ | ✓ |
| `ledger_row` (requirement + evidence) | ✓ | ✓ |
| `component_bar` | ✓ | ✓ |
| `stat` (metric) | ✓ | ✓ |
| `donut` (SVG composition ring) | ✓ | ✓ |
| `empty_state` | ✓ | ✓ |
| `note` | ✓ | ✓ |
| `stages` (staged progress) | ✓ | **✗ unused** |
| `status_chip` | ✓ | **✗ unused** |
| `bar_row` | ✓ | **✗ unused** |
| `step` (numbered step block) | ✓ | **✗ unused** |

Four of thirteen components are orphaned.

## A6. CSS and design system

One `<style>` block in `design.py` (~120 rules), with tokens as Python
constants: ink `#14181F`, soft ink `#4B5563`, margin blue `#23407A`, green ink
`#1F6B4E`, amber `#B07A16`, red pen `#B3402C`, hairline `#E4E2DD`, wash
`#F7F6F3`. Type: IBM Plex Sans for interface, IBM Plex Serif for text quoted
from the user's CV.

Dead rules remain from removed screens: `.hero`, `.hero-kicker`, `.price`,
`.panel`, `.step`, `.step-n`, `.stages`. There are no spacing or radius tokens —
paddings and margins are written inline per rule.

## A7. Data flow

```
upload/paste ─► parser.extract_text ─► preprocessing (normalise ▸ mask PII ▸
                repair headings ▸ sections ▸ sentence units)
                          └─► profiles.build_resume_profile ──┐
job ad ─────► jd_parser.parse_jd ───────────────────────────── ┤
                                                               ▼
        pipeline.compute_features: TF-IDF ▸ whole-doc SBERT ▸ requirement-level
        SBERT ▸ feature_engineering (groups A–G, protected-attribute guard)
                                                               ▼
        components ▸ indicator ▸ gap report ▸ roadmap ▸ interview topics
                                                               ▼
        views render ─► workbench (same similarity matrix) ─► report.build_report (PDF)
```

## A8. API calls

**None.** No outbound network calls at runtime. The market-data integration was
removed; the encoder runs locally; the research scripts (not the app) are the
only code that fetches anything, at setup time.

## A9. State management

`st.session_state`, 13 keys: `page`, `step`, `cv_raw`, `jd_raw`,
`resume_profile`, `jd_profile`, `result`, `revised`, `overrides_resume`,
`overrides_jd`, `wb_result`, plus widget keys. No persistence layer; state dies
with the session. Every widget interaction triggers a full script rerun; the
analysis itself is not recomputed because results are held in state.

## A10. Charts and visualisations

The application uses **no charting library**. `st.bar_chart` and friends appear
zero times in `app/`. Three bespoke visuals exist:

1. `score_dial` — SVG ring for the indicator.
2. `donut` — SVG composition ring for matched/partial/missing skills.
3. `component_bar` — CSS bar for each of the five components.

`src/visualization.py` (210 lines, matplotlib) produces the paper's figures only
and is never imported by the app.

## A11. Upload workflow

`st.file_uploader` (PDF/DOCX; TXT also for the ad) or a paste area; `_read()`
extracts text and converts failures into sentence-long messages; on success the
profile is built inside `st.spinner`. There is no drag-and-drop affordance beyond
Streamlit's own, no client-side validation, no progress for long files, and no
preview before processing.

## A12. Resume processing workflow

Extract → normalise → repair fused headings → mask PII (e-mail, phone, URL,
probable name line) → detect sections by alias dictionary → split into sentence
units → extract skills (175-skill taxonomy, longest-alias-first, evidence
sentence recorded) → estimate experience from merged date ranges → highest degree
level. The user sees counts and can correct skills, years and degree.

## A13. Job-description processing workflow

Each line is classified as requirement / responsibility / boilerplate / other and
as required / preferred / unspecified, using section headings first and cue words
second; skills inherit the strongest importance of any unit naming them; minimum
years and degree level are extracted.

## A14. Matching and analysis workflow

TF-IDF cosine (background IDF when available, otherwise term frequency);
whole-document SBERT truncated and chunked; requirement-level SBERT where each
requirement takes its best-matching CV sentence as evidence; features in groups
A–G with a protected-attribute guard; five components; equal-weight indicator
over applicable components. A trained model is loaded **only** if its bundle
records `validated_for_deployment = True` — the Study 1 model does not, so the
transparent indicator is always what users see.

## A15. Error, loading and empty states

- **Errors:** 7 `st.error` sites with human-readable messages; `ValueError` is
  used as the carrier of user-facing text; `app.py` has a router-level catch so
  no stack trace reaches the screen.
- **Loading:** 3 `st.spinner` calls. The staged indicator (`design.stages`) that
  the documentation describes is **not wired into the current flow**.
- **Empty:** `empty_state` on step 1, on the evidence section, and on filter
  results.

## A16. Dependencies

Runtime: `streamlit`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `pdfplumber`,
`python-docx`, `onnxruntime`, `tokenizers`, `reportlab`, `joblib`. Research only:
`statsmodels`, `shap`, `matplotlib`, `nbformat`. Test: `pytest`. No frontend
dependencies at all.

## A17. Technical limitations (verified, not assumed)

1. Scanned/image PDFs are detected but not OCR'd.
2. Job ads pasted as one paragraph defeat heading-based segmentation; on the
   research data this left 57–71% of lines unclassified.
3. Requirement strength thresholds (0.45 / 0.60) are **uncalibrated**.
4. No supervised model is deployed; held-out AUC was 0.41.
5. Skill taxonomy is 175 hand-curated entries; extraction accuracy is unmeasured.
6. English only; one general-purpose encoder.
7. Session-scoped state: refresh loses everything; no history.
8. Cold start 12.4 s before the first screen is usable.
9. No automated test exercises the rendered interface; the 41 tests cover the
   library and the report.

## A18. Regressions found during this audit

The flow rewrite removed screens but left their logic in place. These functions
exist, are tested, and are **no longer reachable by any user**:

| Orphaned capability | Module | Was surfaced by |
|---|---|---|
| Skill distribution by category with evidence | `insights.skill_distribution` | resume analysis page |
| Resume strengths/thin spots | `insights.resume_strengths` | resume analysis page |
| Frequent terms | `insights.frequent_terms` | resume analysis page |
| JD skill table (required/preferred/category) | `insights.jd_skill_table` | JD analysis page |
| **Segmentation-quality warning** | `insights.jd_parse_quality` | JD analysis page |
| Match rate per skill category | `insights.category_breakdown` | match page |
| **Keyword alignment table** | `insights.keyword_alignment` | match page |

Seven of thirteen `insights` functions are dead code. Two of them mattered:
without `jd_parse_quality` the user is never told that their ad parsed badly —
the single most common cause of a wrong report — and `keyword_alignment` was the
only place the "Key terms" component could be interrogated, so that number now
appears with no way to see what is behind it.

**Job-description corrections are unreachable.** `pipeline.apply_jd_overrides`
supports correcting skill importance, minimum years and degree level;
`views._run_match` reads `overrides_jd`; but no screen sets it. A user who sees
the ad misread cannot fix it.

---

# B. Current UI/UX audit

## B1. What feels generic

- **Navigation is a radio group.** A vertical `st.radio` as primary navigation is
  the clearest "this is a Streamlit app" signal in the product.
- **Native widgets carry their own design.** The file uploader, `st.dataframe`,
  selectbox and data editor use Streamlit's font stack, radii and greys, while
  everything around them uses IBM Plex and hairline rules. Two design languages
  sit side by side on every screen.
- **Tables are undifferentiated.** All six `st.dataframe` calls render with
  default styling: no number formatting, no in-cell bars, no emphasis on the
  column that matters, no column widths tuned to content.

## B2. What feels visually weak

- **Three visuals for a data-analysis product.** A ring, a donut and five CSS
  bars. The requirement strengths — the richest data in the product, one score
  per requirement — are shown only as text.
- **The donut encodes three numbers.** A three-segment ring where a labelled row
  of counts would read faster, and it repeats what the fix-list already says.
- **The report is one long scroll** of six equally-weighted sections with no
  anchor, no sticky header and no progress cue.

## B3. What feels inconsistent

- **Three vocabularies for one concept.** The ledger says *Strong / Moderate /
  Weak*; the skills table says *Matched / Partial / Missing*; the workbench says
  *covers it / stronger / no change / addresses something else*. All three
  describe the same underlying similarity.
- **Two mental models of navigation** run at once: a three-page sidebar and a
  three-step flow. On the report screen the sidebar still offers "Check my CV",
  which is where the user already is.
- **Dead CSS** from deleted screens (`.hero`, `.price`, `.panel`, `.step`).
- **Documentation drift**: staged loading and JD corrections are documented but
  not present.

## B4. Information hierarchy problems

- On the report, the verdict sentence, the dial and the components compete: the
  dial is the largest object but the least actionable, and it sits left of the
  components, so the eye lands on a number the product spends a paragraph
  qualifying.
- All six report sections use identical `rule()` headings, so "Fix these first"
  and "Keep your report" have equal visual weight.
- Crucial detail is buried in expanders — the full skills table and the
  dead-weight lines are one click away with no indication of what is inside.

## B5. Whitespace problems

- Report sections all use the same 2.6 rem rhythm regardless of density, so a
  three-line section and a twenty-row table are separated identically.
- The sidebar is dense: title, subtitle, three radio items, divider, three status
  lines, divider, two captions, in roughly 300 px.
- Inside `.stat` groups on 4-column rows, long explanations wrap to three lines
  and break the horizontal rhythm.

## B6. What feels like a prototype

- Refresh loses everything; there is no history, no saved run, no URL state.
- The step bar is a display, not a control — you cannot click back to step 1.
- "Check another job ad" is the only way back into the flow, and it silently
  keeps the CV (correct behaviour, but unexplained).
- No favicon/brand mark beyond a Unicode glyph, no page titles per step.

## B7. What feels like a generic AI application

Less than before — there is no chat box, no "AI" badge, and no generated prose.
The remaining tells are the **unexplained numeric score** as the visual centre,
and microcopy that occasionally addresses the tool rather than the task ("Read my
CV" is a system action, not a user goal).

## B8. Navigation problems

1. Two competing navigation systems (§B3).
2. No way to move backwards through steps except one button at the very bottom.
3. The sidebar's three status dots are the only progress indicator visible once
   the user scrolls, and they disappear when the sidebar collapses on mobile.
4. Nothing is linkable, so a supervisor cannot be sent a view.

## B9. Dashboard problems

There is **no dashboard** in the current build; it was removed with the six-area
structure. The report is the only aggregate view, and it covers one CV against
one ad. There is no view that summarises both documents side by side before the
comparison, and no way to compare one CV against several ads — which is the
actual job-seeking situation.

## B10. Data-visualisation problems

1. The nine requirement scores, the most information-dense output, have no
   visual encoding at all.
2. No distribution view: a user cannot see whether they are uniformly mediocre or
   strong-with-two-holes.
3. Before/after re-check is a plain table; the change that matters (a requirement
   moving from weak to strong) is not visualised.
4. `category_breakdown` (match rate per skill category) is computed and tested
   but unreachable.
5. No chart carries units or a caption in the chart itself; context sits in
   surrounding prose.

## B11. Interaction problems

1. The workbench requires an explicit button press and returns a static table;
   there is no iteration loop, no history of drafts tried, no copy button.
2. The requirement selector truncates at 80 characters mid-sentence.
3. Corrections exist only for the CV, only at step 1, and the JD side is
   unreachable (§A18).
4. Every keystroke-completing widget triggers a full rerun; with a warm cache
   this costs 0.07 s of analysis but a full re-render of the page.
5. No undo for corrections, and no indication of which values were user-corrected
   versus extracted.

## B12. Accessibility problems

- **Good already:** status never relies on colour alone (glyph + label), donut
  segments carry `<title>` tooltips, the dial has an `aria-label`, a
  `:focus-visible` outline is defined, reduced motion is respected.
- **Gaps:** the ledger strength glyph (`▰▰▰`) is not marked `aria-hidden`, so a
  screen reader reads it as characters; `st.dataframe` grids have no caption or
  accessible name; there is no skip link to main content; the sidebar radio has
  no landmark label; heading order jumps (h1 → custom divs styled as headings
  that are not `<h2>`); amber `#B07A16` on the `#F7F6F3` wash is borderline for
  small text (~4.3:1, below the 4.5:1 requirement).

## B13. Responsive-design problems

- One breakpoint (640 px) for the whole system.
- `.comp` uses a fixed 11 rem first column; on narrow screens component names
  wrap awkwardly.
- `st.dataframe` scrolls horizontally on phones rather than reflowing.
- The step bar wraps to two lines and loses its left-to-right reading.
- Four-column `st.columns` stat rows collapse to a single column, making the
  report very long on mobile.

---

# C. Major usability problems (ranked)

| # | Problem | Why it matters | Evidence |
|---|---|---|---|
| 1 | Ad misparsing is invisible | The most common failure mode silently produces a wrong report | `jd_parse_quality` orphaned (§A18) |
| 2 | JD corrections unreachable | The user can see the error but not fix it | no setter for `overrides_jd` |
| 3 | Two navigation models | Users cannot tell whether the sidebar or the step bar moves them | §B8 |
| 4 | No way back in the flow | Step bar is decorative; only a bottom button returns | `_step_header` is static |
| 5 | Everything lost on refresh | A 15-minute session evaporates | session-only state |
| 6 | Report has no wayfinding | Six equal sections, one scroll | §B4 |
| 7 | Workbench is one-shot | The core new feature has no iteration loop | §B11 |
| 8 | Key-terms component unexplained | A number with nothing behind it | `keyword_alignment` orphaned |
| 9 | Cold start 12.4 s | First impression is a spinner | measured |
| 10 | No multi-ad comparison | Does not match how people job-hunt | no such route |

# D. Major visual-design problems

1. Two design languages (bespoke HTML vs native widgets) on every screen.
2. Requirement-level data has no visual encoding.
3. Three vocabularies for one concept.
4. Uniform section rhythm flattens hierarchy.
5. Default tables in a product whose subject is tabular comparison.
6. Dead CSS and orphaned components signalling an unfinished system.
7. Contrast and heading-semantics gaps (§B12).

# E. Recommended information architecture

Keep one primary path; make the report the workspace, not a scroll.

```
Workspace  (single URL-addressable analysis)
├── Setup        CV + job ad side by side, each showing what was read,
│                each correctable — one screen, two panels, not two steps
├── Report       verdict ▸ fix-first ▸ requirement evidence ▸ skills ▸
│                alignment ▸ workbench        (left rail jumps between them)
├── Workbench    promoted to a peer of the report, with draft history
└── Compare      one CV against several ads (new; the real job-seeking case)

Reference
├── Method and evidence      (unchanged in content)
└── Settings / data handling
```

Rationale: the current three steps enforce an order that the data does not
require — the two documents are independent until the comparison. Merging them
into one setup screen with two panels removes a whole navigation decision while
keeping the "show what was read, let me fix it" contract. The report then
becomes a workspace with a persistent section rail, which solves §B4 and §B8
together.

# F. Recommended component architecture

Formalise `design.py` into a small component library with one rule: **a view
never writes raw HTML**.

| Component | Replaces | Notes |
|---|---|---|
| `Section(title, density)` | ad-hoc `rule()` calls | three density levels, so hierarchy is expressed structurally |
| `MetricRow(stats[])` | four-column `st.columns` + `stat` | responsive by definition |
| `EvidenceLedger(rows, filters)` | inline HTML loop | owns filtering, sorting and the empty case |
| `StrengthBar(score, bands)` | (new) | the missing encoding for requirement scores |
| `DataTable(df, emphasis, formats)` | bare `st.dataframe` | number formatting, in-cell bars, column config in one place |
| `DocumentPanel(profile, on_correct)` | step-1 and step-2 blocks | one component, two instances — CV and ad, both correctable |
| `DraftStudio(target, history)` | `_workbench` | iteration loop, draft history, copy action |
| `StatusChip(status)` | three vocabularies | one vocabulary, one component |
| `Stages(steps, current)` | existing but unused | wire it in, or delete it |

Also: extract `_read()` and the error vocabulary into `app/errors.py` so messages
are defined once; add a render smoke test per screen (AppTest already proved
viable) to stop screens silently losing features again.

# G. Recommended design system

Keep the marked-up-document concept and the palette; add the missing layers.

- **Tokens:** promote spacing (4/8/12/16/24/32/48), radii (2/4), border widths
  and two shadow levels into named Python constants, as the colours already are.
  No inline paddings in rules.
- **Type scale:** fix a five-step scale (32/20/16/14/12.5) with line heights;
  today sizes are chosen per rule.
- **Status vocabulary (single):** `Strong · Partial · Weak · Not assessed`, one
  colour and one glyph each, used in the ledger, the tables, the workbench and
  the PDF.
- **Contrast:** darken amber to ≈ `#8A5E10` for small text on the wash; verify
  every pair at 4.5:1.
- **Widget skin:** one stylesheet section that restyles the six native widgets
  actually used (uploader, dataframe, selectbox, data editor, text area, radio)
  to the token set, removing the two-language problem.
- **Charts:** one house chart style — horizontal bars with in-place labels,
  drawn as SVG through a single component so they inherit tokens; reserve the
  ring for the one indicator.
- **Semantics:** real `<h2>`/`<h3>` elements, `aria-hidden` on decorative
  glyphs, captions on every table, a skip link.

# H. Recommended redesign roadmap

**Phase 0 — restore what was lost (half a day).** Wire `jd_parse_quality` back
in; add JD-side corrections; either wire in `stages` or delete it; remove dead
CSS and orphaned functions. No visual change. *Exit: no capability exists in code
that a user cannot reach.*

**Phase 1 — one navigation model (1–2 days).** Merge steps 1 and 2 into a
two-panel setup screen; make the section rail the report's navigation; make the
sidebar reference-only. *Exit: a first-time user reaches a report without a
navigation decision, and can get back to either document in one click.*

**Phase 2 — design-system consolidation (2 days).** Spacing/type tokens, one
status vocabulary, native-widget skin, contrast fixes, heading semantics, skip
link, table captions. *Exit: a screenshot of any screen is recognisably one
product; an automated contrast check passes.*

**Phase 3 — make the data visible (2 days).** `StrengthBar` for every
requirement; distribution view of requirement strengths; restore category
breakdown and keyword alignment as first-class views; before/after visual for the
re-check. *Exit: every number shown has a visual and a way to see what is behind
it.*

**Phase 4 — the workbench as a workspace (2 days).** Draft history, copy action,
side-by-side "today vs your draft", and inline editing from the ledger. *Exit: a
user can iterate on three drafts without leaving the section.*

**Phase 5 — persistence and multi-ad compare (3 days).** URL-addressable
sessions, saved runs, and one CV against several ads with a coverage matrix.
*Exit: a session survives a refresh and a user can rank three ads by evidence.*

**Phase 6 — verification (1 day).** Render smoke test per screen, keyboard-only
pass, screen-reader pass on the ledger, mobile pass at 390 px, cold-start budget
(< 5 s to interactive, by deferring encoder load until the first comparison).

Phases 0–2 are the ones that change how the product *feels*; 3–5 are what make it
read as a research instrument rather than a form with a score.
