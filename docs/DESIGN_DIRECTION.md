# Product design direction

Built on `docs/UX_AUDIT.md`. This document is the specification the redesign is
implemented against: tokens are exact, components have contracts, and every
contrast ratio quoted here was computed, not estimated.

The product has **no monetisation component**. Nothing below introduces pricing,
plans, credits, upgrades or any revenue surface.

---

## 1. Positioning, translated into design decisions

The product is career intelligence: resume analytics, job-description research
and skill intelligence over two documents the user supplies. It is not a chatbot,
not a resume checker, not a college dashboard, not a marketing site.

Positioning only matters if it changes concrete choices. It changes these:

| Because the product is… | The interface does this | Not this |
|---|---|---|
| An analysis instrument | Leads with **what was measured** and lets the number be inspected | Leads with a score and a congratulation |
| Research-oriented | States method and its limits inline (*"bands not calibrated — read the quoted line"*) | Hides method behind a help link |
| Evidence-based | Quotes the user's own line next to every claim, in a distinct serif | Paraphrases their CV back at them |
| Calm | One accent colour, one ring, hairline structure, no motion beyond state changes | Gradient hero, animated counters, five accent colours |
| Credible | Shows extraction confidence and lets everything be corrected | Presents extraction as fact |
| Premium without commerce | Spends its quality budget on typography, spacing discipline and data density | Spends it on shadows, glass, badges |

**The one memorable element** stays the requirement–evidence ledger. Everything
else is deliberately quiet so that it reads first.

---

## 2. Information architecture

The workflow is: understand the documents → analyse → compare → explain → surface
insight. The audit's key structural finding drives the IA: the two documents are
independent until comparison, so forcing them into sequential steps creates a
decision the data does not require.

```
WORKSPACE (one analysis, URL-addressable)
│
├── Setup            two panels: Resume · Job description
│                    each shows what was read, each correctable, each with its own
│                    confidence signal. Compare enables when both are present.
│
├── Overview         the dashboard (§5): state, result, strengths, gaps, next step
├── Requirements     the evidence ledger — every requirement, its supporting line
├── Skills           matrix and gap analysis
├── Workbench        draft a line, measure what it covers
└── Report           assembled narrative + export
│
REFERENCE
├── Method & evidence
└── Settings & data handling
```

Rules: the left rail moves between workspace sections and never changes what is
analysed; Setup is reachable from every section in one click; section state is
preserved when moving between sections.

---

## 3. Design tokens

CSS custom properties on `:root`, mirrored as Python constants for SVG
components. No literal colours, spacings or sizes anywhere else.

### 3.1 Colour — surfaces and text

```css
--surface:        #FFFFFF;   /* page                                   */
--surface-raised: #FAFAF9;   /* panels sitting on the page             */
--surface-sunken: #F4F4F2;   /* inputs, table headers, code            */
--ink:            #14181F;   /* primary text      17.8:1 on surface    */
--ink-muted:      #5A6472;   /* secondary text     6.0:1               */
--ink-subtle:     #646D7A;   /* metadata           5.2:1 / 4.8 sunken  */
--accent:         #1F3A6E;   /* single accent     11.1:1               */
--accent-weak:    #EAF0FA;   /* accent tint background                 */
```

`--ink-subtle` was set to `#646D7A` after `#767F8C` measured 4.05:1 on white and
3.68:1 on the sunken surface — both below the 4.5:1 requirement.

### 3.2 Colour — status (never colour alone)

| Token | Value | On surface | On tint | Glyph | Word |
|---|---|---|---|---|---|
| `--strong` | `#1A6B4C` | 6.46:1 | 5.71:1 on `#EAF3EE` | ● | Strong |
| `--partial` | `#8A5E10` | 5.69:1 | 5.12:1 on `#FBF2E0` | ◐ | Partial |
| `--weak` | `#A6372B` | 6.56:1 | 5.71:1 on `#FBECEA` | ○ | Weak |
| `--info` | `#2A4E8F` | 8.12:1 | 7.10:1 on `#EAF0FA` | ▪ | Note |
| `--neutral` | `#646D7A` | 5.24:1 | — | · | Not assessed |

**One status vocabulary everywhere** — ledger, tables, workbench, PDF — replacing
the three vocabularies the audit found (Strong/Moderate/Weak,
Matched/Partial/Missing, covers-it/stronger/no-change).

### 3.3 Colour — borders (WCAG 1.4.11 needs 3:1 for control boundaries)

```css
--hairline:  #E2E0DC;   /* 1.32:1 — decorative dividers ONLY           */
--border:    #8F8D85;   /* 3.32:1 — inputs, buttons, focusable edges   */
--chart-grid:#E8E7E3;   /* gridlines, never the only encoding          */
```

The audit's `#CFCEC9` control border measured 1.58:1 and cannot be used on
interactive edges.

### 3.4 Typography

Two roles, one superfamily. IBM Plex Sans for interface; IBM Plex Serif **only**
for text quoted from the user's documents, so a quotation is never mistaken for
our commentary.

| Token | Size / line-height | Weight | Use |
|---|---|---|---|
| `--t-display` | 30 / 34 px | 600 | workspace title, one per screen |
| `--t-h2` | 19 / 26 px | 600 | section heading (`<h2>`) |
| `--t-h3` | 15.5 / 22 px | 600 | sub-section, card title |
| `--t-body` | 14.5 / 22 px | 400 | body |
| `--t-quote` | 14.5 / 23 px | 400 serif | quoted CV or ad text |
| `--t-meta` | 12.5 / 17 px | 400 | labels, units, provenance |
| `--t-metric` | 26 / 30 px | 600, tabular | metric values |

Measure ≤ 72 characters. Numerals tabular everywhere a number can change.

### 3.5 Spacing, radius, shadow, motion

```css
--s-1:4px; --s-2:8px; --s-3:12px; --s-4:16px; --s-5:24px; --s-6:32px; --s-7:48px;
--r-sm:2px; --r-md:4px; --r-lg:6px;          /* nothing rounder          */
--shadow-1: 0 1px 2px rgba(20,24,31,.06);    /* raised panels            */
--shadow-2: 0 8px 24px rgba(20,24,31,.10);   /* drawers/modals only      */
--motion-fast:120ms; --motion-base:180ms; --ease:cubic-bezier(.2,0,.2,1);
--z-drawer:40; --z-modal:50; --z-toast:60;
```

Motion answers user action only (open, expand, confirm). No entrance animations,
no animated counters. `prefers-reduced-motion` disables all of it.

### 3.6 Element styles

- **Buttons.** Primary: `--accent` fill, white text, `--r-md`, 8/16 px padding.
  Secondary: transparent, `--border` edge, `--accent` text. Quiet: text only.
  Destructive: `--weak` edge. One primary per screen region. Disabled buttons
  keep 3:1 edge contrast and state *why* in adjacent text, never a tooltip alone.
- **Inputs.** `--surface-sunken` fill, `--border` edge, `--r-md`, label always
  visible above, help text below in `--t-meta`, error text in `--weak` with a ○
  glyph. Never placeholder-as-label.
- **Cards.** `--surface-raised`, 1px `--hairline`, `--r-lg`, `--s-5` padding,
  `--shadow-1`. Cards group *related* facts; a single number gets a MetricCard,
  never a card of its own with a border.
- **Tables.** Header row `--surface-sunken`, `--t-meta` uppercase-free labels,
  1px `--hairline` row rules, numeric columns right-aligned and tabular, one
  emphasis column allowed per table, in-cell bars for proportions.
- **Badges.** `--r-sm`, 1px status-coloured edge at 20% alpha, status glyph +
  word, `--t-meta`.
- **Alerts.** Left rule 3px in status colour, matching tint background, title in
  `--t-h3`, body in `--t-body`, and always a next action.
- **Tooltips.** Supplementary only — never the sole carrier of meaning.
  `--ink` background, white text, `--r-sm`, 150 ms delay, dismissible on Escape.
- **Navigation.** Left rail: 13 px labels, 36 px rows, active row gets an
  `--accent` 2px left edge plus `--accent-weak` fill plus `aria-current="page"`.
- **Drawers.** Right-side, 420 px, `--shadow-2`, focus trapped, Escape closes,
  used for detail-on-demand (a requirement, a skill) so the underlying list keeps
  its scroll position.

---

## 4. Component system

**Reuse before create.** Of the 21 components requested, 9 already exist in
`app/design.py` and are improved rather than replaced; 4 exist but are orphaned
and get wired in or deleted; 8 are genuinely new.

| Component | Status | Source / action |
|---|---|---|
| `AppShell` | new | wraps `app.py` routing + rail + content column |
| `Sidebar` (left rail) | improve | replaces `st.radio` navigation |
| `TopBar` | new | document context + Setup link + export menu |
| `PageHeader` | improve | from `rule()`, gains subtitle + actions slot |
| `SectionHeader` | improve | `rule()` with three density levels |
| `MetricCard` | improve | from `stat()`, gains trend/delta + inspect affordance |
| `InsightCard` | improve | from `note()`, gains title + action |
| `SkillBadge` | improve | from `.pill` CSS, gains status + importance |
| `SkillMatchRow` | improve | from `ledger_row()` |
| `SkillMatrix` | new | skills × (resume, ad, status, importance) grid |
| `MatchIndicator` | improve | from `score_dial()`, adds band labels |
| `AnalysisProgress` | wire in | `stages()` exists, currently unused |
| `UploadZone` | new | wraps `st.file_uploader` with states and copy |
| `EmptyState` | improve | from `empty_state()` |
| `ErrorState` | new | extract from the 7 ad-hoc `st.error` sites |
| `LoadingState` | improve | skeletons + `AnalysisProgress` |
| `DataTable` | new | wraps `st.dataframe` with formats, emphasis, caption |
| `FilterPanel` | improve | from inline selectboxes |
| `ChartContainer` | new | title, unit, source, caption, a11y description |
| `DetailDrawer` | new | requirement/skill detail without losing place |
| `ExportMenu` | improve | wraps existing `build_report()` |
| `StatusChip` | wire in | `status_chip()` exists, currently unused |
| `StrengthBar` | new | the missing encoding for requirement scores |
| `DocumentPanel` | new | CV/ad panel: read-back + correction + confidence |

Contracts follow one rule: **a view never writes raw HTML.** Views compose
components; components own their markup, escaping, states and ARIA. Every
component supports `empty`, `loading`, `error` and `ready`.

Three components deserve their contracts spelled out.

**`DocumentPanel(kind, profile|None, on_correct, confidence)`** — the Setup
screen is two of these. Shows what was extracted (counts, sections, dates), a
confidence signal derived from existing logic (`jd_parse_quality` for ads,
section-detection coverage for CVs), and inline correction. This single component
fixes two audit findings: ad misparsing becomes visible again, and job-description
corrections become reachable.

**`StrengthBar(score, bands, label)`** — horizontal bar, 0–1, with the calibration
bands marked as ticks and the status glyph at the end. This is the encoding the
nine requirement scores currently lack.

**`SkillMatrix(rows, groupBy)`** — the skill-intelligence surface: skills down,
(in resume · in ad · importance · status · evidence) across, grouped by category,
sortable, filterable, with the gap rows visually weighted.

---

## 5. Dashboard (Overview)

Not a grid of metric cards. It answers five questions in reading order, and
nothing else appears above the fold.

```
┌──────────────────────────────────────────────────────────────────────┐
│ Junior Data Analyst · Acme            [Setup] [Export ▾]             │  ← context
├──────────────────────────────────────────────────────────────────────┤
│ 4 of 9 required points have weak or no evidence in your CV.          │  ← 2. result
│ Fix those first — they are what screening reads.                     │     in words
│                                                                      │
│  ╭────────╮   Skill match        ████████░░░░  62                    │
│  │   60   │   Requirement evid.  ██░░░░░░░░░░  14      [what is this?]│
│  │  /100  │   Experience         ████████████ 100                    │
│  ╰────────╯   Education          ████████████ 100                    │
│               Key terms          ███░░░░░░░░░  27                    │
├──────────────────────────────────────────────────────────────────────┤
│ Strongest evidence (3)            │ Biggest gaps (3)                 │  ← 3 & 4
│ ● Power BI dashboards → "Built…"  │ ○ Data cleaning   required       │
│ ● 1+ yrs experience  → "Data…"    │ ○ Attention to detail  required  │
│ ● Degree requirement → "B.Sc…"    │ ◐ Communication   listed only    │
├──────────────────────────────────────────────────────────────────────┤
│ Next: 4 requirements need evidence →  [Open Requirements]            │  ← 5. next
└──────────────────────────────────────────────────────────────────────┘
      everything else lives one click deeper (progressive disclosure)
```

Question 1 (*what has been analysed?*) is answered by the TopBar context and the
Setup panels, not by status cards — the documents are named, so their presence is
self-evident.

Progressive disclosure: three strongest, three biggest gaps, one recommended next
action. Full ledger, matrix, workbench and report are sections, not previews.

---

## 6. Visualisation

Charts must carry information, and each one states what it encodes.

| Surface | Encoding | Why |
|---|---|---|
| Overall indicator | one ring, band-labelled | a single bounded proportion |
| Five components | horizontal bars, shared 0–100 axis | comparison across a common scale |
| Requirement strengths | `StrengthBar` per requirement + a distribution strip | the missing encoding; the strip shows *shape* (uniformly weak vs two holes) |
| Skill gaps | `SkillMatrix` grid with status glyphs | categorical × categorical is a matrix, not a chart |
| Category coverage | horizontal bars, matched / required | restores the orphaned `category_breakdown` |
| Before/after re-check | slope lines per requirement | shows which requirement moved, which is the question |

House style: horizontal bars with in-place labels; one accent plus status colours
only; `--chart-grid` gridlines; no legend where direct labelling works; every
chart in a `ChartContainer` carrying title, unit, source and a text alternative.

Banned: donut as a general-purpose chart (the existing three-segment donut becomes
a labelled bar), 3D, gradients as decoration, animated draw-on, dual axes.

---

## 7. Responsive

Desktop-first, but each breakpoint gets its own hierarchy rather than a squeeze.

**Desktop ≥ 1080 px.** Left rail 220 px + content 860 px. Setup is two panels
side by side. Ledger is two columns (requirement | evidence). Drawers open right.

**Tablet 720–1079 px.** Rail collapses to icons + labels on hover/focus; Setup
panels stack with a sticky document switcher; ledger stays two columns; drawers
become full-height sheets.

**Mobile < 720 px.** Different hierarchy, not a narrower desktop:

1. Verdict sentence and indicator first; components collapse behind *Show the
   five components*.
2. **Gaps before strengths** — on a phone the user is triaging, not reviewing.
3. The ledger becomes stacked cards: requirement, status chip, quoted line — never
   a horizontally scrolling table.
4. `SkillMatrix` becomes a grouped list with status chips.
5. Section navigation becomes a bottom sheet; the rail is hidden.
6. Actions (Setup, Export) move into a sticky bottom bar with 44 px targets.

No horizontal scrolling anywhere in the main interface.

---

## 8. Accessibility

Requirements, with the audit gaps closed:

- Semantic `<h1>/<h2>/<h3>` (custom divs styled as headings are replaced), one
  `<main>`, `<nav aria-label="Sections">`, a skip link as the first focusable.
- Full keyboard path: rail → section content → drawer (trapped, Escape closes,
  focus restored). No mouse-only affordance.
- `:focus-visible` 2px `--accent` ring with 2px offset on every interactive
  element.
- Status never colour-only: glyph + word + colour everywhere.
- Decorative glyphs `aria-hidden="true"` — this fixes the ledger's `▰▰▰` being
  read aloud.
- Every table has a `<caption>` or accessible name; every chart has a text
  alternative summarising the encoded values.
- Contrast: all text tokens ≥ 4.5:1 on all three surfaces (§3.1–3.2), control
  borders ≥ 3:1 (§3.3) — verified by computation, re-checked in CI.
- Inputs keep visible labels; errors are announced via `role="status"` and say
  what to do next.

---

## 9. Performance

Budgets, given a measured 12.4 s cold start, 1.61 s first analysis, 0.07 s repeat:

| Budget | Target | How |
|---|---|---|
| Time to interactive (cold) | < 5 s | defer encoder load until the first comparison; Setup needs only the parser |
| Re-render after a widget change | < 150 ms | keep results in session state; never recompute on filter changes |
| Analysis (warm) | < 0.5 s | unchanged — already 0.07 s |
| New runtime dependencies | **zero** | charts as inline SVG through `ChartContainer`; no charting library |
| Fonts | 2 families, 3 weights | `display=swap`, preconnect |

Rules: no animation on scroll, no polling, no recomputation for presentation
changes, and no dependency added where the existing stack suffices.

---

## 10. Build order

Follows the audit roadmap; each phase leaves the app working and testable.

| Phase | Work | Exit criterion |
|---|---|---|
| **0. Restore** | `DocumentPanel` surfaces `jd_parse_quality`; JD corrections reachable; wire `AnalysisProgress`/`StatusChip` or delete; remove dead CSS | No capability exists in code that a user cannot reach |
| **1. Tokens** | `design.py` → CSS variables + Python mirror; restyle the six native widgets used; semantic headings, skip link, focus ring | One screenshot of any screen reads as one product; contrast check passes in CI |
| **2. Shell & IA** | `AppShell`, `Sidebar`, `TopBar`, `PageHeader`; Setup merges steps 1–2; section rail replaces step bar | A first-time user reaches Overview without a navigation decision; back to either document in one click |
| **3. Data surfaces** | `DataTable`, `StrengthBar`, `SkillMatrix`, `ChartContainer`; restore category coverage and keyword alignment | Every number shown has a visual and a route to what is behind it |
| **4. Depth** | `DetailDrawer`, `FilterPanel`, workbench with draft history, before/after slope | A user iterates three drafts without leaving the section |
| **5. Responsive & a11y** | mobile hierarchy (§7), keyboard pass, screen-reader pass on ledger, 390 px pass | Keyboard-only and 390 px journeys complete end to end |
| **6. Persistence** | URL-addressable analysis, saved runs, multi-ad compare | A session survives refresh; three ads ranked by evidence |

Phases 0–2 change how the product feels; 3–4 make it read as an analysis
instrument; 5–6 make it dependable.

**Not in scope, deliberately:** rewriting any analysis logic in `src/`. The
redesign is a frontend programme around a library that is already tested and
already shared with the research pipeline.

---

## 11. Acceptance criteria

The redesign is done when:

1. No screen contains raw HTML written by a view.
2. One status vocabulary appears in the ledger, tables, workbench and PDF.
3. Every requirement score has a visual encoding.
4. Every extracted value on both documents is correctable, and a badly parsed ad
   says so before the report is read.
5. Keyboard-only completion of setup → overview → requirements → workbench →
   export.
6. All text meets 4.5:1 and all control borders 3:1, checked automatically.
7. Cold start under 5 s to an interactive Setup screen.
8. No new runtime dependency was added.
9. A render smoke test exists per section, so a future refactor cannot silently
   orphan a feature again.
