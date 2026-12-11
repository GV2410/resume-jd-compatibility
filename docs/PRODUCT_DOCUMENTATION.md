# Product documentation

Everything that exists in this project, what each part does, and how it fits
together. Written to be read by someone who did not build it: a supervisor, an
examiner, or whoever maintains it next.

- **What it is:** a research and analysis application for resumes, job
  descriptions and the relationship between them.
- **Audience:** job seekers tailoring a resume to a specific posting, and anyone
  studying how resumes line up with stated requirements.
- **Promise:** show which requirements a posting states, which of them the resume
  evidences, quote the line that evidences each one, and say honestly what is
  missing.
- **Deliberate non-promise:** no claim to beat applicant tracking systems, no
  prediction of hiring outcomes, and no wording that invites a user to claim
  skills they do not have.
- **No commercial layer:** the application has no pricing, plans, limits, credits
  or payment code. Every feature is available to every user.

---

## 1. The product in one pass

A person pastes a CV and a job description. The system:

1. extracts text from PDF/DOCX, masks contact details, and splits the CV into
   sections and sentence-sized units;
2. reads the posting line by line, sorting each into requirement, responsibility,
   company blurb or other, and marking required vs preferred;
3. matches every requirement to the CV line that best supports it, using meaning
   rather than keywords;
4. scores five components, combines the ones that apply into a single indicator,
   and classifies every named skill as evidenced, named-only or absent;
5. produces a prioritised, truthful improvement plan and interview topics drawn
   from the posting itself;
6. optionally adds salary and vacancy context for the role and a research
   checklist for the employer, and exports the whole thing as a PDF.

Everything runs locally in the server process. No CV text is sent to a
third-party service.

---

## 2. Application structure

```
WORKSPACE                                    REFERENCE
Setup ▸ Overview ▸ Requirements ▸ Skills     Method & evidence
      ▸ Workbench ▸ Compare ads ▸ Report     Settings
```

Setup is one screen with two panels (CV and job ad), because the documents are
independent until they are compared — an earlier build forced them into
sequential steps, which was a decision the data did not require. Each panel shows
what was extracted, flags low-confidence parsing, and is fully correctable.

Every section is URL-addressable (`?section=skills`), so a view survives a
refresh and can be sent to someone. The left rail and the address bar stay in
step: the URL wins when it changes (a deep link), app state wins otherwise.

| Section | Answers |
|---|---|
| **Setup** | What did the tool read from each document, and is any of it wrong? |
| **Overview** | What is the result, what is strongest, what are the biggest gaps, what next? |
| **Requirements** | For each requirement, which line of my CV supports it and how strongly? |
| **Skills** | Which named skills are evidenced, which are gaps, by category and key term? |
| **Workbench** | What would a line I draft actually cover? |
| **Compare ads** | Which of the ads I have analysed does my CV evidence best? |
| **Report** | What changed after I edited, and can I keep a copy? |

### The line workbench

The distinctive feature, and the reason the tool is not another rewriter.
Competing products generate replacement text with a language model; this one
measures what the user writes. From the requirement × sentence similarity matrix
already computed for the report (`src/workbench.py`):

- **Leverage** — how many of the ad's requirements each CV line is the best
  evidence for. Some lines carry the application; most carry nothing.
- **Dead weight** — lines that are the best evidence for nothing and match
  nothing closely. Not bad lines, but for *this* ad they are where space can be
  found for what is missing.
- **What a rewrite buys** — the user drafts a line; the tool shows the strength
  it reaches for every requirement against the strongest evidence already in the
  CV, with the requirement under work pinned first, and labels each row
  *covers it* / *stronger* / *no change* / *addresses something else*.
- **Truthfulness check** — a draft naming a skill that appears nowhere else in
  the CV raises a warning. Because the system never generates the claim, the
  constraint is enforceable rather than aspirational.

### Required vs preferred

The distinction is visually explicit on the job description page: two panels,
the required one outlined in the primary colour, each skill also carrying its
level in the sortable table below. The match report sorts by requirement level
first, so required gaps are always at the top.

### States

Every page has a written empty state that says what to do next
(`design.empty_state`). Analysis shows a named sequence — reading the document,
extracting skills and history, reading requirements, comparing, preparing
insights — rather than a blank spinner (`design.stages`). Errors are written for
the person: an unsupported file says which formats work; a password-protected or
damaged file says to re-save or paste; a scan says to paste the text. Raw
exceptions are caught at the router and logged, never shown.

### Interface design

One visual idea: a marked-up document. Margin blue (`#23407A`) for structure,
green/amber/red annotation marks for evidence strength, IBM Plex Sans for the
interface and IBM Plex Serif for anything quoted from the user's own CV, so a
quoted line is always visually distinct from our commentary. Hairline rules
carry section labels instead of stacking identical cards. Colour never carries
meaning alone — every strength mark has a text label and a distinct glyph.
Defined in `app/design.py`; the Streamlit theme is in `.streamlit/config.toml`.

**Accessibility.** Status is never carried by colour alone — every strength or
status has a text label and its own glyph. Focus is visible
(`:focus-visible` outline), charts carry titles and `<title>` tooltips inside
the SVG, `aria-label` describes the indicator dial, decorative glyphs are
`aria-hidden`, and reduced-motion preferences are respected.

**Responsive.** The layout is fluid to a single column on narrow screens; the
sidebar collapses; component rows and metric grids reflow; tables scroll inside
their own container so the page never scrolls sideways.

---

## 3. Architecture

```
app/tokens.py      design tokens as CSS custom properties + Python mirror
app/components.py  the component library — the only code that writes markup
app/views.py       the seven workspace sections and two reference pages
app/app.py         AppShell: rail, top bar, URL routing, error boundary

src/               analysis library — shared by the app, the scripts and the paper
  parser.py             PDF/DOCX/TXT -> text, scanned-PDF detection
  preprocessing.py      cleaning, PII masking, sentence units, section detection
  profiles.py           builds the structured CV profile
  info_extraction.py    experience years (merged date ranges), degree level
  jd_parser.py          posting -> typed, importance-tagged requirement units
  skill_normalization.py taxonomy loading, alias compilation, canonical names
  skill_extraction.py   dictionary matching with evidence sentences
  tfidf_matcher.py      TF-IDF cosine, BM25, character n-grams
  semantic_matcher.py   MiniLM encoder (ONNX), whole-doc + requirement-level matching
  feature_engineering.py features A–G, protected-attribute guard, components
  recommendations.py    gap report, truthful roadmap, interview topics, re-check
  models.py             feature sets, grouped CV, model bundles
  explainability.py     exact linear SHAP, plain-language explanation
  statistical_analysis.py cluster-aware tests used by the research scripts
  evaluation.py         extraction scoring, threshold calibration, gap agreement
  data_audit.py         duplicate/leakage auditing, doubly-disjoint splits
  sampling.py           pooled pair sampling, blinded annotation sheets
  visualization.py      paper figures
  insights.py           resume, JD and match summaries for the screens
  workbench.py          line leverage, dead weight, draft scoring
  settings.py           optional keys, read from secrets or the environment
  report.py             PDF report
  pipeline.py           orchestration: analyze() and batch_features()
```

The app never reimplements analysis. `pipeline.analyze()` is the only entry
point it calls, which is why screen numbers and paper numbers cannot drift apart.

### Data flow for one check

```
upload ──► parser.extract_text
            └─► preprocessing: normalise ▸ mask PII ▸ repair headers ▸ sections ▸ sentences
                 └─► profiles.build_resume_profile ──┐
posting ─► jd_parser.parse_jd ───────────────────────┤
                                                     ▼
                     pipeline.compute_features: TF-IDF ▸ whole-doc SBERT ▸
                     requirement-level SBERT ▸ feature_engineering
                                                     ▼
             components ▸ indicator ▸ gap report ▸ roadmap ▸ interview topics
                                                     ▼
                              screen report ──► report.build_report (PDF)
```

---

## 4. How each number is produced

**Skill match** — share of the skills named in the posting that appear in the CV.
Skills come from a hand-curated taxonomy of 175 canonical skills with aliases
(`data/skills/skills_seed.csv`). Matching is longest-alias-first without
overlaps, with explicit handling for ambiguous short forms: `C` does not match
inside `C++`, `R` does not match `R&D`, `Excel` is case-sensitive so "excel in
teamwork" is not a spreadsheet skill.

**Requirement evidence** — every requirement is embedded with all-MiniLM-L6-v2
and compared with every CV sentence; the best match becomes the quoted evidence.
The component is the share of requirements above a similarity threshold. *The
thresholds (0.45 / 0.60) are provisional* and the interface says so: the bands
are labelled "match strength", never "missing".

**Experience** — years are estimated from date ranges in the experience section,
merging overlapping jobs so two concurrent roles are not double-counted; "5+
years" in a summary is the fallback. Compared against the minimum the posting
states, capped at 100.

**Education** — highest degree found in the CV against the minimum the posting
states, on a 0–4 scale. Not applicable when the posting states nothing.

**Key terms** — share of the posting's most distinctive terms that appear in the
CV, by TF-IDF weight where a background corpus is available and by frequency
otherwise.

**Indicator** — the equal-weight mean of the components that apply. Components
that do not apply are excluded and the weights renormalised, so a posting that
states no degree requirement neither helps nor hurts. A trained model would
replace this, but only if it passes held-out validation (§6).

**Skill status** — *Evidenced* (named and supported by an experience/project
line), *Named only* (in the skills list with no supporting line), *Absent*.
This distinction is the reason the tool cannot be gamed by adding a list of
keywords, and the re-check screen warns when someone tries.

---

## 5. Safety rules built into the product

1. **Truthfulness.** Every recommendation about a missing skill says: if you
   have used it, describe where and how; if you have not, treat it as a learning
   goal rather than adding it to the CV. Enforced in `recommendations.py` and
   covered by a test (`test_roadmap_is_truthful`).
2. **No protected attributes.** `feature_engineering._check_no_protected`
   raises if any feature name matches age, gender, name, location, nationality,
   religion, caste, marital status, photo, graduation year or university rank.
3. **Deployment gate.** The pipeline loads a trained model only if its bundle
   records `validated_for_deployment = True`. The current research model does
   not, so the transparent indicator is used instead.
4. **Honest fallbacks.** If the sentence encoder is unavailable, semantic
   features are set to missing rather than silently substituted by a lexical
   stand-in, and the interface says the model is not loaded.
5. **Privacy.** E-mails, phone numbers, URLs and a probable name line are masked
   before analysis. CVs stay in memory; only usage counters and the API cache
   touch disk.

---

## 6. What has and has not been validated

Validated on public human-ranked data (30 CVs × 5 vacancies, two annotators):
truncating long documents reverses agreement with human rankings, so the product
matches at requirement level; and a model that scored well under ordinary
cross-validation failed when tested on an unseen vacancy, so it is not shipped.
Full results in `paper/paper_draft.md` §6, method in `docs/MODEL_AND_TRAINING.md`.

Not yet validated: skill-extraction accuracy against a gold set, the similarity
thresholds behind the strength bands, and whether the improvement plan actually
improves outcomes. The interface labels each of these as provisional rather than
implying precision the evidence does not support.

---

## 7. Running and deploying

```bash
pip install -r requirements.txt
python scripts/fetch_minilm.py         # encoder, hash-verified
streamlit run app/app.py
```

**Docker / Render / Fly / Railway** — `Dockerfile` builds a self-contained image
that downloads and verifies the encoder at build time and serves on port 8080
with a health check at `/_stcore/health`. `render.yaml` is a one-click Render
service with a 1 GB disk mounted at `/app/data` so usage counters and the API
cache survive restarts.

**Streamlit Community Cloud** — point it at `app/app.py`, add secrets in the
dashboard, and add `python scripts/fetch_minilm.py` as a setup step (or let the
first run fetch it; the app falls back gracefully meanwhile).

**Configuration.** None required. The application needs no API keys, no account
and no database; it runs entirely on the CV and the ad the user provides.

**Resource use.** The encoder is ~90 MB on disk and ~150 MB resident. A check on
a typical CV and posting takes about a second on a small CPU instance. The app
holds one encoder per process, cached with `st.cache_resource`.

---

## 8. Operating it

---

## 9. Testing

85 tests (`python -m pytest tests -q`), including interface acceptance tests:

- extraction edge cases (`C++` vs `C`, `R&D`, "excel in teamwork", sales tax);
- PII masking that preserves year ranges;
- experience estimation with overlapping and open-ended date ranges;
- the protected-attribute guard;
- grouped cross-validation leakage, exact SHAP additivity to 1e-8;
- the encoder reproducing published reference similarities to four decimals;
- truthfulness of generated recommendations;
- the insights layer: resume overview, JD required/preferred split, segmentation
  quality, match table, alignment wording;
- the workbench: leverage ordering, dead-weight subset, draft gain ranking, and
  the unsupported-claim warning;
- PDF generation;
- **interface contract**: every text token >= 4.5:1 on every surface and control
  borders >= 3:1 (computed, not asserted); one status vocabulary; views contain
  no raw markup; no monetisation vocabulary; and a render smoke test per section,
  so a refactor cannot silently orphan a feature again.

---

## 10. Roadmap

**Before any public deployment:** a privacy notice and terms page (India's DPDP
Act applies to resumes, and GDPR if EU users are involved), and event-level
analytics that record usage patterns rather than document content.

**Next in the application:** calibrate the strength bands against human
judgement (the study in progress); measure extraction accuracy against a gold
set; multi-posting comparison so one resume can be checked against several roles
at once, which would turn the Research page's single-role view into genuine
trend analysis; and saved sessions so a user can see how a resume evolved.
