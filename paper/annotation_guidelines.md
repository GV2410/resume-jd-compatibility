# Annotation guidelines (v0.1, for the pilot round)

These guidelines produce the human reference standard for Studies 2 and 3.
Revise them after the pilot round (below), record every change in
`decision_log.md`, and freeze them before the main round.

## General rules

- **Blinding.** You see the masked JD and resume text only. You never see the
  tool's scores, the sampling source of a pair, or another annotator's labels.
- **Judge the evidence on the page.** Do not reward a skill that is only listed
  without any sign of use, and do not penalise a candidate for describing a skill
  in different words from the JD.
- **Ignore identity.** Name, gender, age, nationality, photographs, address,
  university prestige and graduation year are not evidence. Most are masked; if one
  slips through, ignore it and note it in `notes`.
- **Work in one sitting of at most 45 minutes**, then take a break. Fatigue lowers
  agreement.
- **Record uncertainty** in `confidence_1_3` (1 = guess, 2 = fairly sure,
  3 = sure) rather than skipping a pair.

## Task A — pair relevance (`pair_sheet_<annotator>.csv`)

Question: *If you were screening applicants for this JD, how well does this resume
match the stated requirements?*

| Grade | Meaning | Typical evidence |
|---|---|---|
| **2 — Strong** | Would clearly be shortlisted for a closer look | Meets most required items with described evidence; no major gap in the core requirement |
| **1 — Partial** | Plausible but with clear gaps | Meets some required items, or the right field with the wrong seniority or stack |
| **0 — Weak** | Would not be considered | Different field, or most required items absent |

Worked examples (fictional, for calibration):

- JD: junior data analyst (SQL, Python, Power BI; 1+ years). Resume: data-analyst
  intern who describes SQL queries and Power BI dashboards, and lists Python.
  **Grade 2** — core requirements evidenced; Python listed but plausible.
- Same JD. Resume: Java backend developer with 4 years and no analytics work.
  **Grade 1** — strong SQL, but not the analytics role described.
- Same JD. Resume: retail sales associate with Excel.
  **Grade 0**.

## Task B — requirement status (`requirement_sheet.csv`)

For each JD requirement line, mark `status_met_partial_unmet`:

- **Met** — a resume line clearly shows this requirement. Paste that line (or its
  first ten words) into `evidence_quote`.
- **Partial** — related but weaker evidence (adjacent tool, less experience,
  listed but not demonstrated). Paste the closest line.
- **Unmet** — no supporting evidence anywhere in the resume.

If a line is not really a requirement (company description, benefits), write
`not_a_requirement` in the status column. These labels also measure the JD
parser's accuracy.

## Task C — extraction gold set (`gold_extraction.csv`)

One row per document: `doc_id, doc_type (resume|jd), text, gold_skills,
gold_years, gold_degree_level`.

- `gold_skills`: every skill the document mentions, written with the **canonical
  name** from `data/skills/skills_seed.csv` and separated by `;`. If a skill is not
  in the taxonomy, write it as `NEW:<name>` so that coverage gaps are measured
  separately from extraction errors.
- `gold_years` (resumes): total professional experience in years, counting
  internships and merging overlapping jobs; leave blank if it cannot be determined.
- `gold_degree_level`: 0 none stated, 1 diploma/associate, 2 bachelor, 3 master,
  4 doctorate. For JDs, the minimum level required.

## Procedure and quality targets

1. **Pilot:** both annotators label the same 20 pairs, then meet to discuss every
   disagreement and refine these guidelines. Pilot labels are not used in the
   analysis.
2. **Main round:** at least 25% of pairs are double-annotated (the sheets flag
   them automatically); the rest are split between annotators.
3. **Agreement:** report quadratic-weighted Cohen's κ with a bootstrap CI on the
   double-annotated pairs (`statistical_analysis.kappa_with_ci`). Target κ ≥ 0.6.
   If κ < 0.4 after the pilot, revise the guidelines before continuing; if it
   stays low, report it — it bounds what any system can achieve.
4. **Adjudication:** disagreements of two grades are discussed and resolved;
   one-grade disagreements take the lower grade (a conservative rule, fixed in
   advance). Record the adjudicated grade in `adjudicated_pairs.csv`.
5. **Time estimate:** about 2–3 minutes per pair and 1 minute per requirement
   line; 400 pairs plus 150 requirement sets takes roughly 25–30 hours per
   annotator.
