"""Workspace sections.

    Setup ▸ Overview ▸ Requirements ▸ Skills ▸ Workbench ▸ Compare ▸ Report
    plus Method & evidence, Settings

Views compose components from `components.py` and read analysis from `src/`.
No view writes HTML, and no view performs analysis.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import components as c  # noqa: E402
import tokens as t  # noqa: E402
from src import config, insights, workbench  # noqa: E402
from src.info_extraction import DEGREE_LEVELS  # noqa: E402
from src.jd_parser import parse_jd  # noqa: E402
from src.parser import extract_text  # noqa: E402
from src.pipeline import analyze  # noqa: E402
from src.profiles import build_resume_profile  # noqa: E402
from src.recommendations import compare_versions  # noqa: E402
from src.report import build_report  # noqa: E402

COMPONENTS = {"skill": "Skill match", "semantic": "Requirement evidence",
              "experience": "Experience", "education": "Education", "keyword": "Key terms"}
COMPONENT_WHY = {
    "skill": "Share of the skills the ad names that appear in your CV.",
    "semantic": "Share of the ad's requirements with a closely matching line in your CV.",
    "experience": "Your years of experience against the minimum the ad states.",
    "education": "Whether you meet the degree level the ad states.",
    "keyword": "Share of the ad's most distinctive terms found in your CV.",
}
STAGES = ["Reading the document", "Extracting skills and history",
          "Reading the ad's requirements", "Matching requirements to your lines",
          "Preparing insights"]
FILE_HELP = "PDF or Word, up to 10 MB. Text-based files only — a scan cannot be read."
PARTIAL, MATCH = config.REQ_PARTIAL_THRESHOLD, config.REQ_MATCH_THRESHOLD


# ---------------------------------------------------------------- helpers

def _read(file, pasted: str, what: str) -> tuple[str, list[str]]:
    if file is not None:
        try:
            doc = extract_text(file.getvalue(), filename=file.name)
        except ValueError:
            raise ValueError(f"That file type is not supported for your {what}.|"
                             "Upload a PDF or Word file, or paste the text instead.")
        except Exception:
            raise ValueError(f"Your {what} file could not be opened.|"
                             "It may be password-protected or damaged. Save it again as a PDF, "
                             "or paste the text.")
        if not doc.text.strip():
            raise ValueError(f"No text could be read from that {what}.|"
                             "If it is a scan or a picture, paste the text instead.")
        return doc.text, doc.warnings
    if not pasted.strip():
        raise ValueError(f"Add your {what} first.|Upload a file or paste the text.")
    return pasted, []


def _fail(exc: ValueError) -> None:
    msg, _, action = str(exc).partition("|")
    c.error_state(msg, action)


def run_match(resources: dict) -> None:
    ss = st.session_state
    ss.result = analyze(ss.cv_raw, ss.jd_raw, resources, ss.get("overrides_resume"),
                        ss.get("overrides_jd"), resume_profile=ss.resume_profile,
                        jd_profile=ss.jd_profile)
    ss.setdefault("saved_ads", {})
    title = ss.jd_profile.title or f"Ad {len(ss.saved_ads) + 1}"
    ss.saved_ads[title] = {"overall": ss.result["overall"],
                           "counts": insights.match_counts(ss.result),
                           "required_weak": workbench.coverage_summary(ss.result)["required_weak"],
                           "jd_raw": ss.jd_raw}


def goto(section: str) -> None:
    """Move to a section from inside a view; keeps rail, URL and state in step."""
    st.session_state.section = section
    st.session_state._sync_rail = True
    st.query_params["section"] = section
    st.rerun()


def _ready() -> tuple[bool, bool, bool]:
    ss = st.session_state
    return bool(ss.get("resume_profile")), bool(ss.get("jd_profile")), bool(ss.get("result"))


def _needs(section: str) -> bool:
    """Guard a section that cannot run yet, and say what is missing."""
    cv, jd, res = _ready()
    if cv and jd and res:
        return True
    missing = "CV" if not cv else "job ad"
    c.empty_state(f"Add your {missing} to see this",
                  "This section compares the two documents, so it needs both.",
                  "Open Setup from the left.")
    return False


def verdict(result: dict) -> tuple[str, str]:
    counts = insights.match_counts(result)
    weak = workbench.coverage_summary(result)["required_weak"]
    if counts["missing"] == 0 and weak == 0:
        return "Your CV evidences everything this ad asks for.", "Tighten the wording and apply."
    if weak:
        return (f"{weak} of the ad's required points have weak or no evidence in your CV.",
                "Fix those first — they are what screening reads.")
    return (f"{counts['missing']} named skills are missing, but the required points are covered.",
            "Worth a short pass before you apply.")


# ---------------------------------------------------------------- setup

def setup(resources: dict) -> None:
    ss = st.session_state
    c.page_header("Setup", "Your CV and the job ad. Each panel shows what was read, and everything "
                           "it found can be corrected before the analysis runs.")
    left, right = st.columns(2, gap="large")
    with left:
        _cv_panel(resources)
    with right:
        _jd_panel(resources)

    cv, jd, _ = _ready()
    st.divider()
    if cv and jd:
        if st.button("Analyse both documents", type="primary", key="do_match"):
            slot = st.empty()
            slot.markdown(c.analysis_progress(STAGES, 3), unsafe_allow_html=True)
            run_match(resources)
            slot.empty()
            goto("overview")
    else:
        st.button("Analyse both documents", disabled=True, key="do_match_disabled")
        c.insight_card("Both documents are needed",
                       "Add whichever panel above is still empty, then run the analysis.")


def _cv_panel(resources: dict) -> None:
    ss = st.session_state
    c.section_header("Your CV", tight=True)
    file, pasted = c.upload_zone("Upload your CV", "cv_file", ["pdf", "docx"],
                                 "Or paste the text", "cv_text", FILE_HELP)
    if st.button("Read my CV", key="do_cv"):
        slot = st.empty()
        try:
            slot.markdown(c.analysis_progress(STAGES, 0), unsafe_allow_html=True)
            text, warnings = _read(file, pasted, "CV")
            slot.markdown(c.analysis_progress(STAGES, 1), unsafe_allow_html=True)
            ss.cv_raw, ss.resume_profile, ss.result = text, build_resume_profile(text), None
            slot.empty()
            for w in warnings + ss.resume_profile.warnings:
                c.insight_card("Check this", w, kind="warn")
            st.rerun()
        except ValueError as exc:
            slot.empty()
            _fail(exc)
        except Exception:
            slot.empty()
            c.error_state("That CV could not be processed.", "Try pasting the text instead.")

    if not ss.get("resume_profile"):
        c.empty_state("No CV yet", "Nothing is stored: your CV stays in this session, is never used "
                                   "for training, and never leaves this machine.",
                      "Upload or paste, then choose “Read my CV”.")
        return
    ov = insights.resume_overview(ss.resume_profile)
    c.metric_row([
        ("Experience", f"{ov['years_experience']:g} yrs" if ov["years_experience"] is not None else "—",
         "from your dates" if ov["years_experience"] is not None else "no dates found"),
        ("Skills", ov["n_skills"], f"{ov['n_evidenced']} shown in described work"),
    ])
    c.metric_row([
        ("Degree", DEGREE_LEVELS[ov["degree_level"]].title(), "highest found"),
        ("Sections", len(ov["sections_found"]), ", ".join(ov["sections_found"][:3])),
    ])
    if ov["missing_core_sections"]:
        c.insight_card("Some headings were not recognised",
                       "No heading found for: " + ", ".join(ov["missing_core_sections"]) +
                       ". Standard headings help both people and software.", kind="warn")
    with st.expander("Correct what was read"):
        skills = st.data_editor(pd.DataFrame({"skill": sorted(ss.resume_profile.skills.skills)}),
                                num_rows="dynamic", width="stretch", key="fix_skills")
        years = st.number_input("Years of experience", 0.0, 50.0,
                                float(ss.resume_profile.experience.years or 0.0), 0.5)
        degree = st.selectbox("Highest degree", list(DEGREE_LEVELS),
                              index=int(ss.resume_profile.degree_level),
                              format_func=lambda k: DEGREE_LEVELS[k])
        if st.button("Save CV corrections"):
            ss.overrides_resume = {"skills": [s for s in skills["skill"].dropna().tolist() if s],
                                   "cand_years": years, "degree_level": degree}
            ss.result = None
            st.success("Saved.")


def _jd_panel(resources: dict) -> None:
    ss = st.session_state
    c.section_header("The job ad", tight=True)
    file, pasted = c.upload_zone("Upload the ad", "jd_file", ["pdf", "docx", "txt"],
                                 "Or paste the ad", "jd_text", FILE_HELP)
    if st.button("Read the ad", key="do_jd"):
        slot = st.empty()
        try:
            slot.markdown(c.analysis_progress(STAGES, 2), unsafe_allow_html=True)
            text, _ = _read(file, pasted, "job ad")
            ss.jd_raw, ss.jd_profile, ss.result = text, parse_jd(text), None
            slot.empty()
            st.rerun()
        except ValueError as exc:
            slot.empty()
            _fail(exc)
        except Exception:
            slot.empty()
            c.error_state("That ad could not be processed.", "Try pasting the text instead.")

    if not ss.get("jd_profile"):
        c.empty_state("No job ad yet", "Paste the advert you are applying to. Keep its line breaks "
                                       "if you can — headings are how requirements are found.",
                      "Upload or paste, then choose “Read the ad”.")
        return
    jd = ss.jd_profile
    ov = insights.jd_overview(jd)
    quality = insights.jd_parse_quality(jd)          # restored: silent misparsing was invisible
    c.metric_row([
        ("Role", ov["title"] or "—", "as written in the ad"),
        ("Requirements", ov["n_requirements"], f"{ov['n_responsibilities']} responsibilities"),
    ])
    c.metric_row([
        ("Experience asked", f"{ov['min_years']:g}+ yrs" if ov["min_years"] is not None else "Not stated",
         "minimum stated"),
        ("Education asked", DEGREE_LEVELS[ov["degree_level"]].title(),
         "or equivalent" if ov["degree_flexible"] else "as stated"),
    ])
    if quality["level"] != "good":
        c.insight_card("This ad parsed poorly", quality["message"],
                       f"{quality['unclassified_share']:.0%} of lines could not be classified.",
                       kind="warn" if quality["level"] == "partial" else "bad")
    c.badge_row(ov["required_skills"], ov["preferred_skills"])
    with st.expander("Correct what was read"):          # restored: was unreachable
        imp = st.data_editor(pd.DataFrame({"skill": list(jd.skill_importance),
                                           "importance": list(jd.skill_importance.values())}),
                             num_rows="dynamic", width="stretch", key="fix_imp",
                             column_config={"importance": st.column_config.SelectboxColumn(
                                 options=["required", "preferred", "unspecified"], required=True)})
        stated = st.checkbox("The ad states a minimum experience", value=jd.min_years is not None)
        min_years = st.number_input("Minimum years", 0.0, 30.0, float(jd.min_years or 0.0), 0.5,
                                    disabled=not stated)
        jd_degree = st.selectbox("Minimum degree", list(DEGREE_LEVELS), index=int(jd.degree_level),
                                 format_func=lambda k: DEGREE_LEVELS[k], key="fix_jd_degree")
        if st.button("Save ad corrections"):
            ss.overrides_jd = {"skill_importance": {r.skill: r.importance
                                                    for r in imp.dropna().itertuples() if r.skill},
                               "min_years": min_years if stated else None,
                               "degree_level": jd_degree}
            ss.result = None
            st.success("Saved.")


# ---------------------------------------------------------------- overview

def overview(resources: dict) -> None:
    c.page_header("Overview", "The result, the strongest evidence, the biggest gaps.")
    if not _needs("overview"):
        return
    result = st.session_state.result
    head, advice = verdict(result)
    c.insight_card(head, advice)

    left, right = st.columns([1, 2.1], gap="large")
    with left:
        c.match_indicator(result["overall"],
                          "How much of this ad your CV evidences. Not a chance of being hired, "
                          "and not an applicant-tracking score.")
    with right:
        bars = "".join(c.hbar(COMPONENTS[k], v, 100,
                              unavailable="not stated in the ad" if k in ("experience", "education")
                              else "unavailable")
                       for k, v in result["components"].items())
        c.chart_container("Where the evidence is", bars, unit="score out of 100",
                          alt="; ".join(f"{COMPONENTS[k]} {v if v is not None else 'not stated'}"
                                        for k, v in result["components"].items()))
        with st.expander("What each number means"):
            for k, why in COMPONENT_WHY.items():
                st.markdown(f"**{COMPONENTS[k]}** — {why}")

    # mobile hierarchy: gaps come before strengths when stacked (see tokens.py)
    with st.container(key="pair_gaps_strengths"):
        col_s, col_g = st.columns(2, gap="large")
        matches = sorted(result["requirement_matches"], key=lambda m: -m["similarity"])
        with col_s:
            c.section_header("Strongest evidence", tight=True)
            c.ledger([c.ledger_row(m["requirement"], m["best_sentence"], m["status"],
                                   m["importance"], m["similarity"]) for m in matches[:3]])
        with col_g:
            c.section_header("Biggest gaps", tight=True)
            gaps = [g for g in result["skill_gaps"] if g["status"] != "Matched"][:3]
            if gaps:
                c.ledger([c.ledger_row(g["skill"], g["resume_evidence"], g["status"],
                                       g["importance"], missing_text=g["reason"]) for g in gaps])
            else:
                c.empty_state("No gaps", "Every skill this ad names is evidenced in your CV.")

    weak = workbench.coverage_summary(result)["required_weak"]
    c.section_header("What to do next")
    if weak:
        c.insight_card(f"{weak} required points need evidence",
                       "Open Requirements to see each one beside the closest line in your CV.",
                       "Then use the Workbench to draft a line and measure what it covers.")
    else:
        c.insight_card("Required points are covered",
                       "Open Skills to see the preferred items, or export the report.")


# ---------------------------------------------------------------- requirements

def requirements(resources: dict) -> None:
    c.page_header("Requirements", "Every requirement in the ad beside the line of your CV that best supports it.")
    if not _needs("requirements"):
        return
    result = st.session_state.result
    rows = result["requirement_matches"]
    if not rows:
        c.empty_state("No requirements were found in this ad",
                      "Ads pasted as one paragraph cannot be split into requirements.",
                      "Re-paste the ad with its line breaks, in Setup.")
        return
    if result["semantic_mode"] != "sbert":
        c.insight_card("Meaning-based matching is off",
                       "These are the closest lines by wording only.", "See Settings.", kind="warn")

    scores = [m["similarity"] for m in rows]
    c.chart_container("Spread of requirement strengths",
                      c.distribution_strip(scores, PARTIAL, MATCH),
                      unit=f"one dot per requirement · ticks at {PARTIAL} and {MATCH}",
                      alt=f"{sum(s >= MATCH for s in scores)} strong, "
                          f"{sum(PARTIAL <= s < MATCH for s in scores)} partial, "
                          f"{sum(s < PARTIAL for s in scores)} weak of {len(scores)}")
    bars = "".join(c.strength_bar(m["requirement"][:46], m["similarity"], PARTIAL, MATCH,
                                  m["status"], m["importance"]) for m in
                   sorted(rows, key=lambda m: m["similarity"]))
    c.chart_container("Strength per requirement", bars, unit="cosine similarity, 0–1")

    f = c.filter_panel([{"key": "imp", "label": "Requirement level",
                         "options": ["All", "Required", "Preferred", "Unspecified"]},
                        {"key": "st", "label": "Strength",
                         "options": ["All", "Needs work", "Strong only"]},
                        {"key": "q", "label": "Search", "placeholder": "Filter by wording…"}],
                       "req")
    view = [m for m in rows if f["imp"] == "All" or m["importance"] == f["imp"].lower()]
    if f["st"] == "Needs work":
        view = [m for m in view if m["status"] != "Matched"]
    elif f["st"] == "Strong only":
        view = [m for m in view if m["status"] == "Matched"]
    if f["q"].strip():
        view = [m for m in view if f["q"].strip().lower() in m["requirement"].lower()]
    order = {"required": 0, "preferred": 1, "unspecified": 2}
    view.sort(key=lambda m: (order.get(m["importance"], 3), m["similarity"]))
    c.section_header(f"{len(view)} of {len(rows)} requirements", tight=True)
    if not view:
        c.empty_state("Nothing matches those filters", "No requirement fits that combination.",
                      "Set a filter back to “All”.")
    else:
        c.ledger([c.ledger_row(m["requirement"], m["best_sentence"], m["status"],
                               m["importance"], m["similarity"]) for m in view])

    with st.expander("Inspect one requirement in detail"):
        pick = st.selectbox("Requirement", view or rows,
                            format_func=lambda m: m["requirement"][:90], key="req_detail")
        if pick:
            c.detail_panel(pick["requirement"],
                           [("Level", pick["importance"]), ("Strength", f"{pick['similarity']:.2f}"),
                            ("Status", t.STATUS[t.STATUS_OF.get(pick["status"], "neutral")][2]),
                            ("Type", pick["kind"])],
                           quote=pick["best_sentence"])


# ---------------------------------------------------------------- skills

def skills(resources: dict) -> None:
    if not _needs("skills"):
        return
    result = st.session_state.result
    counts = insights.match_counts(result)
    c.metric_row([
        ("Matched", counts["matched"], "named and evidenced", "strong"),
        ("Partial", counts["partial"], "listed only, or related", "partial"),
        ("Missing", counts["missing"], "no mention or evidence", "weak" if counts["missing"] else ""),
        ("Beyond the ad", counts["additional"], "in your CV, not named here"),
    ])

    cat = insights.category_breakdown(result)          # restored from orphaned code
    if not cat.empty:
        bars = "".join(c.hbar(r["Category"], r["Matched"], max(int(r["Required by posting"]), 1),
                              suffix=f" / {int(r['Required by posting'])}")
                       for _, r in cat.iterrows())
        c.chart_container("Coverage by skill category", bars, unit="matched of named")

    table = insights.match_table(result).rename(columns={"In job description": "In job ad"})
    f = c.filter_panel([{"key": "st", "label": "Status",
                         "options": ["All", "Missing", "Partial", "Matched", "Additional"]},
                        {"key": "q", "label": "Search skills", "placeholder": "Type to filter…"}],
                       "skills")
    view = table if f["st"] == "All" else table[table.Status == f["st"]]
    if f["q"].strip():
        view = view[view.Skill.str.contains(f["q"].strip(), case=False, na=False)]
    c.skill_matrix(view[["Skill", "In resume", "In job ad", "Importance", "Status"]],
                   f"{len(view)} of {len(table)} skills · gaps are shaded")
    with st.expander("Why each skill was classified that way"):
        c.data_table(view[["Skill", "Status", "Note"]], emphasis="Note")

    c.section_header("Experience and education")
    exp, edu = insights.experience_alignment(result), insights.education_alignment(result)
    c.metric_row([
        ("Your experience", f"{exp['candidate']:g} yrs" if exp["candidate"] is not None else "—",
         exp["verdict"], "strong" if exp["ratio"] == 1 else "partial"),
        ("Your education", DEGREE_LEVELS[edu["candidate"]].title(), edu["verdict"],
         "strong" if edu["required"] and edu["candidate"] >= edu["required"] else ""),
    ])

    c.section_header("Key terms from the ad")            # restored from orphaned code
    kw = insights.keyword_alignment(result, st.session_state.jd_raw, resources.get("tfidf"))
    present = int((kw["In resume"] == "Yes").sum())
    c.chart_container("Terms present in your CV",
                      c.hbar("Key terms", present, max(len(kw), 1), suffix=f" / {len(kw)}"),
                      unit="distinctive terms from the ad")
    c.data_table(kw, caption="Use the ad's wording only where it describes work you have done.")


# ---------------------------------------------------------------- workbench

def bench(resources: dict) -> None:
    c.page_header("Workbench", "Draft a line and measure which requirements it would cover.")
    if not _needs("workbench"):
        return
    ss = st.session_state
    result, encoder = ss.result, resources["encoder"]
    c.insight_card("You write, this measures",
                   "Other tools rewrite your CV for you. This one shows which requirements your own "
                   "draft would cover, before you use it.")
    summary = workbench.coverage_summary(result)
    leverage = workbench.line_leverage(result, encoder)
    dead = workbench.dead_weight(leverage)
    c.metric_row([
        ("Requirements covered", f"{summary['strong']}/{summary['total']}", "strongly matched",
         "strong" if summary["strong"] else ""),
        ("Required still weak", summary["required_weak"], "the ad calls these required",
         "weak" if summary["required_weak"] else "strong"),
        ("Lines doing nothing", len(dead), "support no requirement here"),
    ])

    weak = workbench.uncovered_requirements(result) or result["requirement_matches"]
    target = st.selectbox("Requirement to work on", weak,
                          format_func=lambda m: f"[{m['importance']}] {m['requirement'][:70]}",
                          key="wb_target")
    if target:
        c.ledger([c.ledger_row(target["requirement"], target["best_sentence"], target["status"],
                               target["importance"], target["similarity"])])
    draft = st.text_area("Your draft line", height=90, key="wb_draft",
                         placeholder="e.g. Built a weekly sales dashboard in Power BI used by 12 "
                                     "store managers, cutting manual reporting by four hours a week")
    if st.button("Check this line", type="primary", key="do_draft"):
        if not draft.strip():
            c.error_state("Write a line first.", "Describe one piece of work, in your own words.")
        else:
            out = workbench.score_draft(draft, result, encoder,
                                        target_req_id=target["req_id"] if target else None)
            ss.setdefault("wb_history", [])
            ss.wb_history.insert(0, {"draft": draft.strip(), "result": out,
                                     "covered": len(out["covered"])})
            ss.wb_history = ss.wb_history[:5]

    for i, entry in enumerate(ss.get("wb_history", [])):
        out = entry["result"]
        with st.container():
            if i == 0:
                if out["covered"]:
                    c.insight_card("This line would newly cover",
                                   "; ".join(out["covered"][:3]), kind="")
                else:
                    c.insight_card("Not yet a strong match",
                                   "Name the tool, the task and the result in one line — if that is "
                                   "what you really did.", kind="warn")
                if out["unsupported_skills"]:
                    c.insight_card("Check this is true",
                                   "This line mentions " + ", ".join(out["unsupported_skills"]) +
                                   ", which appears nowhere else in your CV.",
                                   "An interviewer will ask about it.", kind="warn")
                c.data_table(out["table"],
                             caption="The requirement you picked is first. “Best line today” is the "
                                     "strongest evidence already in your CV.")
            else:
                with st.expander(f"Earlier draft {i}: covered {entry['covered']} · "
                                 f"{entry['draft'][:60]}…"):
                    c.data_table(out["table"])

    if not dead.empty:
        c.section_header("Lines that support nothing in this ad")
        c.data_table(dead[["Line", "Strength"]],
                     caption="Not bad lines — for this ad they are where space can be found.")
    if not leverage.empty:
        with st.expander("Which of your lines are doing the most work"):
            c.data_table(leverage.head(10), emphasis="Best requirement")


# ---------------------------------------------------------------- compare

def compare(resources: dict) -> None:
    ss = st.session_state
    c.page_header("Compare ads", "One CV against several ads. Add an ad in Setup, analyse it, and "
                                 "it is kept here for comparison.")
    saved = ss.get("saved_ads", {})
    if len(saved) < 2:
        c.empty_state("Analyse a second ad to compare",
                      f"{len(saved)} ad analysed so far. Each ad you analyse is added here, so you "
                      "can see which role your CV evidences best.",
                      "Open Setup, replace the ad, and analyse again.")
        if saved:
            c.data_table(pd.DataFrame([{"Job ad": k, "Indicator": v["overall"],
                                        "Required still weak": v["required_weak"]}
                                       for k, v in saved.items()]))
        return
    rows = [{"Job ad": k, "Indicator": v["overall"],
             "Required still weak": v["required_weak"],
             "Skills matched": v["counts"]["matched"], "Skills missing": v["counts"]["missing"]}
            for k, v in saved.items()]
    df = pd.DataFrame(rows).sort_values(["Required still weak", "Indicator"],
                                        ascending=[True, False]).reset_index(drop=True)
    bars = "".join(c.hbar(r["Job ad"][:28], r["Indicator"], 100) for _, r in df.iterrows())
    c.chart_container("Evidence indicator per ad", bars, unit="score out of 100",
                      alt="; ".join(f"{r['Job ad']} {r['Indicator']}" for _, r in df.iterrows()))
    c.data_table(df, caption="Ranked by required points still weak, then by indicator.")
    c.insight_card("How to read this",
                   "The ad with the fewest weak required points is the one your CV already "
                   "evidences best — not necessarily the one you most want.")


# ---------------------------------------------------------------- report

def report(resources: dict) -> None:
    if not _needs("report"):
        return
    ss = st.session_state
    result = ss.result
    head, advice = verdict(result)
    c.insight_card(head, advice)

    c.section_header("Check an edited CV")
    file, pasted = c.upload_zone("Upload the edited CV", "rev_file", ["pdf", "docx"],
                                 "Or paste the edited text", "rev_text", FILE_HELP, height=130)
    if st.button("Compare with the current version"):
        try:
            text, _ = _read(file, pasted, "edited CV")
            ss.revised = analyze(text, ss.jd_raw, resources, jd_profile=ss.jd_profile)
        except ValueError as exc:
            _fail(exc)
    if ss.get("revised"):
        before = {m["req_id"]: m for m in result["requirement_matches"]}
        rows = [(m["requirement"][:24], before[m["req_id"]]["similarity"], m["similarity"])
                for m in ss.revised["requirement_matches"] if m["req_id"] in before]
        moved = [r for r in rows if abs(r[2] - r[1]) > 0.02]
        c.chart_container("What moved", c.slope_chart(moved or rows), unit="requirement strength, 0–1",
                          alt=f"{sum(1 for r in rows if r[2] > r[1])} requirements stronger, "
                              f"{sum(1 for r in rows if r[2] < r[1])} weaker")
        cmp = compare_versions(result, ss.revised)
        c.data_table(pd.DataFrame(
            [{"Part": COMPONENTS[k], "Before": result["components"][k],
              "After": ss.revised["components"][k], "Change": v}
             for k, v in cmp["component_delta"].items()]))
        for w in cmp["warnings"]:
            c.insight_card("Check this is true", w, kind="warn")

    c.section_header("Export")
    a, b = st.columns(2)
    try:
        pdf = build_report(result, job_title=result["jd_profile"].title)
        title = (result["jd_profile"].title or "role").lower().replace(" ", "-")
        a.download_button("Download the PDF report", pdf, file_name=f"cv-report-{title}.pdf",
                          mime="application/pdf")
    except Exception:
        a.button("PDF unavailable", disabled=True)
        c.error_state("The PDF could not be built.", "Everything on screen still works.")
    b.download_button("Save this analysis (.json)", session_blob(),
                      file_name=f"analysis-{date.today():%Y%m%d}.json", mime="application/json",
                      help="Reload it later from Settings to restore this session.")


def session_blob() -> str:
    """Everything needed to restore a session: the two documents and corrections."""
    ss = st.session_state
    return json.dumps({"version": 1, "saved": date.today().isoformat(),
                       "cv_raw": ss.get("cv_raw", ""), "jd_raw": ss.get("jd_raw", ""),
                       "overrides_resume": ss.get("overrides_resume"),
                       "overrides_jd": ss.get("overrides_jd")}, indent=1)


# ---------------------------------------------------------------- reference

def method(resources: dict) -> None:
    c.page_header("Method and evidence",
                  "What the numbers mean, how the matching was tested, and what it was found not to do.")
    c.section_header("How your report is built")
    st.markdown(
        "1. Your CV is cleaned, contact details are masked, and it is split into sections and lines.\n"
        "2. The ad is split line by line into requirements, responsibilities and company text, with "
        "required and preferred marked separately.\n"
        "3. Every requirement is compared with every line of your CV by meaning; the closest line "
        "becomes the evidence you see quoted.\n"
        "4. Five components are scored, and the ones that apply are averaged into the indicator.")
    for k, why in COMPONENT_WHY.items():
        st.markdown(f"- **{COMPONENTS[k]}** — {why}")

    c.section_header("What testing showed")
    st.markdown("Measured on published human-ranked data: 30 CVs ranked against 5 vacancies by two "
                "annotators. Full write-up in `paper/paper_draft.md`.")
    c.data_table(pd.DataFrame([
        {"Method": "Baseline that ignores the CV entirely", "Agreement (ρ)": 0.55,
         "Consequence": "We never claim to rank candidates like a recruiter"},
        {"Method": "Word overlap (TF-IDF)", "Agreement (ρ)": 0.33,
         "Consequence": "Kept as one component of five"},
        {"Method": "Meaning-based, whole CV chunked", "Agreement (ρ)": 0.21,
         "Consequence": "Used as a secondary signal"},
        {"Method": "Meaning-based, whole CV truncated", "Agreement (ρ)": -0.44,
         "Consequence": "Never used — truncation reverses the result"},
    ]), emphasis="Consequence")
    st.markdown(
        "- A trained model looked accurate under ordinary validation and **failed on an unseen "
        "vacancy** (AUC 0.41), so the tool refuses to load any model that has not passed held-out "
        "validation.\n"
        "- The two annotators agreed only weakly with each other (ρ = 0.18).\n"
        "- Strength bands are **not calibrated** yet; the interface shows strength and quotes the "
        "line rather than declaring a requirement unmet.")
    c.section_header("What this tool will not do")
    st.markdown("- Write skills into your CV that you do not have.\n"
                "- Claim to beat applicant tracking systems.\n"
                "- Predict whether you will be shortlisted or hired.")


def settings_page(resources: dict) -> None:
    ss = st.session_state
    c.page_header("Settings", "Engine, data handling, and restoring a saved analysis.")
    ok = resources["semantic_mode"] == "sbert"
    c.section_header("Matching engine")
    c.metric_row([("Meaning-based matching", "Active" if ok else "Not loaded",
                   "all-MiniLM-L6-v2, on this machine" if ok else "wording-only fallback",
                   "strong" if ok else "partial")])
    if not ok:
        c.insight_card("Install the model to enable meaning-based matching",
                       "Run scripts/fetch_minilm.py once. It is hash-checked, then runs offline.",
                       kind="warn")
    for n in resources.get("notes", []):
        c.meta(n)

    c.section_header("Your data")
    st.markdown("- Contact details are masked before anything is analysed.\n"
                "- Documents stay in this session and are never written to disk.\n"
                "- Nothing you paste trains anything.\n"
                "- Matching runs here; your text is not sent to another service.")

    c.section_header("Restore a saved analysis")
    blob = st.file_uploader("Saved analysis (.json)", type=["json"], key="restore_file")
    if blob is not None and st.button("Restore"):
        try:
            data = json.loads(blob.getvalue().decode("utf-8"))
            ss.cv_raw, ss.jd_raw = data.get("cv_raw", ""), data.get("jd_raw", "")
            ss.overrides_resume, ss.overrides_jd = data.get("overrides_resume"), data.get("overrides_jd")
            ss.resume_profile = build_resume_profile(ss.cv_raw) if ss.cv_raw else None
            ss.jd_profile = parse_jd(ss.jd_raw) if ss.jd_raw else None
            ss.result = None
            if ss.resume_profile and ss.jd_profile:
                run_match(resources)
            st.success("Restored.")
        except Exception:
            c.error_state("That file could not be read.",
                          "Use a file saved from the Report section of this application.")
    if st.button("Clear everything"):
        for k in ("cv_raw", "jd_raw", "resume_profile", "jd_profile", "result", "revised",
                  "overrides_resume", "overrides_jd", "wb_history", "saved_ads"):
            ss.pop(k, None)
        st.success("Cleared.")
