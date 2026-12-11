"""AppShell.  Run with:  streamlit run app/app.py

Owns the frame: tokens, skip link, left rail, top bar, URL-addressable sections
and the error boundary. It performs no analysis and writes no markup of its own.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import components as c  # noqa: E402
import tokens as t  # noqa: E402
import views  # noqa: E402
from src.pipeline import load_resources  # noqa: E402

st.set_page_config(page_title="CV ↔ job ad analysis", page_icon="◧", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(t.CSS, unsafe_allow_html=True)

WORKSPACE = {
    "setup": ("Setup", views.setup),
    "overview": ("Overview", views.overview),
    "requirements": ("Requirements", views.requirements),
    "skills": ("Skills", views.skills),
    "workbench": ("Workbench", views.bench),
    "compare": ("Compare ads", views.compare),
    "report": ("Report", views.report),
}
REFERENCE = {
    "method": ("Method & evidence", views.method),
    "settings": ("Settings", views.settings_page),
}
SECTIONS = {**WORKSPACE, **REFERENCE}


@st.cache_resource(show_spinner=False)
def resources():
    """Loaded once per process. The encoder is the expensive part, so Setup is
    usable before it finishes for anything that does not need matching."""
    return load_resources(try_sbert=True)


def _current_section() -> str:
    """Section comes from the URL so a view is linkable and survives a refresh."""
    ss = st.session_state
    ss.setdefault("section", "setup")
    url = st.query_params.get("section")
    # The address wins only when it has actually changed (someone opened a link);
    # otherwise app state wins and is written back, so in-app navigation is never
    # undone by a stale query parameter.
    if url in SECTIONS and url != ss.get("_url_section"):
        ss.section = url
        ss._sync_rail = True
    elif ss.section != url:
        st.query_params["section"] = ss.section
        ss._sync_rail = True
    ss._url_section = ss.section
    return ss.section


def _rail(res: dict) -> None:
    ss = st.session_state
    with st.sidebar:
        st.markdown('<div class="rail-title">CV ↔ job ad analysis</div>'
                    '<p class="meta">Every requirement, and the line of your CV that supports it.</p>',
                    unsafe_allow_html=True)
        cv, jd, done = views._ready()
        # Widget state and app state are synced only when the section changed
        # elsewhere (a view or the URL). Overwriting it on every run would discard
        # the click the user just made.
        if ss.pop("_sync_rail", False):
            st.session_state["rail_workspace"] = ss.section if ss.section in WORKSPACE else "setup"
            st.session_state["rail_reference"] = "—" if ss.section in WORKSPACE else ss.section
        st.radio("Sections", list(WORKSPACE), format_func=lambda k: WORKSPACE[k][0],
                 key="rail_workspace", label_visibility="collapsed", on_change=_pick_workspace)
        st.divider()
        st.radio("Reference", ["—"] + list(REFERENCE),
                 format_func=lambda k: "Reference" if k == "—" else REFERENCE[k][0],
                 key="rail_reference", label_visibility="collapsed", on_change=_pick_reference)
        st.divider()
        st.markdown("".join(
            f'<div class="meta"><span aria-hidden="true" style="color:'
            f'{t.STRONG if ok else t.INK_SUBTLE}">{"●" if ok else "○"}</span> {label}'
            f'{"" if ok else " — not yet"}</div>'
            for label, ok in [("CV read", cv), ("Job ad read", jd), ("Analysis ready", done)]),
            unsafe_allow_html=True)
        st.caption("Meaning-based matching active" if res["semantic_mode"] == "sbert"
                   else "Wording-only matching (see Settings)")


def _select(section: str) -> None:
    """Single place a section change is recorded, so the URL never drifts."""
    st.session_state.section = section
    st.query_params["section"] = section


def _pick_workspace() -> None:
    _select(st.session_state.rail_workspace)
    st.session_state.rail_reference = "—"


def _pick_reference() -> None:
    choice = st.session_state.rail_reference
    if choice != "—":
        _select(choice)


def _go(section: str) -> None:
    _select(section)
    st.session_state._sync_rail = True
    st.rerun()


def main() -> None:
    res = resources()
    section = _current_section()
    c.skip_link()
    _rail(res)

    ss = st.session_state
    context = None
    if ss.get("jd_profile"):
        context = ss.jd_profile.title or "Job ad"
    detail = None
    if ss.get("resume_profile"):
        detail = f"{len(ss.resume_profile.skills.skills)} skills read from your CV"
    c.top_bar(context, detail)

    try:
        SECTIONS[section][1](res)
    except Exception:                       # a user never sees a stack trace
        c.error_state("Something went wrong in this section.",
                      "Your documents are still loaded — try again, or clear the session in Settings.")
        logging.exception("section %s failed", section)


if __name__ == "__main__":
    main()
