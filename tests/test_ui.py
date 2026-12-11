"""Interface acceptance tests (docs/DESIGN_DIRECTION.md §11).

These encode the design contract, not opinions: contrast ratios, the no-raw-HTML
rule for views, one status vocabulary, and a render smoke test per section so a
future refactor cannot silently orphan a feature (as one already did).
"""
import re
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import tokens as t  # noqa: E402

CV = (ROOT / "tests/fixtures/sample_resume.txt").read_text()
JD = (ROOT / "tests/fixtures/sample_jd.txt").read_text()
APP = str(ROOT / "app" / "app.py")


# ---------------------------------------------------------------- tokens

def _luminance(hex_colour: str) -> float:
    h = hex_colour.lstrip("#")
    ch = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    ch = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in ch]
    return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]


def contrast(a: str, b: str) -> float:
    la, lb = _luminance(a), _luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("name,colour", sorted(t.TEXT_TOKENS.items()))
@pytest.mark.parametrize("surface", sorted(t.SURFACES.items()))
def test_text_tokens_meet_wcag_aa(name, colour, surface):
    """WCAG 2.1 SC 1.4.3: 4.5:1 for normal text, on every surface it can sit on."""
    ratio = contrast(colour, surface[1])
    assert ratio >= 4.5, f"{name} on {surface[0]} is {ratio:.2f}:1"


def test_control_borders_meet_non_text_contrast():
    """SC 1.4.11: 3:1 for the boundary of a control. Hairlines are decorative only."""
    assert contrast(t.BORDER, t.SURFACE) >= 3.0
    assert contrast(t.ACCENT, t.SURFACE) >= 3.0


def test_status_colours_work_on_their_tints():
    for key, (colour, _glyph, _word, tint) in t.STATUS.items():
        assert contrast(colour, tint) >= 4.5, f"{key} on its tint"


def test_one_status_vocabulary():
    """Every analysis status maps into the single vocabulary — no third wording."""
    for status in ("Matched", "Partial", "Missing", "Not assessed", "Additional",
                   "covers it", "stronger", "no change", "addresses something else"):
        assert t.STATUS_OF[status] in t.STATUS


# ---------------------------------------------------------------- architecture

def test_views_never_write_raw_html():
    """The component rule from the design direction, enforced."""
    source = (ROOT / "app" / "views.py").read_text()
    offenders = [line.strip() for line in source.splitlines()
                 if re.search(r"<(div|span|table|svg|p|h[1-3])\b", line)]
    assert not offenders, f"views.py writes markup: {offenders[:3]}"


def test_no_monetisation_surface():
    for path in (ROOT / "app").glob("*.py"):
        text = path.read_text().lower()
        for word in ("pricing", "subscription", "billing", "checkout", "upgrade to",
                     "premium", "credits remaining"):
            assert word not in text, f"{path.name} mentions {word}"


# ---------------------------------------------------------------- rendering

def _analysed_app():
    """A fresh app carried through the whole flow, as a user would.

    Function-scoped on purpose: a shared instance makes tests order-dependent,
    and an order-dependent test hides real failures.
    """
    at = AppTest.from_file(APP, default_timeout=300).run()
    at.text_area(key="cv_text").input(CV)
    at.button(key="do_cv").click().run()
    at.text_area(key="jd_text").input(JD)
    at.button(key="do_jd").click().run()
    at.button(key="do_match").click().run()
    return at


@pytest.fixture
def analysed():
    return _analysed_app()


def test_setup_renders_before_anything_is_added():
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception
    assert any("No CV yet" in m.value for m in at.markdown)
    assert any("No job ad yet" in m.value for m in at.markdown)


def test_analysis_produces_a_verdict(analysed):
    assert not analysed.exception
    body = " ".join(m.value for m in analysed.markdown)
    assert "required points have weak" in body or "evidences everything" in body


@pytest.mark.parametrize("section", ["overview", "requirements", "skills", "workbench",
                                     "compare", "report", "method", "settings"])
def test_every_section_renders(analysed, section):
    """A section that loses its feature set fails here instead of failing silently."""
    at = analysed
    at.session_state.section = section
    at.run()
    assert not at.exception, f"{section}: {at.exception}"


def test_restored_features_are_reachable(analysed):
    """The two capabilities the audit found orphaned must stay wired in."""
    at = analysed
    at.session_state.section = "skills"
    at.run()
    body = " ".join(m.value for m in at.markdown)
    assert "Coverage by skill category" in body      # category_breakdown restored
    assert "Key terms from the ad" in body           # keyword_alignment restored


def test_job_ad_corrections_are_reachable():
    at = AppTest.from_file(APP, default_timeout=300).run()
    at.text_area(key="jd_text").input(JD)
    at.button(key="do_jd").click().run()
    assert "fix_imp" in at.session_state, "job-ad correction editor missing"
