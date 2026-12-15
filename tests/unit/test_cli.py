import time

from app.cli import Printer, _check_services, _short
from app.config import Settings
from app.graph.state import PaperGrade
from tests.fakes import make_paper


class NoTracing:
    enabled = False


def test_printer_shows_each_paper_grade_and_warning_once(capsys):
    printer = Printer(time.monotonic())
    papers = {"2401.00001": make_paper("2401.00001", title="Paper one")}
    printer.show("search", {"candidates": papers, "warnings": ["slow arXiv"]})
    grade = PaperGrade(arxiv_id="2401.00001", relevant=True, score=0.8, reason="fits")
    state = {"grades": {"2401.00001": grade}, "approved": [], "gaps": []}
    printer.show("grade", {**state, "warnings": ["slow arXiv"]})
    printer.show("search", {"candidates": papers, "warnings": ["slow arXiv"]})
    printer.show("grade", state)

    out = capsys.readouterr().out
    assert out.count("Paper one") == 2  # found once, graded once
    assert out.count("slow arXiv") == 1
    assert "0 new papers" in out


def test_check_services_requires_weaviate_and_langfuse():
    settings = Settings(_env_file=None, library_backend="memory")
    problems = _check_services(settings, NoTracing())
    assert any("LIBRARY_BACKEND" in problem for problem in problems)
    assert any("Langfuse" in problem for problem in problems)


def test_short_cuts_long_text():
    assert _short("a  b", 10) == "a b"
    assert _short("x" * 20, 5) == "xxxx…"
