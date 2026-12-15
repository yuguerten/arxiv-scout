from rich.console import Console

from app.cli import Spy, View, _check_services, _short
from app.config import Settings
from app.graph.state import PaperGrade
from tests.fakes import make_paper


class NoTracing:
    enabled = False


def make_view() -> View:
    console = Console(record=True, width=160, color_system=None)
    return View(console, Settings(_env_file=None))


def test_view_shows_each_paper_grade_and_warning_once():
    view = make_view()
    papers = {"2401.00001": make_paper("2401.00001", title="Paper one")}
    grade = PaperGrade(arxiv_id="2401.00001", relevant=True, score=0.8, reason="fits")
    state = {"grades": {"2401.00001": grade}, "approved": [], "gaps": []}

    view.node_end("search", {"candidates": papers, "warnings": ["slow arXiv"]})
    view.node_end("grade", {**state, "warnings": ["slow arXiv"]})
    view.node_end("search", {"candidates": papers, "warnings": ["slow arXiv"]})
    view.node_end("grade", state)

    out = view.console.export_text()
    assert out.count("Paper one") == 2  # found once, graded once
    assert out.count("slow arXiv") == 1
    assert "0 new papers" in out


async def test_spy_reports_calls_and_passes_results_through():
    class Source:
        async def search(self, query, limit):
            return [query] * limit

        name = "kept"

    view = make_view()
    spy = Spy(Source(), view, "arXiv", {"search": lambda a, r: f"{a[0]} → {len(r)}"})

    assert await spy.search("rag", 3) == ["rag"] * 3
    assert spy.name == "kept"
    assert "arXiv" in view.console.export_text()
    assert view.totals.tool_calls == 1


def test_check_services_requires_weaviate_and_langfuse():
    settings = Settings(_env_file=None, library_backend="memory")
    problems = _check_services(settings, NoTracing())
    assert any("LIBRARY_BACKEND" in problem for problem in problems)
    assert any("Langfuse" in problem for problem in problems)


def test_short_cuts_long_text():
    assert _short("a  b", 10) == "a b"
    assert _short("x" * 20, 5) == "xxxx…"
