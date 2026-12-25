"""A file of the user's, from the button on the page to the answers of the operation."""

import asyncio
import inspect
import json
from pathlib import Path

import pytest
from perd_worker import WorkflowData
from perdlit._context import RunTable, Session, UploadedFile
from perdlit._script import ScriptRunner

import workflow
from user_files import records_of

FIELDS = ["hole_depth_m", "rop_m_per_hr", "wob_n", "hookload_n", "surface_rpm", "flow_m3_per_min"]
EXAMPLE = Path(workflow.__file__).parent / "data" / "example_telemetry_78b.csv"


def files():
    return {"telemetry": records_of(EXAMPLE.read_text())}


def arguments():
    return {"rows": files()["telemetry"]}


async def items(rows):
    for row in rows:
        yield row


def answers(call, count=6):
    """The first answers of an operation."""

    async def collect():
        found = call()
        if inspect.isawaitable(found):
            found = await found
        if hasattr(found, "__aiter__"):
            out = []
            async for item in found:
                out.append(item)
                if len(out) == count:
                    await found.aclose()
                    break
            return out
        return found

    return asyncio.run(collect())


def render(files, clicked=None):
    """The page with these files chosen, and its operations started by a click."""
    session = Session(id="s", values={})
    session.uploads = {f"k_{key}": UploadedFile(f"{key}.json", "application/json", json.dumps(content).encode()) for key, content in files.items()}
    page = ScriptRunner("page").run(session, RunTable(), clicked=clicked)
    text = json.dumps(page.tree(), default=str)
    assert '"error"' not in text, text[text.index('"error"') - 200 :][:1500]
    return page, text


@pytest.mark.parametrize("button", ['compare'])
def test_the_page_hands_the_chosen_file_to_the_operation(button):
    page, _ = render(files(), clicked=f"k_{button}")
    ((_, _, operation, args, kwargs, _),) = page.dispatches
    chosen = [v for v in [*args, *kwargs.values()] if isinstance(v, WorkflowData)]
    assert len(chosen) == 1 and operation.__name__ in workflow.workflow.ops


def test_a_file_gives_the_answers_of_the_same_table():
    given = {name: WorkflowData.from_bytes(json.dumps(content).encode(), name="mine.json", fields=FIELDS) for name, content in arguments().items()}
    assert repr(answers(lambda: workflow.compare_telemetry(items(given["rows"].items_for([float] * 6))))) == repr(answers(lambda: workflow.compare_telemetry(items([tuple(float(v) for v in r.values()) for r in files()["telemetry"]]))))


def test_the_page_names_a_missing_field():
    _, text = render({"telemetry": [{"hole_depth_m": 1.0}]})
    assert "has no field rop_m_per_hr" in text
