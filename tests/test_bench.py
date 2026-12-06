"""Tests for the model benchmark: its tasks' checkers and the runner."""

from pathlib import Path
from typing import Any

import pytest

from hearth.bench.run import (
    TaskResult,
    format_failures,
    format_grid,
    format_table,
    load_results,
    pick_tasks,
    run_task,
    summarize,
)
from hearth.bench.tasks import TASKS, Task, numbers_in
from hearth.llm import Completion, LemonadeError, ToolCall

BY_NAME = {task.name: task for task in TASKS}


def prepared(task: Task, tmp_path: Path) -> Path:
    task.write(tmp_path)
    return tmp_path


# -- tasks ---------------------------------------------------------------------


def test_task_names_are_unique() -> None:
    assert len(BY_NAME) == len(TASKS) == 10


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.name)
def test_reference_solution_passes(task: Task, tmp_path: Path) -> None:
    root = prepared(task, tmp_path)
    reply = task.solve(root)
    assert task.check(reply, root) is None


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.name)
def test_doing_nothing_fails(task: Task, tmp_path: Path) -> None:
    root = prepared(task, tmp_path)
    assert task.check("I could not find out.", root) is not None


@pytest.mark.parametrize(
    ("name", "reply"),
    [
        ("count-tests", "There are 7 files in tests."),  # counted every file
        ("config-port", "It listens on port 8000."),  # the stale README value
        ("count-calls", "send_email appears 4 times."),  # counted the definition
        ("sum-orders", "The total is 559.84."),  # summed every order
        ("sum-orders", "The total is 526.74."),  # paid plus refunded
        ("find-definition", "It is defined in billing/reports.py."),  # a caller
        ("longest-function", "slugify"),
        ("explain-script", "It prints the logs."),
    ],
)
def test_likely_wrong_answers_fail(name: str, reply: str, tmp_path: Path) -> None:
    task = BY_NAME[name]
    assert task.check(reply, prepared(task, tmp_path)) is not None


def test_fix_bug_rejects_editing_the_tests(tmp_path: Path) -> None:
    task = BY_NAME["fix-bug"]
    root = prepared(task, tmp_path)
    test = root / "test_calc.py"
    test.write_text(test.read_text().replace("add(2, 3), 5", "add(2, 3), -1"))
    assert task.check("Fixed.", root) == "test_calc.py was changed"


def test_rename_rejects_a_half_done_rename(tmp_path: Path) -> None:
    task = BY_NAME["rename-function"]
    root = prepared(task, tmp_path)
    users = root / "users.py"
    users.write_text(users.read_text().replace("fetch_user", "get_user"))
    assert "still mentions fetch_user" in str(task.check("Done.", root))


def test_gitignore_accepts_common_spellings(tmp_path: Path) -> None:
    task = BY_NAME["create-gitignore"]
    root = prepared(task, tmp_path)
    (root / ".gitignore").write_text("# python\n**/__pycache__\n*.env\n/build\n")
    assert task.check("Done.", root) is None
    (root / ".gitignore").write_text("__pycache__/\n")
    assert task.check("Done.", root) == ".gitignore lacks .env, build/"


def test_numbers_in_reads_thousands_and_decimals() -> None:
    assert numbers_in("about 1,234.50 or -3 and v2") == [1234.5, -3.0, 2.0]


def test_numbers_in_reads_number_words() -> None:
    # gpt-oss answered "There are **four** test files", which is right.
    assert numbers_in("There are **Four** files, not twelve") == [4.0, 12.0]
    assert numbers_in("someone said fourteenth") == []
    assert (
        BY_NAME["count-tests"].check("There are **four** test files.", Path()) is None
    )


def test_pick_tasks() -> None:
    assert [t.name for t in pick_tasks("fix-bug, sum-orders")] == [
        "fix-bug",
        "sum-orders",
    ]
    assert len(pick_tasks(None)) == len(TASKS)
    with pytest.raises(SystemExit, match="nope"):
        pick_tasks("nope")


# -- runner --------------------------------------------------------------------


class ScriptedModel:
    def __init__(self, *replies: Completion | BaseException) -> None:
        self.replies = list(replies)

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> Completion:
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


def test_run_task_runs_tools_in_a_scratch_folder_and_checks(tmp_path: Path) -> None:
    model = ScriptedModel(
        Completion(
            "",
            tool_calls=[
                ToolCall(id="1", name="glob", arguments={"pattern": "tests/test_*.py"}),
                ToolCall(id="2", name="read_file", arguments={"path": "missing.txt"}),
            ],
            usage={"prompt_tokens": 100, "completion_tokens": 10},
        ),
        Completion("There are 4 test files.", usage={"completion_tokens": 5}),
    )

    result = run_task(model, "m", BY_NAME["count-tests"])

    assert result.passed and result.reason == ""
    assert (result.steps, result.tool_calls, result.tool_errors) == (2, 2, 1)
    assert result.tools_used == ["glob", "read_file"]
    assert (result.prompt_tokens, result.completion_tokens) == (100, 15)
    [failure] = result.failures
    assert failure["tool"] == "read_file" and failure["kind"] == "tool-error"
    assert failure["arguments"] == '{"path": "missing.txt"}'
    assert "hearth-bench" not in failure["error"]  # the scratch folder is dropped


class BesideTheFolder(ScriptedModel):
    """Reads a file one level above the working directory, as Qwen did."""

    def __init__(self, name: str) -> None:
        super().__init__(
            Completion(
                "", tool_calls=[ToolCall(id="1", name="read_file", arguments={})]
            ),
            Completion("Done."),
        )
        self.name = name

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> Completion:
        reply = super().chat(messages, **kwargs)
        prompt = messages[0]["content"]
        work = Path(prompt.split("Working directory: ")[1].splitlines()[0])
        for call in reply.tool_calls:
            call.arguments = {"path": str(work.parent / self.name)}
        return reply


def test_failures_hide_the_random_scratch_folder_name() -> None:
    result = run_task(BesideTheFolder("helpers.py"), "m", BY_NAME["fix-bug"])
    [failure] = result.failures
    assert failure["arguments"] == '{"path": "<scratch>/helpers.py"}'
    assert failure["error"].startswith("Error: no such file: <scratch>/helpers.py. ")
    assert "working directory is .;" in failure["error"]


def test_a_made_up_path_to_a_real_file_is_not_a_failure() -> None:
    # The task has a calc.py, so the assistant reads that one.
    result = run_task(BesideTheFolder("calc.py"), "m", BY_NAME["fix-bug"])
    assert result.failures == [] and result.tools_used == ["read_file"]


def test_failures_keep_the_raw_arguments_of_unparsable_calls() -> None:
    broken = ToolCall(id="1", name="edit_file", arguments={},
                      raw_arguments='{"path": "a.py", "old', parse_error="bad JSON")  # fmt: skip
    model = ScriptedModel(Completion("", tool_calls=[broken]), Completion("Done."))
    [failure] = run_task(model, "m", BY_NAME["fix-bug"]).failures
    assert failure["kind"] == "bad-json"
    assert failure["arguments"] == '{"path": "a.py", "old'


def test_run_task_records_request_errors_and_step_limits() -> None:
    failed = run_task(ScriptedModel(LemonadeError("down")), "m", BY_NAME["fix-bug"])
    assert not failed.passed and failed.reason == "request failed"
    assert failed.error == "down"

    looping = ScriptedModel(
        *[
            Completion("", tool_calls=[ToolCall(id=str(n), name="glob",
                                                arguments={"pattern": "*"})])
            for n in range(3)
        ]
    )  # fmt: skip
    limited = run_task(looping, "m", BY_NAME["count-tests"], max_steps=3)
    assert limited.hit_step_limit and not limited.passed


def result(model: str, task: str, passed: bool, seconds: float) -> TaskResult:
    return TaskResult(
        model=model, task=task, skill="s", run=1, passed=passed, seconds=seconds,
        completion_tokens=int(seconds * 10),
    )  # fmt: skip


def test_summary_ranks_by_passes_then_speed() -> None:
    results = [
        result("slow-NPU", "a", True, 30),
        result("slow-NPU", "b", True, 50),
        result("fast-NPU", "a", True, 5),
        result("fast-NPU", "b", False, 5),
    ]
    rows = summarize(results)
    assert [r["model"] for r in rows] == ["slow-NPU", "fast-NPU"]
    assert rows[0]["passed"] == 2 and rows[0]["median_seconds"] == 40.0
    assert rows[0]["tokens_per_second"] == 10.0

    table = format_table(rows)
    assert table.splitlines()[0].startswith("model")
    assert "2/2" in table and "1/2" in table
    grid = format_grid(results).splitlines()
    assert grid[0].split() == ["slow", "fast"]
    assert grid[2].split() == ["b", "✓", "✗"]


def test_report_merges_files_and_rechecks_reply_only_tasks(tmp_path: Path) -> None:
    import json
    from dataclasses import asdict

    old = TaskResult(
        model="m",
        task="count-tests",
        skill="s",
        run=1,
        passed=False,
        reason="reply does not give 4",
        reply="There are **four**.",
    )
    edit = TaskResult(model="m", task="fix-bug", skill="s", run=1, passed=True)
    later = TaskResult(model="m", task="fix-bug", skill="s", run=1, passed=False)
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    first.write_text(json.dumps({"results": [asdict(old), asdict(edit)]}))
    second.write_text(json.dumps({"results": [asdict(later)]}))  # fmt: skip

    results = {r.task: r for r in load_results([first, second])}

    assert results["count-tests"].passed  # re-checked with today's checker
    assert not results["fix-bug"].passed  # the later file wins; files not re-checked


def test_format_failures_groups_by_tool_kind_and_error() -> None:
    def failing(task: str, tool: str, kind: str, error: str) -> TaskResult:
        failure = {"tool": tool, "kind": kind, "arguments": "{}", "error": error}
        return TaskResult(model="m", task=task, skill="s", run=1, passed=False,
                          tool_errors=1, failures=[failure])  # fmt: skip

    report = format_failures(
        [
            failing("a", "edit_file", "tool-error", "Error: old_text not found\nmore"),
            failing("b", "edit_file", "tool-error", "Error: old_text not found"),
            failing("b", "bash", "denied", "Blocked: rm"),
            TaskResult(model="clean", task="a", skill="s", run=1, passed=True),
        ]
    ).splitlines()

    assert report[0] == "m: 3 failed tool calls"
    assert report[1] == "  edit_file tool-error ×2, bash denied ×1"
    assert report[2] == "    2× edit_file: Error: old_text not found  [a, b]"
    assert not any(line.startswith("clean") for line in report)


def test_old_results_without_failures_still_load(tmp_path: Path) -> None:
    import json

    old = {"model": "m", "task": "fix-bug", "skill": "s", "run": 1, "passed": True}
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"results": [old]}))
    assert load_results([path])[0].failures == []


def test_only_editing_tasks_check_files() -> None:
    assert {t.name for t in TASKS if t.checks_files} == {
        "fix-bug", "rename-function", "create-gitignore"}  # fmt: skip
