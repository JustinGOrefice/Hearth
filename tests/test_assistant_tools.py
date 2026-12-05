"""Tests for the assistant's tools and permission policy."""

from pathlib import Path

import httpx
import pytest

from greenfield.permissions import PermissionPolicy
from greenfield.tools import (
    BashTool,
    EditFileTool,
    GlobTool,
    GrepTool,
    ReadFileTool,
    RememberTool,
    TodoTool,
    ToolContext,
    ToolError,
    WebFetchTool,
    WriteFileTool,
    default_tools,
    html_to_text,
    is_read_only_command,
    truncate,
)


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    work = tmp_path / "work"
    work.mkdir()
    return ToolContext(cwd=work, memory_path=tmp_path / "home" / "memory.md")


# -- bash ----------------------------------------------------------------------


def test_bash_runs_and_reports_stderr_and_exit_code(ctx: ToolContext) -> None:
    out = BashTool().run({"command": "echo hi; echo oops >&2; exit 3"}, ctx)
    assert out.splitlines()[0] == "hi"
    assert "[stderr]\noops" in out
    assert "[exit code 3]" in out


def test_bash_keeps_working_directory_between_calls(ctx: ToolContext) -> None:
    start = ctx.cwd
    (start / "sub").mkdir()
    bash = BashTool()
    bash.run({"command": "cd sub"}, ctx)
    assert ctx.cwd == start / "sub"
    assert bash.run({"command": "pwd"}, ctx).strip().endswith("/work/sub")


def test_bash_no_output_and_timeout(ctx: ToolContext) -> None:
    assert BashTool().run({"command": "true"}, ctx) == "(no output)"
    with pytest.raises(ToolError, match="timed out"):
        BashTool().run({"command": "sleep 5", "timeout": 1}, ctx)


@pytest.mark.parametrize(
    "command",
    ["rm -rf /", "rm -rf ~", "sudo rm -fr / --no-preserve-root", "mkfs.ext4 /dev/sda1",
     "dd if=/dev/zero of=/dev/sda", ":(){ :|:& };:"],
)  # fmt: skip
def test_bash_blocks_catastrophic_commands(command: str) -> None:
    assert BashTool().blocked_reason({"command": command})


def test_bash_allows_ordinary_rm() -> None:
    assert BashTool().blocked_reason({"command": "rm -rf build/"}) is None


@pytest.mark.parametrize(
    ("command", "read_only"),
    [
        ("ls -la", True),
        ("git status && git diff HEAD", True),
        ("cat a.txt | grep foo | wc -l", True),
        ("find . -name '*.py'", True),
        ("find . -delete", False),
        ("echo hi > file", False),
        ("git commit -m x", False),
        ("git", False),
        ("ls $(rm x)", False),
        ("cat x | tee y", False),
        ("python script.py", False),
        ("echo 'unterminated", False),
        ("", False),
    ],
)
def test_read_only_command_detection(command: str, read_only: bool) -> None:
    assert is_read_only_command(command) is read_only
    assert (BashTool().kind({"command": command}) == "read") is read_only


# -- files ---------------------------------------------------------------------


def test_read_file_numbers_lines_and_pages(ctx: ToolContext) -> None:
    (ctx.cwd / "f.txt").write_text("\n".join(f"line {i}" for i in range(1, 11)))
    out = ReadFileTool().run({"path": "f.txt", "offset": 3, "limit": 2}, ctx)
    assert out.splitlines()[:2] == ["3  line 3", "4  line 4"]
    assert "6 more lines" in out
    assert "nothing at line 50" in ReadFileTool().run(
        {"path": "f.txt", "offset": 50}, ctx
    )


def test_read_file_errors(ctx: ToolContext) -> None:
    with pytest.raises(ToolError, match="no such file"):
        ReadFileTool().run({"path": "missing"}, ctx)
    (ctx.cwd / "bin").write_bytes(b"\x00\x01")
    with pytest.raises(ToolError, match="binary"):
        ReadFileTool().run({"path": "bin"}, ctx)


def test_write_then_edit(ctx: ToolContext) -> None:
    assert "Created" in WriteFileTool().run(
        {"path": "d/a.py", "content": "x = 1\ny = 1\n"}, ctx
    )
    edit = EditFileTool()
    assert "1 replacement" in edit.run(
        {"path": "d/a.py", "old_text": "x = 1", "new_text": "x = 2"}, ctx
    )
    with pytest.raises(ToolError, match="appears 2 times"):
        edit.run({"path": "d/a.py", "old_text": " = ", "new_text": "="}, ctx)
    assert "2 replacements" in edit.run(
        {"path": "d/a.py", "old_text": " = ", "new_text": "=", "replace_all": True},
        ctx,
    )
    assert (ctx.cwd / "d/a.py").read_text() == "x=2\ny=1\n"
    assert "Replaced" in WriteFileTool().run({"path": "d/a.py", "content": ""}, ctx)


def test_edit_errors(ctx: ToolContext) -> None:
    edit = EditFileTool()
    with pytest.raises(ToolError, match="no such file"):
        edit.run({"path": "nope", "old_text": "a", "new_text": "b"}, ctx)
    (ctx.cwd / "a").write_text("abc")
    with pytest.raises(ToolError, match="not found"):
        edit.run({"path": "a", "old_text": "zzz", "new_text": "b"}, ctx)
    with pytest.raises(ToolError, match="empty"):
        edit.run({"path": "a", "old_text": "", "new_text": "b"}, ctx)


def test_glob_finds_files_and_skips_ignored_dirs(ctx: ToolContext) -> None:
    for name in ["a.py", "pkg/b.py", "pkg/c.txt", ".venv/d.py", "node_modules/e.py"]:
        (ctx.cwd / name).parent.mkdir(parents=True, exist_ok=True)
        (ctx.cwd / name).write_text("")
    glob = GlobTool()
    assert sorted(glob.run({"pattern": "**/*.py"}, ctx).splitlines()) == [
        "a.py",
        "pkg/b.py",
    ]
    assert glob.run({"pattern": "pkg/*.txt"}, ctx) == "pkg/c.txt"
    assert sorted(glob.run({"pattern": "*.py"}, ctx).splitlines()) == [
        "a.py",
        "pkg/b.py",
    ]
    assert glob.run({"pattern": "*.rs"}, ctx) == "No files matched."
    with pytest.raises(ToolError):
        glob.run({"pattern": "*", "path": "missing"}, ctx)


def test_grep(ctx: ToolContext) -> None:
    (ctx.cwd / "a.py").write_text("def foo():\n    return 1\n")
    (ctx.cwd / "b.txt").write_text("FOO here\n")
    (ctx.cwd / "c.bin").write_bytes(b"foo\x00")
    grep = GrepTool()
    assert grep.run({"pattern": "foo"}, ctx) == "a.py:1: def foo():"
    out = grep.run({"pattern": "foo", "ignore_case": True}, ctx)
    assert sorted(out.splitlines()) == ["a.py:1: def foo():", "b.txt:1: FOO here"]
    assert grep.run({"pattern": "foo", "include": "*.txt"}, ctx) == "No matches."
    assert grep.run({"pattern": "return", "path": "a.py"}, ctx) == ("a.py:2: return 1")
    with pytest.raises(ToolError, match="invalid regular expression"):
        grep.run({"pattern": "("}, ctx)
    with pytest.raises(ToolError, match="no such"):
        grep.run({"pattern": "x", "path": "missing"}, ctx)


def test_grep_stops_at_limit(ctx: ToolContext) -> None:
    (ctx.cwd / "many.txt").write_text("hit\n" * 150)
    lines = GrepTool().run({"pattern": "hit"}, ctx).splitlines()
    assert len(lines) == 101
    assert "more matches" in lines[-1]


# -- web, todos, memory --------------------------------------------------------


def test_web_fetch_converts_html(ctx: ToolContext) -> None:
    html = (
        "<html><head><title>T</title><style>x{}</style></head>"
        "<body><h1>Title</h1><p>Hello <b>world</b></p><script>bad()</script></body>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/missing":
            return httpx.Response(404)
        return httpx.Response(200, text=html, headers={"content-type": "text/html"})

    ctx.http_transport = httpx.MockTransport(handler)
    out = WebFetchTool().run({"url": "https://example.test/page"}, ctx)
    assert out == "[https://example.test/page]\nTitle\nHello world"
    with pytest.raises(ToolError, match="HTTP 404"):
        WebFetchTool().run({"url": "https://example.test/missing"}, ctx)
    with pytest.raises(ToolError, match="only http"):
        WebFetchTool().run({"url": "file:///etc/passwd"}, ctx)


def test_web_fetch_network_error(ctx: ToolContext) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    ctx.http_transport = httpx.MockTransport(handler)
    with pytest.raises(ToolError, match="could not fetch"):
        WebFetchTool().run({"url": "https://example.test"}, ctx)


def test_html_to_text_collapses_whitespace() -> None:
    assert html_to_text("<div>a   b</div>\n\n\n<div>c</div>") == "a b\n\nc"


def test_todos(ctx: ToolContext) -> None:
    tool = TodoTool()
    out = tool.run(
        {
            "todos": [
                {"content": "plan", "status": "done"},
                {"content": "build", "status": "in_progress"},
                {"content": "ship", "status": "pending"},
                "junk",
            ]
        },
        ctx,
    )
    assert out == "[x] plan\n[>] build\n[ ] ship"
    assert len(ctx.todos) == 3
    assert tool.summary({"todos": [1, 2]}) == "2 items"
    with pytest.raises(ToolError):
        tool.run({"todos": "nope"}, ctx)
    assert tool.run({"todos": []}, ctx) == "(no todos)"


def test_remember_appends_to_memory(ctx: ToolContext) -> None:
    tool = RememberTool()
    tool.run({"fact": "Prefers  uv over pip"}, ctx)
    tool.run({"fact": "Uses WSL"}, ctx)
    lines = ctx.memory_path.read_text().splitlines()
    assert lines[0].startswith("- Prefers uv over pip (")
    assert lines[1].startswith("- Uses WSL (")
    with pytest.raises(ToolError):
        tool.run({"fact": "  "}, ctx)


def test_truncate_keeps_head_and_tail() -> None:
    assert truncate("short", 10) == "short"
    out = truncate("a" * 50 + "b" * 50, 30)
    assert out.startswith("a" * 20) and out.endswith("b" * 10)
    assert "70 characters omitted" in out


def test_schemas_and_missing_args() -> None:
    tools = default_tools()
    assert set(tools) == {
        "bash", "read_file", "write_file", "edit_file", "glob", "grep",
        "web_fetch", "todo_write", "remember",
    }  # fmt: skip
    for tool in tools.values():
        schema = tool.schema()["function"]
        assert schema["name"] == tool.name
        assert schema["parameters"]["type"] == "object"
    with pytest.raises(ToolError, match="missing required argument"):
        tools["edit_file"].check_args({"path": "x"})
    assert tools["read_file"].summary({"path": "a.txt"}) == "a.txt"


# -- permissions ---------------------------------------------------------------


def answers(*replies: str):
    queue = list(replies)
    asked: list[str] = []

    def confirm(tool, args) -> str:
        asked.append(tool.name)
        return queue.pop(0)

    return confirm, asked


def test_ask_mode_reads_freely_and_asks_for_writes() -> None:
    confirm, asked = answers("y", "n")
    policy = PermissionPolicy("ask", confirm)
    assert policy.check(ReadFileTool(), {"path": "x"}).allowed
    assert policy.check(BashTool(), {"command": "ls"}).allowed
    assert policy.check(WriteFileTool(), {"path": "x", "content": ""}).allowed
    denied = policy.check(WriteFileTool(), {"path": "x", "content": ""})
    assert not denied.allowed and "declined" in denied.reason
    assert policy.check(RememberTool(), {"fact": "x"}).allowed
    assert asked == ["write_file", "write_file"]


def test_always_covers_one_bash_program() -> None:
    confirm, asked = answers("a", "n")
    policy = PermissionPolicy("ask", confirm)
    assert policy.check(BashTool(), {"command": "git commit -m x"}).allowed
    assert policy.check(BashTool(), {"command": "git push"}).allowed
    assert not policy.check(BashTool(), {"command": "npm install"}).allowed
    assert asked == ["bash", "bash"]


def test_readonly_and_auto_modes() -> None:
    readonly = PermissionPolicy("readonly")
    assert readonly.check(GrepTool(), {"pattern": "x"}).allowed
    assert not readonly.check(BashTool(), {"command": "make"}).allowed
    assert not readonly.check(RememberTool(), {"fact": "x"}).allowed

    auto = PermissionPolicy("auto")
    assert auto.check(BashTool(), {"command": "make"}).allowed
    blocked = auto.check(BashTool(), {"command": "rm -rf /"})
    assert not blocked.allowed and blocked.reason.startswith("Blocked")


def test_no_confirm_callback_refuses_and_bad_mode_rejected() -> None:
    assert not PermissionPolicy("ask").check(WebFetchTool(), {"url": "x"}).allowed
    with pytest.raises(ValueError):
        PermissionPolicy("yolo")
    policy = PermissionPolicy()
    policy.set_mode("auto")
    assert policy.mode == "auto"
