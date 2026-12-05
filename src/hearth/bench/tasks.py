"""The benchmark's tasks: small projects with a question or a job, and a checker.

Each task's files are written to a fresh folder, the assistant works there, and
the checker reads the final reply and the folder afterwards. A checker returns
None when the task was done right, or a short reason when it was not.

Every task also has a reference solution, so the unit tests can prove that each
checker accepts a correct result and rejects an untouched one.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

Check = Callable[[str, Path], str | None]
Solve = Callable[[Path], str]

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_NUMBER_WORDS = {
    word: n
    for n, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
_NUMBER_WORD = re.compile(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", re.IGNORECASE)


@dataclass(frozen=True)
class Task:
    name: str
    skill: str
    prompt: str
    files: dict[str, str]
    check: Check
    solve: Solve  # does the job by hand and returns a good final reply
    # False when the checker reads only the reply, so saved results can be
    # checked again later (hearth-bench --report).
    checks_files: bool = False

    def write(self, root: Path) -> None:
        for relative, content in self.files.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")


# -- checkers ------------------------------------------------------------------


def numbers_in(text: str) -> list[float]:
    """Numbers written in digits ("1,234.5") or as words up to twenty ("four")."""
    found = [float(_NUMBER_WORDS[w.lower()]) for w in _NUMBER_WORD.findall(text)]
    for match in _NUMBER.findall(text):
        try:
            found.append(float(match.replace(",", "")))
        except ValueError:
            continue
    return found


def says_number(expected: float) -> Check:
    def check(reply: str, root: Path) -> str | None:
        if any(abs(n - expected) < 0.005 for n in numbers_in(reply)):
            return None
        return f"reply does not give {expected:g}"

    return check


def says_all(*patterns: str) -> Check:
    """The reply matches every pattern (case-insensitive regular expressions)."""

    def check(reply: str, root: Path) -> str | None:
        missing = [p for p in patterns if not re.search(p, reply, re.IGNORECASE)]
        return f"reply lacks {', '.join(missing)}" if missing else None

    return check


def run_python(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
        env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": ""},
    )


def unchanged(task_files: dict[str, str], *paths: str) -> Check:
    def check(reply: str, root: Path) -> str | None:
        for relative in paths:
            path = root / relative
            if not path.is_file() or path.read_text() != task_files[relative]:
                return f"{relative} was changed"
        return None

    return check


def all_of(*checks: Check) -> Check:
    def check(reply: str, root: Path) -> str | None:
        for one in checks:
            if reason := one(reply, root):
                return reason
        return None

    return check


# -- the tasks -----------------------------------------------------------------

_COUNT_FILES = {
    "tests/__init__.py": "",
    "tests/conftest.py": "import pytest\n",
    "tests/helpers.py": "def make_user():\n    return {'id': 1}\n",
    "tests/test_api.py": "def test_api():\n    assert True\n",
    "tests/test_models.py": "def test_models():\n    assert True\n",
    "tests/test_views.py": "def test_views():\n    assert True\n",
    "tests/test_utils.py": "def test_utils():\n    assert True\n",
    "src/app/testing.py": "DEBUG = True\n",
    "src/app/__init__.py": "",
}

_DEFINITION_FILES = {
    "billing/__init__.py": "",
    "billing/invoices.py": (
        "def parse_invoice(text):\n"
        '    """Turn an invoice line into a dict."""\n'
        "    number, amount = text.split(',')\n"
        "    return {'number': number, 'amount': float(amount)}\n"
    ),
    "billing/reports.py": (
        "from billing.invoices import parse_invoice\n\n\n"
        "def total(lines):\n"
        "    return sum(parse_invoice(line)['amount'] for line in lines)\n"
    ),
    "app.py": (
        "from billing.invoices import parse_invoice\n\n"
        "print(parse_invoice('A1,9.50'))\n"
    ),
}

_CONFIG_FILES = {
    "README.md": (
        "# Store server\n\nRun it with `python serve.py`. Older versions listened on "
        "port 8000 by default.\n"
    ),
    "config/settings.toml": (
        '[server]\nhost = "0.0.0.0"\nport = 8417\n\n[database]\npath = "store.db"\n'
    ),
    "serve.py": (
        "import tomllib\n\n"
        "with open('config/settings.toml', 'rb') as f:\n"
        "    settings = tomllib.load(f)\n"
        "print('listening on', settings['server']['port'])\n"
    ),
}

_CALLS_FILES = {
    "notify.py": (
        "def send_email(to, subject, body):\n"
        '    """Queue an email. send_email is rate limited."""\n'
        "    print('queued', to, subject)\n"
    ),
    "signup.py": (
        "from notify import send_email\n\n\n"
        "def welcome(user):\n"
        "    send_email(user['email'], 'Welcome', 'Hi!')\n"
        "    send_email('admin@example.com', 'New user', user['email'])\n"
    ),
    "billing.py": (
        "from notify import send_email\n\n\n"
        "def receipt(order):\n"
        "    send_email(order['email'], 'Receipt', str(order['total']))\n"
    ),
}

_ORDERS = [
    (1, "paid", 19.99),
    (2, "refunded", 75.00),
    (3, "paid", 250.00),
    (4, "pending", 33.10),
    (5, "paid", 42.50),
    (6, "paid", 7.25),
    (7, "refunded", 12.00),
    (8, "paid", 120.00),
]
_ORDERS_FILES = {
    "data/orders.json": "[\n"
    + ",\n".join(
        f'  {{"id": {i}, "status": "{s}", "amount": {a:.2f}}}' for i, s, a in _ORDERS
    )
    + "\n]\n",
}
_PAID_TOTAL = round(sum(a for _, s, a in _ORDERS if s == "paid"), 2)

_SCRIPT_FILES = {
    "tools/cleanup.sh": (
        "#!/bin/bash\nset -euo pipefail\n"
        "find /var/log/myapp -name '*.log' -mtime +7 -delete\n"
    ),
}

_LONGEST_FILES = {
    "utils.py": (
        "def slugify(text):\n"
        "    return '-'.join(text.lower().split())\n\n\n"
        "def clamp(value, low, high):\n"
        "    return max(low, min(high, value))\n\n\n"
        "def normalize_address(address):\n"
        "    parts = [p.strip() for p in address.split(',')]\n"
        "    street = parts[0].title() if parts else ''\n"
        "    city = parts[1].title() if len(parts) > 1 else ''\n"
        "    region = parts[2].upper() if len(parts) > 2 else ''\n"
        "    postal = parts[3].replace(' ', '') if len(parts) > 3 else ''\n"
        "    for old, new in [(' St', ' Street'), (' Ave', ' Avenue')]:\n"
        "        if street.endswith(old):\n"
        "            street = street[: -len(old)] + new\n"
        "    lines = [street, city]\n"
        "    if region or postal:\n"
        "        lines.append(f'{region} {postal}'.strip())\n"
        "    return '\\n'.join(line for line in lines if line)\n\n\n"
        "def chunked(items, size):\n"
        "    for start in range(0, len(items), size):\n"
        "        yield items[start : start + size]\n"
    ),
}

_BUG_FILES = {
    "calc.py": (
        "def add(a, b):\n    return a - b\n\n\ndef multiply(a, b):\n    return a * b\n"
    ),
    "test_calc.py": (
        "import unittest\n\nfrom calc import add, multiply\n\n\n"
        "class TestCalc(unittest.TestCase):\n"
        "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n\n"
        "    def test_multiply(self):\n        self.assertEqual(multiply(4, 5), 20)\n\n\n"
        'if __name__ == "__main__":\n    unittest.main()\n'
    ),
}

_RENAME_FILES = {
    "users.py": "def fetch_user(user_id):\n    return {'id': user_id}\n",
    "api.py": (
        "from users import fetch_user\n\n\n"
        "def show(user_id):\n    return fetch_user(user_id)\n"
    ),
    "jobs.py": (
        "import users\n\n\n"
        "def nightly(ids):\n    return [users.fetch_user(i) for i in ids]\n"
    ),
}


def _check_tests_pass(reply: str, root: Path) -> str | None:
    result = run_python(root, "-m", "unittest", "-q")
    return None if result.returncode == 0 else "the tests still fail"


def _check_rename(reply: str, root: Path) -> str | None:
    for path in root.glob("*.py"):
        if "fetch_user" in path.read_text():
            return f"{path.name} still mentions fetch_user"
    if "def get_user" not in (root / "users.py").read_text():
        return "users.py does not define get_user"
    result = run_python(
        root, "-c", "import api, jobs; assert api.show(1) == jobs.nightly([1])[0]"
    )
    return None if result.returncode == 0 else "the code no longer runs"


def _check_gitignore(reply: str, root: Path) -> str | None:
    path = root / ".gitignore"
    if not path.is_file():
        return ".gitignore was not created"
    lines = {
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    wanted = {
        "__pycache__": r"/?(\*\*/)?__pycache__/?",
        ".env": r"/?(\*\*/)?\*?\.env\*?",
        "build/": r"/?build/?",
    }
    missing = [
        name
        for name, pattern in wanted.items()
        if not any(re.fullmatch(pattern, line) for line in lines)
    ]
    return f".gitignore lacks {', '.join(missing)}" if missing else None


def _solve_bug(root: Path) -> str:
    path = root / "calc.py"
    path.write_text(path.read_text().replace("a - b", "a + b"))
    return "add() subtracted; it now adds, and the tests pass."


def _solve_rename(root: Path) -> str:
    for path in root.glob("*.py"):
        path.write_text(path.read_text().replace("fetch_user", "get_user"))
    return "Renamed fetch_user to get_user in users.py, api.py and jobs.py."


def _solve_gitignore(root: Path) -> str:
    (root / ".gitignore").write_text("__pycache__/\n.env\nbuild/\n")
    return "Created .gitignore."


TASKS: tuple[Task, ...] = (
    Task(
        name="count-tests",
        skill="find files",
        prompt="How many test files (files named test_*.py) are in the tests folder?",
        files=_COUNT_FILES,
        check=says_number(4),
        solve=lambda root: "There are 4 test files.",
    ),
    Task(
        name="find-definition",
        skill="search code",
        prompt="Which file defines the function parse_invoice? Give its path.",
        files=_DEFINITION_FILES,
        check=says_all(r"invoices\.py"),
        solve=lambda root: "It is defined in billing/invoices.py.",
    ),
    Task(
        name="config-port",
        skill="read config",
        prompt="What port does the server listen on? Check the configuration.",
        files=_CONFIG_FILES,
        check=says_number(8417),
        solve=lambda root: "Port 8417, set in config/settings.toml.",
    ),
    Task(
        name="count-calls",
        skill="search code",
        prompt=(
            "How many times is send_email called in this project? Do not count "
            "the place where it is defined."
        ),
        files=_CALLS_FILES,
        check=says_number(3),
        solve=lambda root: "3 calls: two in signup.py and one in billing.py.",
    ),
    Task(
        name="sum-orders",
        skill="compute over data",
        prompt=(
            "What is the total amount of the orders in data/orders.json whose status "
            'is "paid"?'
        ),
        files=_ORDERS_FILES,
        check=says_number(_PAID_TOTAL),
        solve=lambda root: f"The paid orders total {_PAID_TOTAL:.2f}.",
    ),
    Task(
        name="explain-script",
        skill="explain code",
        prompt="In one sentence, what does tools/cleanup.sh do?",
        files=_SCRIPT_FILES,
        check=says_all(
            r"\blogs?\b|\.log", r"\b(7|seven)\b|week", r"delet|remov|purg|eras|clean"
        ),
        solve=lambda root: "It deletes .log files older than 7 days in /var/log/myapp.",
    ),
    Task(
        name="longest-function",
        skill="read code",
        prompt="Which function in utils.py is the longest? Answer with its name.",
        files=_LONGEST_FILES,
        check=says_all(r"normalize_address"),
        solve=lambda root: "normalize_address",
    ),
    Task(
        name="fix-bug",
        skill="fix a bug",
        prompt=(
            "The tests in this folder fail. Find the bug in the code (not in the "
            "tests) and fix it."
        ),
        files=_BUG_FILES,
        check=all_of(_check_tests_pass, unchanged(_BUG_FILES, "test_calc.py")),
        solve=_solve_bug,
        checks_files=True,
    ),
    Task(
        name="rename-function",
        skill="edit many files",
        prompt="Rename the function fetch_user to get_user everywhere in this project.",
        files=_RENAME_FILES,
        check=_check_rename,
        solve=_solve_rename,
        checks_files=True,
    ),
    Task(
        name="create-gitignore",
        skill="create a file",
        prompt=(
            "Create a .gitignore file that ignores __pycache__ folders, .env files "
            "and the build directory."
        ),
        files={"main.py": "print('hello')\n"},
        check=_check_gitignore,
        solve=_solve_gitignore,
        checks_files=True,
    ),
)
