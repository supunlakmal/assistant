"""Sandbox tests: allowed analysis works; escapes are blocked by each layer."""
import asyncio
import json
import subprocess
import sys

import pytest

from app import config
from app.errors import ToolTimeoutError
from app.sandbox import RUNNER, SandboxViolation, check_code, run_analysis

DATA = {"incidents": [
    {"incident_id": "A", "service": "payment-switch", "created_date": "2026-01-14",
     "failed_transactions": 100, "root_cause_category": "pool"},
    {"incident_id": "B", "service": "card-auth-service", "created_date": "2026-08-22",
     "failed_transactions": 300, "root_cause_category": "gateway"},
    {"incident_id": "C", "service": "card-auth-service", "created_date": "2025-06-18",
     "failed_transactions": 50, "root_cause_category": "gateway"},
]}


def run(code, datasets=DATA):
    return asyncio.run(run_analysis(code, datasets))


# --- layer 1: static check --------------------------------------------------

@pytest.mark.parametrize("code, reason", [
    ("import os", "import of 'os'"),
    ("import subprocess as s", "import of 'subprocess'"),
    ("from os import path", "import from 'os'"),
    ("open('x')", "use of 'open'"),
    ("eval('1')", "use of 'eval'"),
    ("exec('1')", "use of 'exec'"),
    ("__import__('os')", "use of '__import__'"),
    ("getattr(pd, 'read_csv')", "use of 'getattr'"),
    ("x = ().__class__.__bases__", "private attribute"),
    ("x = pd._libs", "private attribute '_libs'"),
    ("x = pd.read_csv('a.csv')", "'read_csv'"),
    ("incidents.to_csv('out.csv')", "'to_csv'"),
    ("np.load('a.npy')", "'load'"),
    ("g = (i for i in [1]); g.gi_frame.f_globals", "blocked attribute"),
    ("x = 'a__b'", "strings containing '__'"),
    ("global x", "global/nonlocal"),
    ("x = (", "Syntax error"),
    ("   ", "empty"),
])
def test_static_check_rejects(code, reason):
    with pytest.raises(SandboxViolation) as info:
        check_code(code)
    assert reason in info.value.public_message
    assert info.value.status_code == 400


@pytest.mark.parametrize("code", [
    "import pandas as pd",
    "import numpy as np\nfrom collections import Counter\nimport math, statistics, datetime",
    "result = incidents.groupby('service').size()",
])
def test_static_check_allows_analysis_code(code):
    check_code(code)


def test_code_length_limit():
    with pytest.raises(SandboxViolation):
        check_code("x = 1\n" * 2000)


# --- running real analysis --------------------------------------------------

def test_dataframe_result_becomes_table():
    r = run("result = incidents.groupby('root_cause_category')['failed_transactions'].sum()")
    assert r["ok"] and r["result"]["type"] == "table"
    assert r["result"]["columns"] == ["root_cause_category", "failed_transactions"]
    assert dict(map(tuple, r["result"]["rows"])) == {"gateway": 350, "pool": 100}


def test_dates_are_datetimes_and_scalars_are_values():
    r = run("result = int((incidents.created_date >= '2026-01-01').sum())")
    assert r["result"] == {"type": "value", "value": 2}


def test_print_is_captured():
    r = run("import math\nprint(math.sqrt(16))\nresult = None")
    assert r["stdout"].strip() == "4.0"


def test_snippet_error_is_reported_not_raised():
    r = run("x = 1\ny = incidents['no_such_column']")
    assert r["ok"] is False
    assert "KeyError" in r["error"] and "line 2" in r["error"]


def test_infinite_loop_times_out(monkeypatch):
    monkeypatch.setattr(config, "ANALYSIS_TIMEOUT_SECONDS", 1)
    with pytest.raises(ToolTimeoutError):
        run("while True:\n    pass")


def test_large_tables_are_truncated():
    r = run("result = pd.DataFrame({'n': range(2000)})")
    assert r["result"]["total_rows"] == 2000
    assert len(r["result"]["rows"]) == 500 and r["result"]["truncated"]


# --- layers 2 and 3: the child process on its own ---------------------------
# These skip the static check on purpose, to prove the runtime still holds.

def run_child(code: str) -> dict:
    proc = subprocess.run(
        [sys.executable, "-I", str(RUNNER)],
        input=json.dumps({"code": code, "datasets": {}}).encode(),
        capture_output=True, timeout=30, check=True,
    )
    return json.loads(proc.stdout)


def test_runtime_blocks_imports_without_static_check():
    r = run_child("import os")
    assert not r["ok"] and "import of 'os' is not allowed" in r["error"]


@pytest.mark.parametrize("code", ["open('x')", "eval('1')", "getattr(1, 'real')", "globals()"])
def test_runtime_has_no_dangerous_builtins(code):
    r = run_child(code)
    assert not r["ok"] and "NameError" in r["error"]


def test_child_environment_has_no_secrets(monkeypatch):
    """The parent starts the child with an empty environment, so API keys are
    not readable even after an escape. Check what the child actually receives."""
    import app.sandbox as sandbox

    seen = {}
    real_run = subprocess.run

    def spy(*args, **kwargs):
        seen["env"] = kwargs["env"]
        return real_run(*args, **kwargs)

    monkeypatch.setenv("PINECONE_API_KEY", "should-not-leak")
    monkeypatch.setattr(sandbox.subprocess, "run", spy)
    run("result = 1")
    assert "PINECONE_API_KEY" not in seen["env"]
    assert set(seen["env"]) <= {"SYSTEMROOT"}
