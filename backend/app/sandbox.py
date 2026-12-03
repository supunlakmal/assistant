"""Safe execution of short pandas analysis snippets (the "Python analysis tool").

The agents will generate analysis code with an LLM, so the code is treated as
untrusted. Layers of protection:

1. Static check (this module, before anything runs): the code is parsed and
   rejected if it imports anything outside ALLOWED_MODULES, uses a blocked
   builtin (open, eval, exec, getattr, __import__, ...), touches any `_private`
   or dunder attribute, or calls a file / network I/O method (read_csv, to_csv,
   np.load, ...).
2. Separate process: `python -I sandbox_runner.py` (isolated mode), an EMPTY
   environment (no API keys or secrets to read), and an empty temporary working
   directory that is deleted afterwards.
3. Restricted runtime: inside the child the code gets only a small set of safe
   builtins and an import function that enforces the same module allowlist.
4. Limits: wall-clock timeout (the process is killed), a cap on concurrent runs,
   capped stdout / result size.

Known limit: there is no memory cap on Windows (no `resource` module); in
Docker the container memory limit covers this.

The snippet sees the datasets as pandas DataFrames, plus `pd` and `np`, and
returns its answer by assigning to a variable named `result`.

Design patterns:
- Code as a tool: the LLM writes code, this module runs it safely.
- Defence in depth: static check, separate process, restricted runtime, limits.
- Bulkhead: an asyncio.Semaphore caps how many sandboxes run at once.
"""
import ast
import asyncio
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from langsmith import traceable

from app import config
from app.errors import AppError, ToolTimeoutError
from app.tracing import redact

log = logging.getLogger(__name__)

RUNNER = Path(__file__).resolve().parent / "sandbox_runner.py"
MAX_CODE_CHARS = 5_000
MAX_OUTPUT_BYTES = 2_000_000

ALLOWED_MODULES = frozenset({"pandas", "numpy", "math", "statistics", "datetime", "collections"})
BLOCKED_NAMES = frozenset({
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "help",
    "globals", "locals", "vars", "dir", "getattr", "setattr", "delattr", "hasattr",
    "exit", "quit", "memoryview", "type", "object", "super", "classmethod", "staticmethod",
    "property", "__builtins__", "__loader__", "__spec__",
})
# Methods that read or write files, talk to the network or evaluate strings.
BLOCKED_ATTRIBUTES = frozenset({
    "to_csv", "to_pickle", "to_parquet", "to_excel", "to_feather", "to_hdf", "to_sql",
    "to_stata", "to_clipboard", "to_orc", "to_xml", "to_latex", "to_html", "to_json",
    "to_markdown", "read_pickle", "load", "save", "savez", "savez_compressed", "fromfile",
    "tofile", "loadtxt", "savetxt", "genfromtxt", "memmap", "ctypeslib", "lib", "eval",
    "system", "popen", "HDFStore", "ExcelWriter", "ExcelFile", "f2py", "distutils", "testing",
    # Frame / code / generator internals: a known route back to the real builtins.
    "gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame", "ag_code", "f_globals",
    "f_locals", "f_builtins", "f_back", "f_code", "tb_frame", "tb_next", "co_code",
})

_semaphore: asyncio.Semaphore | None = None


class SandboxViolation(AppError):
    """The code was rejected before running. The message says why and is safe to show."""

    status_code = 400
    public_message = "This code is not allowed."


def check_code(code: str) -> None:
    """Raise SandboxViolation if the code uses anything outside the allowlist."""
    if not code.strip():
        raise SandboxViolation("empty code", public_message="The code is empty.")
    if len(code) > MAX_CODE_CHARS:
        raise SandboxViolation("too long", public_message=f"Code must be at most {MAX_CODE_CHARS} characters.")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxViolation(
            "syntax error", public_message=f"Syntax error on line {exc.lineno}: {exc.msg}"
        ) from None

    def reject(node: ast.AST, why: str) -> None:
        line = getattr(node, "lineno", "?")
        raise SandboxViolation(f"blocked: {why}", public_message=f"Not allowed on line {line}: {why}.")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_MODULES:
                    reject(node, f"import of '{alias.name}' (allowed: {', '.join(sorted(ALLOWED_MODULES))})")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_MODULES:
                reject(node, f"import from '{node.module}'")
        elif isinstance(node, ast.Name) and (node.id in BLOCKED_NAMES or node.id.startswith("__")):
            reject(node, f"use of '{node.id}'")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                reject(node, f"access to private attribute '{node.attr}'")
            if node.attr in BLOCKED_ATTRIBUTES or node.attr.startswith("read_"):
                reject(node, f"blocked attribute '{node.attr}' (file, network, eval or interpreter internals)")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            reject(node, "global/nonlocal statements")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            reject(node, "strings containing '__'")


def _run_process(payload: bytes, timeout: float) -> dict:
    with tempfile.TemporaryDirectory(prefix="sandbox-") as workdir:
        env = {"SYSTEMROOT": os.environ.get("SYSTEMROOT", "")} if os.name == "nt" else {}
        try:
            proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
                [sys.executable, "-I", str(RUNNER)],
                input=payload,
                capture_output=True,
                timeout=timeout,
                cwd=workdir,
                env=env,
            )
        except subprocess.TimeoutExpired:
            raise ToolTimeoutError(
                f"analysis timed out after {timeout}s",
                public_message=f"The analysis took longer than {timeout:g} seconds and was stopped.",
            ) from None
    if proc.returncode != 0 or len(proc.stdout) > MAX_OUTPUT_BYTES:
        raise AppError(
            f"sandbox exited {proc.returncode}, {len(proc.stdout)} bytes; "
            f"stderr: {proc.stderr.decode(errors='replace')[-500:]}",
            public_message="The analysis could not be completed (output too large or the process failed).",
        )
    return json.loads(proc.stdout)


def _trace_analysis_inputs(inputs: dict) -> dict:
    """The code, plus dataset sizes only (the rows themselves stay out of the trace)."""
    return {"code": redact(inputs["code"]),
            "datasets": {k: f"{len(v)} rows" for k, v in inputs["datasets"].items()}}


@traceable(name="python_analysis", run_type="tool",
           process_inputs=_trace_analysis_inputs, process_outputs=redact)
async def run_analysis(code: str, datasets: dict[str, list[dict[str, Any]]]) -> dict:
    """Check and run `code` with `datasets` as DataFrames. Returns the runner's
    response: {"ok", "result", "stdout", "error"}. A runtime error in the snippet
    is returned as ok=False (so an agent can fix its code); a rejected snippet
    raises SandboxViolation, a slow one ToolTimeoutError."""
    global _semaphore
    check_code(code)
    if _semaphore is None:
        _semaphore = asyncio.Semaphore(config.ANALYSIS_MAX_CONCURRENT)
    payload = json.dumps({"code": code, "datasets": datasets}, default=str).encode()
    start = time.perf_counter()
    async with _semaphore:
        response = await asyncio.to_thread(_run_process, payload, config.ANALYSIS_TIMEOUT_SECONDS)
    log.info(
        "analysis_run",
        extra={"ok": response["ok"], "code_chars": len(code),
               "duration_ms": round((time.perf_counter() - start) * 1000)},
    )
    return response
