"""Child process that runs one analysis snippet. Started by app/sandbox.py, never imported.

Protocol: one JSON object on stdin {"code": str, "datasets": {name: [row, ...]}},
one JSON object on stdout {"ok": bool, "result": ..., "stdout": str, "error": str}.

This file deliberately imports nothing from the app: it runs as
`python -I sandbox_runner.py` with an empty environment and an empty temporary
working directory. The code was already checked by the parent (AST allowlist);
here it additionally runs with a reduced set of builtins and an import function
that only allows the analysis libraries.
"""
import builtins
import contextlib
import io
import json
import sys
import traceback

import numpy as np
import pandas as pd

ALLOWED_MODULES = {"pandas", "numpy", "math", "statistics", "datetime", "collections"}
SAFE_BUILTINS = [
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "format",
    "frozenset", "int", "isinstance", "len", "list", "map", "max", "min", "print", "range",
    "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip",
    "ValueError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError", "Exception",
    "True", "False", "None",
]
MAX_ROWS = 500
MAX_STDOUT = 10_000


def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split(".")[0] not in ALLOWED_MODULES:
        raise ImportError(f"import of '{name}' is not allowed")
    return builtins.__import__(name, globals, locals, fromlist, level)


def to_jsonable(value):
    """Convert the snippet's `result` into a table / value the API can return."""
    if isinstance(value, pd.Series):
        value = value.reset_index()
    if isinstance(value, pd.DataFrame):
        df = value.head(MAX_ROWS)
        return {
            "type": "table",
            "columns": [str(c) for c in df.columns],
            "rows": json.loads(df.to_json(orient="values", date_format="iso")),
            "total_rows": int(len(value)),
            "truncated": len(value) > MAX_ROWS,
        }
    if isinstance(value, (np.generic,)):
        value = value.item()
    if isinstance(value, (pd.Timestamp,)):
        value = value.isoformat()
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        value = repr(value)[:2000]
    return {"type": "value", "value": value}


def main() -> None:
    request = json.loads(sys.stdin.read())
    namespace = {
        "__builtins__": {**{n: getattr(builtins, n) for n in SAFE_BUILTINS}, "__import__": safe_import},
        "pd": pd,
        "np": np,
    }
    for name, rows in request.get("datasets", {}).items():
        df = pd.DataFrame(rows)
        for col in df.columns:
            if col.endswith("_date"):
                df[col] = pd.to_datetime(df[col])
        namespace[name] = df

    out = io.StringIO()
    response = {"ok": True, "result": None, "stdout": "", "error": None}
    try:
        with contextlib.redirect_stdout(out):
            exec(compile(request["code"], "<analysis>", "exec"), namespace)  # noqa: S102
        if "result" in namespace:
            response["result"] = to_jsonable(namespace["result"])
    except Exception as exc:  # the snippet's own error: report it, don't crash
        frame = next((f for f in reversed(traceback.extract_tb(exc.__traceback__))
                      if f.filename == "<analysis>"), None)
        where = f" (line {frame.lineno})" if frame else ""
        response.update(ok=False, error=f"{type(exc).__name__}: {exc}{where}"[:1000])
    response["stdout"] = out.getvalue()[:MAX_STDOUT]
    sys.stdout.write(json.dumps(response, default=str))


if __name__ == "__main__":
    main()
