"""Test-wide setup. Runs before any test module imports the app."""
import os

# Never send traces from tests (python-dotenv does not override variables that
# are already set, so this wins over LANGSMITH_TRACING=true in backend/.env).
os.environ["LANGSMITH_TRACING"] = "false"
