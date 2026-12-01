from types import SimpleNamespace

from app.logging_config import request_id_var
from app.rbac import Role
from app.tracing import redact, redact_text, request_metadata, without


def test_redacts_card_numbers_and_emails():
    text = "card 4111 1111 1111 1111 and 4111-1111-1111-1111, mail a.b@bank.example, ref 2026"
    out = redact_text(text)
    assert "4111" not in out and "a.b@bank.example" not in out
    assert out.count("[CARD]") == 2 and "[EMAIL]" in out
    assert "2026" in out  # short numbers are kept


def test_truncates_long_strings():
    assert len(redact_text("x" * 5000)) < 2100


def test_redact_walks_nested_structures():
    assert redact({"a": ["me@x.example", {"b": "4111111111111111"}], "n": 5}) == {
        "a": ["[EMAIL]", {"b": "[CARD]"}], "n": 5}


def test_without_drops_arguments():
    assert without("pc")({"pc": object(), "texts": ["hi"]}) == {"texts": ["hi"]}


def test_request_metadata_has_request_id_and_role_not_email():
    token = request_id_var.set("abc123")
    try:
        extra = request_metadata(SimpleNamespace(role=Role.ANALYST, email="x@y.example"))
    finally:
        request_id_var.reset(token)
    assert extra["metadata"] == {"request_id": "abc123", "user_role": "analyst"}
    assert extra["tags"] == ["role:analyst"]
    assert "x@y.example" not in str(extra)
