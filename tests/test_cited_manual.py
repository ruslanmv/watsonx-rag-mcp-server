import importlib.util
import json
import logging
import os
import socket
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cited_fixture import ABSTAIN, ANSWER, CURRENT, PASSAGE, QUESTION, check


class Collection:
    """A fresh in-memory stand-in for Chroma, including per-passage metadata."""

    def __init__(self, db):
        self.db = db
        db.execute("CREATE TABLE passages (q, body, ref)")
        for version in ("P1", "P2"):
            db.execute("INSERT INTO passages VALUES (?, ?, ?)",
                       (QUESTION, PASSAGE, json.dumps(dict(CURRENT, version=version))))

    def query(self, *, query_texts, n_results, include):
        rows = self.db.execute(
            "SELECT body, ref FROM passages WHERE q=? ORDER BY rowid LIMIT ?",
            (query_texts[0], n_results),
        ).fetchall()
        found = {"documents": [[r[0] for r in rows]], "metadatas": [[json.loads(r[1]) for r in rows]]}
        return {key: found[key] for key in include}


@pytest.fixture
def corpus():
    with closing(sqlite3.connect(":memory:")) as db:
        yield Collection(db)


def test_current_only_and_no_content_export(corpus, caplog):
    infer = Mock(return_value=ANSWER)
    result = check(QUESTION, corpus, infer)
    infer.assert_called_once_with(QUESTION, PASSAGE)
    assert result.text == ANSWER
    assert result.evidence() == {"verdict": "supported", "supported": True, "citation": CURRENT}
    for secret in [QUESTION, PASSAGE, ANSWER, "P1"]:
        assert secret not in json.dumps(result.evidence()) + caplog.text


@pytest.mark.parametrize("issue", ["stale", "mixed", "wrong_id", "altered", "duplicate"])
def test_correct_looking_answer_with_untrusted_support_is_rejected(corpus, issue):
    bad = dict(CURRENT)
    if issue == "stale":
        bad["version"] = "P1"
    if issue == "mixed":
        bad["document_id"] = "another"
    if issue == "wrong_id":
        bad["passage_id"] = "appendix"
    corpus.db.execute("UPDATE passages SET ref=?, body=? WHERE rowid=2",
                      (json.dumps(bad), "modified" if issue == "altered" else PASSAGE))
    if issue == "duplicate":
        corpus.db.execute("UPDATE passages SET ref=?", (json.dumps(CURRENT),))
    infer = Mock(return_value=ANSWER)
    result = check(QUESTION, corpus, infer)
    assert result.verdict == "unsupported" and result.text == ABSTAIN
    assert result.evidence()["citation"] is None
    infer.assert_not_called()


def test_no_match_outage_and_invented_answer(corpus):
    infer = Mock(return_value="After nine days.")
    assert check("Unrelated question", corpus, infer).verdict == "no_match"
    infer.assert_not_called()
    wrong = check(QUESTION, corpus, infer)
    assert wrong.text == ABSTAIN and not wrong.evidence()["supported"]
    corpus.db.close()
    assert check(QUESTION, corpus, infer).verdict == "unavailable"
    infer.assert_called_once()


def test_real_text_entry_with_mocked_service_imports(corpus, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    denied = Mock(side_effect=AssertionError("network forbidden"))
    monkeypatch.setattr(socket.socket, "connect", denied)
    for name in ("WATSONX_APIKEY", "PROJECT_ID", "WATSONX_URL"):
        monkeypatch.setenv(name, "fixture-only")
    for key, module in {
        "dotenv": SimpleNamespace(load_dotenv=Mock()),
        "ibm_watsonx_ai": SimpleNamespace(APIClient=Mock(), Credentials=Mock()),
        "ibm_watsonx_ai.foundation_models": SimpleNamespace(ModelInference=Mock()),
        "ibm_watsonx_ai.metanames": SimpleNamespace(GenTextParamsMetaNames=Mock()),
        "chromadb": SimpleNamespace(Collection=Collection, PersistentClient=object),
        "pypdf": SimpleNamespace(PdfReader=denied),
        "mcp.server.fastmcp": SimpleNamespace(FastMCP=lambda _: SimpleNamespace(tool=lambda: lambda f: f)),
    }.items():
        monkeypatch.setitem(sys.modules, key, module)
    spec = importlib.util.spec_from_file_location("fixture_server", Path(__file__).parents[1] / "server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.pdf_collection = corpus
    mod.model.generate_text.return_value = {"results": [{"generated_text": ANSWER}]}
    assert mod.chat_with_manual(QUESTION) == check(QUESTION, corpus, lambda *_: ANSWER).text
    assert mod.chat_with_manual("Unrelated question") == ABSTAIN
    mod.model.generate_text.side_effect = RuntimeError(PASSAGE)
    assert mod.chat_with_manual(QUESTION).startswith("Error:")
    assert not any(raw in caplog.text for raw in [QUESTION, ANSWER, PASSAGE, "Unrelated question"])
    denied.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("MATRIXLAB_ROOT"), reason="requires paired test worktrees")
async def test_loopback_sidecar(monkeypatch, tmp_path, corpus):
    from typing import Any

    from mcp.server.fastmcp import FastMCP
    from paired_inspector import inspect_locally

    monkeypatch.syspath_prepend(os.environ["MATRIXLAB_ROOT"])
    bridge = FastMCP("fixture", stateless_http=True, json_response=True)
    infer = Mock(return_value=ANSWER)

    @bridge.tool()
    async def chat_with_manual(query: str) -> dict[str, Any]:
        return check(query, corpus, infer).evidence()

    async with inspect_locally(bridge.streamable_http_app(), "/mcp", tmp_path) as ask:
        assert [x["name"] for x in (await ask("list_capabilities"))["tools"]] == ["chat_with_manual"]
        for query, expected in [(QUESTION, "supported"), ("Unrelated", "no_match"), (QUESTION, "unavailable")]:
            if expected == "unavailable":
                corpus.db.close()
            out = await ask("invoke_tool_test", toolName="chat_with_manual", arguments={"query": query})
            assert not out.get("isError")
            evidence = out["structuredContent"]
            assert evidence["verdict"] == expected
            assert evidence["citation"] == (CURRENT if expected == "supported" else None)
            assert all(x not in json.dumps(out) for x in [query, ANSWER, PASSAGE, "P1"])
    infer.assert_called_once_with(QUESTION, PASSAGE)
