# Cited manual calibration

The normal chat_with_manual(query) tool still returns text. The application
no longer logs the raw query, retrieved passages, prompt, answer or upstream
error payload in this function. The separate cited_fixture module has no
service imports or registration. It is an offline check for a single synthetic
claim and does not provide citation guarantees for arbitrary documents.

Run `python -m pytest -q tests/test_cited_manual.py` with pytest and pytest-asyncio.
Each check owns a private in-memory collection, mocks generation and deletes
the collection on exit. P1 and P2 deliberately contain the same sentence.
Only the exact current P2 passage and expected answer support a positive
verdict. No match, unsupported content and an unavailable backend stay distinct.
Only the verdict, support flag and allowlisted citation may leave the harness.

The paired job supplies a disposable FastMCP adapter exercised through
MatrixLab and Inspector. It never imports deployed credentials, uploads PDFs
or starts Chroma or a hosted model. Discard the fixture to roll back.
A passing fixture supplies no authority to publish a verification badge.
