"""Offline, single-claim calibration. Never connected to the public manual tool."""

from dataclasses import dataclass

QUESTION = "When does the synthetic policy close?"
ANSWER = "After seven days."
PASSAGE = "Synthetic return window. Requests close after seven days."
CURRENT = {"document_id": "policy", "version": "P2", "passage_id": "window"}
ABSTAIN = "I couldn't find specific information about that in the available documents."


@dataclass(frozen=True)
class Result:
    text: str
    verdict: str

    def evidence(self):
        supported = self.verdict == "supported"
        return {"verdict": self.verdict, "supported": supported,
                "citation": dict(CURRENT) if supported else None}


def check(query, collection, generate):
    """The collection and synchronous inference double are supplied by the test owner."""
    if not isinstance(query, str) or not query.strip() or len(query) > 160:
        return Result(ABSTAIN, "unsupported")
    try:
        batch = collection.query(query_texts=[query], n_results=3, include=["documents", "metadatas"])
        docs, metadata = batch["documents"], batch["metadatas"]
        if not (isinstance(docs, list) and isinstance(metadata, list)
                and len(docs) == len(metadata) == 1
                and isinstance(docs[0], list) and isinstance(metadata[0], list)
                and len(docs[0]) == len(metadata[0]) <= 3):
            return Result(ABSTAIN, "unavailable")
        if not docs[0] or query != QUESTION:
            return Result(ABSTAIN, "no_match")
        passages = [text for text, ref in zip(docs[0], metadata[0]) if ref == CURRENT]
        if passages != [PASSAGE]:
            return Result(ABSTAIN, "unsupported")
        # Only the single pinned passage is eligible to reach inference.
        answer = generate(query, passages[0])
    except Exception:
        return Result(ABSTAIN, "unavailable")
    if type(answer) is not str or answer.strip() != ANSWER:
        return Result(ABSTAIN, "unsupported")
    return Result(ANSWER, "supported")
