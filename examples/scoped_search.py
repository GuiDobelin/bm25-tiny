"""Search a help-desk knowledge base where each team only sees its own articles.

One shared index holds every article; `ids` restricts each query to what the asking
team may read, without building one index per team. Run: python examples/scoped_search.py
"""

import tempfile
from pathlib import Path

from bm25_tiny import BM25

ARTICLES = [
    ("pub-reset", "How to reset your password from the login page.", {"team": "public"}),
    ("pub-2fa", "Turn on two-factor authentication in your profile.", {"team": "public"}),
    ("billing-refund", "Refunds for annual plans are prorated by month.", {"team": "billing"}),
    ("billing-vat", "VAT invoices: add the tax id before the first payment.", {"team": "billing"}),
    ("eng-reset", "Password reset emails bounce: check the SMTP relay logs.", {"team": "eng"}),
    ("eng-oncall", "On-call: page the database owner for error code E1205.", {"team": "eng"}),
]


def visible_ids(index: BM25, team: str) -> set[str]:
    """Articles a team may read: its own plus the public ones, from the stored metadata."""
    return {doc_id for doc_id in index if index.metadata(doc_id)["team"] in (team, "public")}


def main() -> None:
    index = BM25()
    index.add_many(ARTICLES)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kb.json"
        index.save(path)
        index = BM25.load(path)  # metadata survives the round trip

    for team in ("billing", "eng"):
        print(f"[{team}] password reset")
        for r in index.search("password reset", k=3, ids=visible_ids(index, team)):
            print(f"  {r.score:5.2f}  {r.id:14} ({r.metadata['team']})")


if __name__ == "__main__":
    main()
