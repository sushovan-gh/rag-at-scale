"""Document-level ACL unit and integration tests.

Proves two things:
1. Pure unit tests (zero external services required): the pre-filter builder
   constructs strict `allowed_users` filters for non-admin users, grants admin
   explicit unrestricted access, and fails closed on unknown users.
2. Live integration test (auto-skipped if Qdrant or Ollama are unreachable):
   Bob cannot retrieve Alice's private document from Qdrant even when querying
   with the exact verbatim secret text of Alice's document, while Alice and
   Admin retrieve it cleanly.
"""

from __future__ import annotations

import sys
import unittest
import urllib.error
import urllib.request
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag.acl import (
    ACL_PAYLOAD_FIELD,
    AclFilterSpec,
    build_acl_filter_spec,
    normalize_allowed_users,
    payload_matches_acl,
    validate_user,
)
from rag.config import get_settings


def _url_reachable(url: str, timeout_s: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            return 200 <= resp.status < 500
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


class TestAclPolicyUnit(unittest.TestCase):
    """Pure unit tests for ACL filter construction — runs without Qdrant/Ollama."""

    def test_alice_and_bob_get_prefilter_specs(self) -> None:
        self.assertEqual(
            build_acl_filter_spec("alice"),
            AclFilterSpec(field=ACL_PAYLOAD_FIELD, match_value="alice"),
        )
        self.assertEqual(
            build_acl_filter_spec("bob"),
            AclFilterSpec(field=ACL_PAYLOAD_FIELD, match_value="bob"),
        )

    def test_admin_gets_explicit_unrestricted_rule(self) -> None:
        self.assertIsNone(build_acl_filter_spec("admin"))
        self.assertIsNone(build_acl_filter_spec("  ADMIN  "))

    def test_unknown_user_fails_closed(self) -> None:
        for bad_user in ("", "mallory", "*", "alice,bob"):
            with self.assertRaises(ValueError):
                validate_user(bad_user)
            with self.assertRaises(ValueError):
                build_acl_filter_spec(bad_user)

    def test_normalize_allowed_users_always_includes_owner(self) -> None:
        self.assertEqual(normalize_allowed_users("alice", []), ["alice"])
        self.assertEqual(
            normalize_allowed_users("alice", ["admin"]),
            ["admin", "alice"],
        )

    def test_bob_cannot_match_alice_private_payload(self) -> None:
        alice_private_payload = {
            "doc_id": "alice_secret_001",
            "owner_id": "alice",
            "allowed_users": ["alice"],
        }
        self.assertTrue(payload_matches_acl(alice_private_payload, "alice"))
        self.assertTrue(payload_matches_acl(alice_private_payload, "admin"))
        self.assertFalse(payload_matches_acl(alice_private_payload, "bob"))


class TestAclQdrantIntegration(unittest.TestCase):
    """End-to-end Qdrant pre-filter ACL test; skips when local services are offline."""

    def test_bob_cannot_retrieve_alice_private_doc_even_with_exact_text(self) -> None:
        settings = get_settings()
        if not _url_reachable(f"{settings.qdrant_url}/collections"):
            self.skipTest(f"Qdrant not reachable at {settings.qdrant_url}")
        if not _url_reachable(f"{settings.ollama_host}/api/tags"):
            self.skipTest(f"Ollama not reachable at {settings.ollama_host}")

        try:
            from rag.embeddings import OllamaEmbedder
            from rag.ingest.pdf import ingest_documents
            from rag.models import Document
            from rag.retrieve import Retriever
            from rag.store import QdrantStore
        except ImportError as exc:
            self.skipTest(f"Required runtime dependency not installed: {exc}")

        secret_text = (
            "Alice private compensation memo: Project Obsidian-7421 bonus pool "
            "authorization token is OBS-9981-PRIVATE."
        )
        alice_doc = Document(
            doc_id="doc_alice_private",
            text=secret_text,
            owner_id="alice",
            allowed_users=["alice"],
            source="private/alice_memo.txt",
        )
        bob_doc = Document(
            doc_id="doc_bob_public",
            text="Quarterly team standup schedule for Engineering takes place on Tuesdays.",
            owner_id="bob",
            allowed_users=["bob", "alice"],
            source="shared/standup.txt",
        )

        temp_collection = f"test_acl_{uuid.uuid4().hex[:8]}"
        store = QdrantStore(
            url=settings.qdrant_url,
            collection_name=temp_collection,
        )
        try:
            with OllamaEmbedder(
                ollama_host=settings.ollama_host,
                model=settings.embed_model,
            ) as embedder:
                ingest_documents(
                    [alice_doc, bob_doc],
                    embedder=embedder,
                    store=store,
                    settings=settings,
                    strategy="fixed",
                    recreate_collection=True,
                )
                retriever = Retriever(embedder=embedder, store=store, default_top_k=5)

                # Bob queries using the EXACT verbatim text of Alice's private document.
                bob_res = retriever.retrieve(query=secret_text, user_id="bob", top_k=5)
                bob_doc_ids = {c.doc_id for c in bob_res.chunks}
                self.assertNotIn(
                    "doc_alice_private",
                    bob_doc_ids,
                    "ACL breach: Bob retrieved Alice's private document!",
                )

                # Alice MUST retrieve her own private document.
                alice_res = retriever.retrieve(query=secret_text, user_id="alice", top_k=5)
                alice_doc_ids = {c.doc_id for c in alice_res.chunks}
                self.assertIn("doc_alice_private", alice_doc_ids)

                # Admin MUST retrieve Alice's private document via explicit admin rule.
                admin_res = retriever.retrieve(query=secret_text, user_id="admin", top_k=5)
                admin_doc_ids = {c.doc_id for c in admin_res.chunks}
                self.assertIn("doc_alice_private", admin_doc_ids)
        finally:
            store.delete_collection()


if __name__ == "__main__":
    unittest.main()
