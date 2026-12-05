"""Unit tests for the introductory RAG retrieval workflow."""

import unittest
from unittest.mock import patch

from rag_intro import KNOWLEDGE_BASE, ask_llm, retrieve_info


class RetrieveInfoTests(unittest.TestCase):
    def test_retrieves_age_fact(self) -> None:
        self.assertEqual(
            retrieve_info("How old is Maya? What is her age?"),
            KNOWLEDGE_BASE["age"],
        )

    def test_retrieves_net_worth_fact(self) -> None:
        self.assertEqual(
            retrieve_info("What is Maya's net worth?"),
            KNOWLEDGE_BASE["net worth"],
        )

    def test_retrieves_both_facts_from_one_question(self) -> None:
        self.assertEqual(
            retrieve_info("Tell me Maya's age and net worth."),
            f"{KNOWLEDGE_BASE['age']}\n{KNOWLEDGE_BASE['net worth']}",
        )

    def test_keyword_matching_is_case_insensitive(self) -> None:
        self.assertEqual(
            retrieve_info("What is her NET WORTH?"),
            KNOWLEDGE_BASE["net worth"],
        )

    def test_unknown_keyword_returns_none(self) -> None:
        self.assertIsNone(retrieve_info("What is Maya's favorite color?"))

    def test_empty_question_returns_none(self) -> None:
        self.assertIsNone(retrieve_info(""))

    def test_no_groq_client_is_created_without_context(self) -> None:
        with patch("rag_intro._create_client") as create_client:
            answer = ask_llm("What is Maya's favorite color?")

        self.assertEqual(
            answer,
            "I don't have relevant information to answer that question.",
        )
        create_client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
