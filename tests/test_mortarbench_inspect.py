"""Unit tests for the MortarBench Inspect AI harness (inspect_evals.mortarbench)."""

import asyncio
import json
import unittest

from inspect_ai.model import ModelOutput
from inspect_ai.scorer import Target
from inspect_ai.solver import TaskState

from inspect_evals.mortarbench.mortarbench import (
    _extract_accounts,
    _extract_list,
    _flatten_transactions,
    _gold_tokens,
    calculate_f1_score,
    create_record_to_sample,
    mortarbench_scorer,
    normalize_boolean_answer,
    normalize_dollar_answer,
)


def _make_state(completion: str, answer_type: str, **meta_extra) -> TaskState:
    state = TaskState(
        model="mockllm/model",
        sample_id="1-1",
        epoch=1,
        input="Question",
        messages=[],
        metadata={"answer_type": answer_type, **meta_extra},
    )
    state.output = ModelOutput.from_content("mockllm/model", completion)
    return state


class TestMortarBenchInspectHelpers(unittest.TestCase):
    def test_flatten_and_extract_accounts(self):
        statement = {
            "override_accounts": [
                {
                    "type": "depository",
                    "subtype": "checking",
                    "numbers": {"account": "220011003344"},
                    "transactions": [
                        {
                            "transaction_id": "plaid-1-00001",
                            "description": "KLARNA PAYMENT",
                            "amount": 50.0,
                            "currency": "USD",
                            "date_transacted": "2025-01-10",
                            "date_posted": "2025-01-10",
                        }
                    ],
                }
            ]
        }
        txns = _flatten_transactions(statement)
        self.assertEqual(len(txns), 1)
        self.assertEqual(txns[0]["transaction_id"], "plaid-1-00001")
        self.assertEqual(txns[0]["account_last4"], "3344")

        accts = _extract_accounts(statement)
        self.assertEqual(len(accts), 1)
        self.assertEqual(accts[0]["account_number_last4"], "3344")

    def test_plaid_files_bundle(self):
        statement = {
            "plaid_files": [
                {
                    "override_accounts": [
                        {
                            "type": "depository",
                            "subtype": "savings",
                            "numbers": {"account": "99887766"},
                            "transactions": [{"transaction_id": "plaid-4-00001", "amount": 10}],
                        }
                    ]
                }
            ]
        }
        self.assertEqual(len(_flatten_transactions(statement)), 1)
        self.assertEqual(_extract_accounts(statement)[0]["account_number_last4"], "7766")

    def test_normalizers_and_extract_list(self):
        self.assertEqual(normalize_boolean_answer("Yes."), "yes")
        self.assertEqual(normalize_boolean_answer("Based on the statement, no"), "no")
        self.assertEqual(normalize_dollar_answer("$1,234.56"), 1234.56)
        self.assertEqual(normalize_dollar_answer("from 5000 to 5234.50"), 5234.50)
        self.assertEqual(
            _extract_list('Some prose\n```json\n["plaid-1-00001"]\n```'),
            '["plaid-1-00001"]',
        )
        self.assertEqual(_gold_tokens("none", "txn_id_list"), set())
        self.assertEqual(_gold_tokens("12345678, 9921", "account_id_list"), {"5678", "9921"})
        self.assertEqual(calculate_f1_score(set(), set()), 1.0)
        self.assertAlmostEqual(calculate_f1_score({"a", "b"}, {"a", "b", "c"}), 0.8)

    def test_create_record_to_sample(self):
        record = {
            "question_id": "1-1",
            "loan_id": "85670492709",
            "test_case_number": 1,
            "question": "Any BNPL?",
            "answer": "none",
            "answer_type": "txn_id_list",
            "pii": False,
            "bank_statement": json.dumps(
                {
                    "override_accounts": [
                        {
                            "type": "depository",
                            "subtype": "checking",
                            "numbers": {"account": "00003344"},
                            "transactions": [],
                        }
                    ]
                }
            ),
            "ulad_du": "<MESSAGE/>",
        }
        sample = create_record_to_sample(two_stage=False, use_domain_expertise=True)(record)
        self.assertEqual(sample.id, "1-1")
        self.assertIn("Domain Expertise:", sample.input)
        self.assertIn("Return ONLY a valid JSON list", sample.input)
        self.assertEqual(sample.metadata["account_last4"], ["3344"])


class TestMortarBenchScorer(unittest.TestCase):
    def setUp(self):
        self.scorer = mortarbench_scorer()

    def test_boolean_score(self):
        res = asyncio.run(self.scorer(_make_state("Yes.", "boolean"), Target("yes")))
        self.assertEqual(res.value, {"exact_match": 1.0, "f1": 1.0})

    def test_txn_id_list_partial_f1(self):
        res = asyncio.run(
            self.scorer(
                _make_state(
                    '["plaid-1-00011", "plaid-1-00030"]',
                    "txn_id_list",
                    transactions=[
                        {"transaction_id": "plaid-1-00011"},
                        {"transaction_id": "plaid-1-00030"},
                        {"transaction_id": "plaid-1-00035"},
                    ],
                ),
                Target("plaid-1-00011, plaid-1-00030, plaid-1-00035"),
            )
        )
        self.assertEqual(res.value["exact_match"], 0.0)
        self.assertAlmostEqual(res.value["f1"], 0.8)

    def test_crit_threshold_filtering(self):
        res = asyncio.run(
            self.scorer(
                _make_state(
                    json.dumps(
                        [
                            {"transaction_id": "plaid-1-00011", "confidence": 5},
                            {"transaction_id": "plaid-1-00030", "confidence": 3},
                        ]
                    ),
                    "txn_id_list",
                    method="crit",
                    confidence_threshold=5,
                    transactions=[
                        {"transaction_id": "plaid-1-00011"},
                        {"transaction_id": "plaid-1-00030"},
                    ],
                ),
                Target("plaid-1-00011"),
            )
        )
        self.assertEqual(res.value, {"exact_match": 1.0, "f1": 1.0})

    def test_account_id_list_score(self):
        res = asyncio.run(
            self.scorer(
                _make_state('["3434", "7878"]', "account_id_list", account_last4=["3434", "7878"]),
                Target("3434, 7878"),
            )
        )
        self.assertEqual(res.value, {"exact_match": 1.0, "f1": 1.0})

    def test_dollar_amount_score(self):
        res = asyncio.run(self.scorer(_make_state("$1,234.57", "dollar_amount"), Target("1234.56")))
        self.assertEqual(res.value["exact_match"], 1.0)
        self.assertAlmostEqual(res.value["f1"], 1.0 - 0.01 / 1234.56)


if __name__ == "__main__":
    unittest.main()
