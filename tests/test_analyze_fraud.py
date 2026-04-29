import pandas as pd
import pytest
from analyze_fraud import score_transactions, summarize_results, load_inputs


# ---------------------------------------------------------------------------
# summarize_results — metric validation with controlled data
# ---------------------------------------------------------------------------

@pytest.fixture
def scored_df():
    return pd.DataFrame([
        {"transaction_id": 1, "amount_usd": 100.0, "risk_label": "high"},
        {"transaction_id": 2, "amount_usd": 200.0, "risk_label": "high"},
        {"transaction_id": 3, "amount_usd": 50.0,  "risk_label": "low"},
        {"transaction_id": 4, "amount_usd": 75.0,  "risk_label": "low"},
    ])


@pytest.fixture
def chargebacks_df():
    # Only transactions 1 and 2 resulted in chargebacks.
    return pd.DataFrame([
        {"transaction_id": 1},
        {"transaction_id": 2},
    ])


class TestSummarizeResults:
    def test_returns_dataframe(self, scored_df, chargebacks_df):
        result = summarize_results(scored_df, chargebacks_df)
        assert isinstance(result, pd.DataFrame)

    def test_contains_expected_columns(self, scored_df, chargebacks_df):
        result = summarize_results(scored_df, chargebacks_df)
        for col in ["risk_label", "transactions", "total_amount_usd", "avg_amount_usd",
                    "chargebacks", "chargeback_rate"]:
            assert col in result.columns

    def test_transaction_counts_per_label(self, scored_df, chargebacks_df):
        result = summarize_results(scored_df, chargebacks_df)
        high_row = result[result["risk_label"] == "high"].iloc[0]
        low_row  = result[result["risk_label"] == "low"].iloc[0]
        assert high_row["transactions"] == 2
        assert low_row["transactions"] == 2

    def test_total_amount_per_label(self, scored_df, chargebacks_df):
        result = summarize_results(scored_df, chargebacks_df)
        high_row = result[result["risk_label"] == "high"].iloc[0]
        low_row  = result[result["risk_label"] == "low"].iloc[0]
        assert high_row["total_amount_usd"] == pytest.approx(300.0)
        assert low_row["total_amount_usd"] == pytest.approx(125.0)

    def test_avg_amount_per_label(self, scored_df, chargebacks_df):
        result = summarize_results(scored_df, chargebacks_df)
        high_row = result[result["risk_label"] == "high"].iloc[0]
        assert high_row["avg_amount_usd"] == pytest.approx(150.0)

    def test_chargeback_rate_high_label_is_1(self, scored_df, chargebacks_df):
        result = summarize_results(scored_df, chargebacks_df)
        high_row = result[result["risk_label"] == "high"].iloc[0]
        assert high_row["chargeback_rate"] == pytest.approx(1.0)

    def test_chargeback_rate_low_label_is_0(self, scored_df, chargebacks_df):
        result = summarize_results(scored_df, chargebacks_df)
        low_row = result[result["risk_label"] == "low"].iloc[0]
        assert low_row["chargeback_rate"] == pytest.approx(0.0)

    def test_chargeback_count_matches_overlapping_ids(self, scored_df, chargebacks_df):
        result = summarize_results(scored_df, chargebacks_df)
        high_row = result[result["risk_label"] == "high"].iloc[0]
        assert high_row["chargebacks"] == 2

    def test_partial_chargeback_rate(self):
        # 1 of 2 high-risk transactions was a chargeback → rate = 0.5
        scored = pd.DataFrame([
            {"transaction_id": 1, "amount_usd": 100.0, "risk_label": "high"},
            {"transaction_id": 2, "amount_usd": 200.0, "risk_label": "high"},
        ])
        chargebacks = pd.DataFrame([{"transaction_id": 1}])
        result = summarize_results(scored, chargebacks)
        high_row = result[result["risk_label"] == "high"].iloc[0]
        assert high_row["chargeback_rate"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Integration — run the full pipeline against the sample CSV data
# ---------------------------------------------------------------------------

class TestIntegration:
    @pytest.fixture(scope="class")
    def pipeline_output(self):
        accounts, transactions, chargebacks = load_inputs()
        scored = score_transactions(transactions, accounts)
        summary = summarize_results(scored, chargebacks)
        return scored, summary

    def test_all_confirmed_chargebacks_score_high(self, pipeline_output):
        scored, _ = pipeline_output
        # These transaction IDs are confirmed fraud in chargebacks.csv.
        confirmed_fraud_ids = {50003, 50006, 50008, 50011, 50013, 50014, 50015, 50019}
        fraud_rows = scored[scored["transaction_id"].isin(confirmed_fraud_ids)]
        assert (fraud_rows["risk_label"] == "high").all(), (
            f"Expected all confirmed chargebacks to be 'high', got:\n"
            f"{fraud_rows[['transaction_id', 'risk_score', 'risk_label']]}"
        )

    def test_clean_transactions_not_high(self, pipeline_output):
        scored, _ = pipeline_output
        # These domestic, low-device-risk, single-transaction accounts should not be high risk.
        clean_ids = {50001, 50004, 50009, 50012, 50016}
        clean_rows = scored[scored["transaction_id"].isin(clean_ids)]
        assert (clean_rows["risk_label"] != "high").all(), (
            f"Expected clean transactions to not be 'high', got:\n"
            f"{clean_rows[['transaction_id', 'risk_score', 'risk_label']]}"
        )

    def test_high_tier_chargeback_rate_is_1(self, pipeline_output):
        _, summary = pipeline_output
        high_row = summary[summary["risk_label"] == "high"].iloc[0]
        assert high_row["chargeback_rate"] == pytest.approx(1.0), (
            f"Expected 100% chargeback rate in high tier, got {high_row['chargeback_rate']:.2%}"
        )

    def test_low_tier_chargeback_rate_is_0(self, pipeline_output):
        _, summary = pipeline_output
        low_row = summary[summary["risk_label"] == "low"].iloc[0]
        assert low_row["chargeback_rate"] == pytest.approx(0.0), (
            f"Expected 0% chargeback rate in low tier, got {low_row['chargeback_rate']:.2%}"
        )

    def test_all_transactions_are_scored(self, pipeline_output):
        scored, _ = pipeline_output
        assert scored["risk_score"].notna().all()
        assert scored["risk_label"].notna().all()

    def test_risk_scores_within_valid_range(self, pipeline_output):
        scored, _ = pipeline_output
        assert (scored["risk_score"] >= 0).all()
        assert (scored["risk_score"] <= 100).all()
