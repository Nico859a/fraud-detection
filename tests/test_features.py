import pandas as pd
import pytest
from features import build_model_frame


@pytest.fixture
def sample_transactions():
    return pd.DataFrame([
        {"transaction_id": 1, "account_id": 10, "amount_usd": 100.0, "device_risk_score": 20},
        {"transaction_id": 2, "account_id": 11, "amount_usd": 500.0, "device_risk_score": 60},
        {"transaction_id": 3, "account_id": 99, "amount_usd": 50.0,  "device_risk_score": 10},
    ])


@pytest.fixture
def sample_accounts():
    return pd.DataFrame([
        {"account_id": 10, "kyc_level": "full",  "account_age_days": 400, "prior_chargebacks": 0},
        {"account_id": 11, "kyc_level": "basic", "account_age_days": 15,  "prior_chargebacks": 1},
    ])


class TestBuildModelFrame:
    def test_returns_dataframe(self, sample_transactions, sample_accounts):
        result = build_model_frame(sample_transactions, sample_accounts)
        assert isinstance(result, pd.DataFrame)

    def test_row_count_matches_transactions(self, sample_transactions, sample_accounts):
        result = build_model_frame(sample_transactions, sample_accounts)
        assert len(result) == len(sample_transactions)

    def test_account_columns_joined(self, sample_transactions, sample_accounts):
        result = build_model_frame(sample_transactions, sample_accounts)
        for col in ["kyc_level", "account_age_days", "prior_chargebacks"]:
            assert col in result.columns

    def test_transaction_columns_preserved(self, sample_transactions, sample_accounts):
        result = build_model_frame(sample_transactions, sample_accounts)
        for col in ["transaction_id", "amount_usd", "device_risk_score"]:
            assert col in result.columns

    def test_account_data_correctly_matched(self, sample_transactions, sample_accounts):
        result = build_model_frame(sample_transactions, sample_accounts)
        row = result[result["account_id"] == 11].iloc[0]
        assert row["kyc_level"] == "basic"
        assert row["account_age_days"] == 15
        assert row["prior_chargebacks"] == 1

    def test_unmatched_account_produces_nulls(self, sample_transactions, sample_accounts):
        # account_id 99 has no matching account row — left join should yield NaN.
        result = build_model_frame(sample_transactions, sample_accounts)
        unmatched = result[result["account_id"] == 99].iloc[0]
        assert pd.isna(unmatched["kyc_level"])
