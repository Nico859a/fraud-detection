import pytest
from risk_rules import label_risk, score_transaction

# Completely clean transaction — every signal at its lowest tier, scores 0.
BASE_TX = {
    "device_risk_score": 5,
    "is_international": 0,
    "amount_usd": 20.0,
    "velocity_24h": 1,
    "failed_logins_24h": 0,
    "prior_chargebacks": 0,
    "kyc_level": "full",
    "account_age_days": 365,
}


def tx(**overrides):
    return {**BASE_TX, **overrides}


# ---------------------------------------------------------------------------
# label_risk — exact boundary values
# ---------------------------------------------------------------------------

class TestLabelRisk:
    def test_score_zero_is_low(self):
        assert label_risk(0) == "low"

    def test_score_29_is_low(self):
        assert label_risk(29) == "low"

    def test_score_30_is_medium(self):
        assert label_risk(30) == "medium"

    def test_score_59_is_medium(self):
        assert label_risk(59) == "medium"

    def test_score_60_is_high(self):
        assert label_risk(60) == "high"

    def test_score_100_is_high(self):
        assert label_risk(100) == "high"


# ---------------------------------------------------------------------------
# score_transaction — base case
# ---------------------------------------------------------------------------

class TestBaseTransaction:
    def test_clean_transaction_scores_zero(self):
        assert score_transaction(BASE_TX) == 0


# ---------------------------------------------------------------------------
# score_transaction — each signal in isolation with exact point values
# ---------------------------------------------------------------------------

class TestDeviceRiskScore:
    def test_score_below_40_adds_nothing(self):
        assert score_transaction(tx(device_risk_score=39)) == 0

    def test_score_40_adds_10(self):
        assert score_transaction(tx(device_risk_score=40)) == 10

    def test_score_69_adds_10(self):
        assert score_transaction(tx(device_risk_score=69)) == 10

    def test_score_70_adds_25(self):
        assert score_transaction(tx(device_risk_score=70)) == 25

    def test_score_100_adds_25(self):
        assert score_transaction(tx(device_risk_score=100)) == 25


class TestInternational:
    def test_domestic_adds_nothing(self):
        assert score_transaction(tx(is_international=0)) == 0

    def test_international_adds_15(self):
        assert score_transaction(tx(is_international=1)) == 15


class TestAmount:
    def test_below_500_adds_nothing(self):
        assert score_transaction(tx(amount_usd=499.99)) == 0

    def test_500_adds_10(self):
        assert score_transaction(tx(amount_usd=500)) == 10

    def test_999_adds_10(self):
        assert score_transaction(tx(amount_usd=999.99)) == 10

    def test_1000_adds_25(self):
        assert score_transaction(tx(amount_usd=1000)) == 25

    def test_large_amount_adds_25(self):
        assert score_transaction(tx(amount_usd=5000)) == 25


class TestVelocity:
    def test_below_3_adds_nothing(self):
        assert score_transaction(tx(velocity_24h=2)) == 0

    def test_3_adds_5(self):
        assert score_transaction(tx(velocity_24h=3)) == 5

    def test_5_adds_5(self):
        assert score_transaction(tx(velocity_24h=5)) == 5

    def test_6_adds_20(self):
        assert score_transaction(tx(velocity_24h=6)) == 20

    def test_high_velocity_adds_20(self):
        assert score_transaction(tx(velocity_24h=20)) == 20


class TestFailedLogins:
    def test_0_adds_nothing(self):
        assert score_transaction(tx(failed_logins_24h=0)) == 0

    def test_1_adds_nothing(self):
        assert score_transaction(tx(failed_logins_24h=1)) == 0

    def test_2_adds_10(self):
        assert score_transaction(tx(failed_logins_24h=2)) == 10

    def test_4_adds_10(self):
        assert score_transaction(tx(failed_logins_24h=4)) == 10

    def test_5_adds_20(self):
        assert score_transaction(tx(failed_logins_24h=5)) == 20

    def test_many_failed_logins_adds_20(self):
        assert score_transaction(tx(failed_logins_24h=99)) == 20


class TestPriorChargebacks:
    def test_0_adds_nothing(self):
        assert score_transaction(tx(prior_chargebacks=0)) == 0

    def test_1_adds_5(self):
        assert score_transaction(tx(prior_chargebacks=1)) == 5

    def test_2_adds_20(self):
        assert score_transaction(tx(prior_chargebacks=2)) == 20

    def test_many_adds_20(self):
        assert score_transaction(tx(prior_chargebacks=10)) == 20


class TestKycLevel:
    def test_full_kyc_adds_nothing(self):
        assert score_transaction(tx(kyc_level="full")) == 0

    def test_basic_kyc_adds_10(self):
        assert score_transaction(tx(kyc_level="basic")) == 10


class TestAccountAge:
    def test_established_account_adds_nothing(self):
        assert score_transaction(tx(account_age_days=91)) == 0

    def test_91_days_adds_nothing(self):
        assert score_transaction(tx(account_age_days=91)) == 0

    def test_90_days_adds_10(self):
        assert score_transaction(tx(account_age_days=90)) == 10

    def test_31_days_adds_10(self):
        assert score_transaction(tx(account_age_days=31)) == 10

    def test_30_days_adds_20(self):
        assert score_transaction(tx(account_age_days=30)) == 20

    def test_brand_new_account_adds_20(self):
        assert score_transaction(tx(account_age_days=1)) == 20


# ---------------------------------------------------------------------------
# score_transaction — score clamping
# ---------------------------------------------------------------------------

class TestScoreClamping:
    def test_score_cannot_exceed_100(self):
        worst_case = tx(
            device_risk_score=85,
            is_international=1,
            amount_usd=2000,
            velocity_24h=10,
            failed_logins_24h=8,
            prior_chargebacks=3,
            kyc_level="basic",
            account_age_days=5,
        )
        assert score_transaction(worst_case) == 100

    def test_score_cannot_go_below_zero(self):
        # No signal should ever produce a negative score.
        assert score_transaction(BASE_TX) == 0


# ---------------------------------------------------------------------------
# score_transaction — known fraud patterns score high
# ---------------------------------------------------------------------------

class TestKnownFraudPatterns:
    def test_high_risk_device_international_high_velocity(self):
        # Mirrors transaction 50011 from the sample data.
        fraud = tx(
            device_risk_score=85,
            is_international=1,
            amount_usd=1400,
            velocity_24h=8,
            failed_logins_24h=7,
            prior_chargebacks=1,
            kyc_level="basic",
            account_age_days=18,
        )
        assert score_transaction(fraud) == 100
        assert label_risk(score_transaction(fraud)) == "high"

    def test_new_account_basic_kyc_scores_high(self):
        risky = tx(
            device_risk_score=75,
            is_international=1,
            amount_usd=620,
            velocity_24h=5,
            failed_logins_24h=3,
            kyc_level="basic",
            account_age_days=12,
        )
        assert label_risk(score_transaction(risky)) == "high"

    def test_clean_domestic_low_value_scores_low(self):
        clean = tx(
            device_risk_score=8,
            is_international=0,
            amount_usd=45,
            velocity_24h=1,
            failed_logins_24h=0,
            prior_chargebacks=0,
            kyc_level="full",
            account_age_days=720,
        )
        assert label_risk(score_transaction(clean)) == "low"
