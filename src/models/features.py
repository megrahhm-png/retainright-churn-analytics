"""Module 4 feature contract: which columns the model may use, and how they are prepared.

Rules come from configs/params.yaml and the Module 1 Ethical AI Charter:
* protected / audit-only attributes (age, income, credit rating, area type) never enter X;
* ServiceArea-derived fields (service_metro and the metro aggregates) are excluded as income proxies (ER1);
* OptOutMailings is a contact constraint, not a predictor;
* identifiers, the split label and the source file are not features.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churn"
ID = "customer_key"
NON_FEATURES = [ID, "source_file", "split", TARGET]
PROXY_EXCLUDED = ["service_metro", "metro_customers", "metro_avg_dropped_calls", "metro_avg_revenue"]
CONTACT_ONLY = ["OptOutMailings"]
LEAKAGE_CHECKED = ["MadeCallToRetentionTeam", "RetentionCalls", "RetentionOffersAccepted"]
CATEGORICAL = ["tenure_band"]

NUMERIC = [
    "MonthlyRevenue", "MonthlyMinutes", "TotalRecurringCharge", "DirectorAssistedCalls", "OverageMinutes",
    "RoamingCalls", "PercChangeMinutes", "PercChangeRevenues", "DroppedCalls", "BlockedCalls", "UnansweredCalls",
    "CustomerCareCalls", "ThreewayCalls", "ReceivedCalls", "OutboundCalls", "InboundCalls", "PeakCallsInOut",
    "OffPeakCallsInOut", "DroppedBlockedCalls", "CallForwardingCalls", "CallWaitingCalls", "MonthsInService",
    "UniqueSubs", "ActiveSubs", "Handsets", "HandsetModels", "CurrentEquipmentDays", "HandsetRefurbished",
    "HandsetWebCapable", "RetentionCalls", "RetentionOffersAccepted", "NewCellphoneUser", "NotNewCellphoneUser",
    "ReferralsMadeBySubscriber", "AdjustmentsToCreditRating", "HandsetPrice", "MadeCallToRetentionTeam",
    "usage_missing", "change_missing", "MonthlyRevenue_was_negative", "TotalRecurringCharge_was_negative",
    "CurrentEquipmentDays_was_negative", "handset_price_unknown", "handset_over_1yr", "contract_window_11_16",
    "minutes_falling_sharply", "any_care_call", "drop_block_per_100_min", "overage_share", "revenue_per_minute",
]
FEATURES = NUMERIC + CATEGORICAL

# Plain-language labels used for reason codes (Module 1 FR3) and charts.
LABELS = {
    "CurrentEquipmentDays": "Handset age (days)", "MonthsInService": "Months in service",
    "MonthlyMinutes": "Monthly minutes", "PercChangeMinutes": "Change in minutes vs prior period",
    "PercChangeRevenues": "Change in revenue vs prior period", "MonthlyRevenue": "Monthly revenue",
    "TotalRecurringCharge": "Recurring plan charge", "OverageMinutes": "Overage minutes",
    "CustomerCareCalls": "Customer care calls", "DroppedCalls": "Dropped calls", "BlockedCalls": "Blocked calls",
    "UnansweredCalls": "Unanswered calls", "HandsetWebCapable": "Web-capable handset",
    "HandsetRefurbished": "Refurbished handset", "RetentionCalls": "Calls to retention team",
    "MadeCallToRetentionTeam": "Called retention team", "HandsetPrice": "Handset price", "ActiveSubs": "Active lines",
    "UniqueSubs": "Lines on account", "handset_over_1yr": "Handset older than 1 year",
    "contract_window_11_16": "In months 11-16 (contract window)", "minutes_falling_sharply": "Minutes falling sharply",
    "drop_block_per_100_min": "Dropped/blocked per 100 min", "overage_share": "Share of minutes in overage",
    "revenue_per_minute": "Revenue per minute", "ReceivedCalls": "Received calls", "InboundCalls": "Inbound calls",
    "OutboundCalls": "Outbound calls", "PeakCallsInOut": "Peak calls", "OffPeakCallsInOut": "Off-peak calls",
    "Handsets": "Handsets owned", "HandsetModels": "Handset models owned", "AdjustmentsToCreditRating":
    "Credit-rating adjustments", "RetentionOffersAccepted": "Retention offers accepted", "ThreewayCalls":
    "Three-way calls", "RoamingCalls": "Roaming calls", "DirectorAssistedCalls": "Director-assisted calls",
    "CallWaitingCalls": "Call-waiting calls", "CallForwardingCalls": "Call-forwarding calls",
    "DroppedBlockedCalls": "Dropped + blocked calls", "ReferralsMadeBySubscriber": "Referrals made",
    "NewCellphoneUser": "New cellphone user", "NotNewCellphoneUser": "Not a new cellphone user",
    "handset_price_unknown": "Handset price unknown", "usage_missing": "Usage data missing",
    "change_missing": "Change data missing", "any_care_call": "Any care call",
}


def label(feature: str) -> str:
    base = feature.split("__")[-1]
    if base.startswith("tenure_band_"):
        return "Tenure band " + base.removeprefix("tenure_band_")
    return LABELS.get(base, base)


def split_frame(df: pd.DataFrame, split: str) -> tuple[pd.DataFrame, pd.Series]:
    part = df[df["split"] == split]
    return part[FEATURES], part[TARGET].astype(int)


def preprocessor(scale: bool) -> ColumnTransformer:
    """Median imputation (any field may be missing at serving time) + one-hot tenure band.

    Scaling is applied only for logistic regression; tree models do not need it.
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [("num", Pipeline(num_steps), NUMERIC),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)],
        verbose_feature_names_out=False,
    )
