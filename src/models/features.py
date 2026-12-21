"""Module 4 feature contract: which columns the model may use, and how they are prepared.

Rules come from configs/params.yaml and the Module 1 Ethical AI Charter:
* protected / audit-only attributes (age, income, credit rating, area type) never enter X;
* ServiceArea-derived fields (service_metro and the metro aggregates) are excluded as income proxies (ER1);
* OptOutMailings is a contact constraint, not a predictor;
* identifiers, the split label and the source file are not features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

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
    "minutes_per_sub": "Minutes per active line", "revenue_per_sub": "Revenue per active line",
    "equip_to_tenure": "Handset age relative to tenure", "care_per_100_min": "Care calls per 100 min",
    "unanswered_share": "Share of calls unanswered", "received_to_outbound": "Received-to-outbound call ratio",
    "peak_share": "Share of calls at peak", "recurring_share": "Recurring charge share of bill",
    "minutes_change_abs": "Change in minutes (absolute)", "handsets_per_year": "Handsets per year of tenure",
    "handset_price_x_age": "Handset price x handset age",
}


ENGINEERED = ["minutes_per_sub", "revenue_per_sub", "equip_to_tenure", "care_per_100_min", "unanswered_share",
              "received_to_outbound", "peak_share", "recurring_share", "minutes_change_abs", "handsets_per_year",
              "handset_price_x_age"]


def add_engineered_features(d: pd.DataFrame) -> pd.DataFrame:
    """Module 5 ratio and interaction features built only from behavioural fields already in X."""
    d = d.copy()
    eps = 1.0
    d["minutes_per_sub"] = d["MonthlyMinutes"] / (d["ActiveSubs"].clip(lower=1))
    d["revenue_per_sub"] = d["MonthlyRevenue"] / (d["ActiveSubs"].clip(lower=1))
    d["equip_to_tenure"] = d["CurrentEquipmentDays"] / (30.4 * d["MonthsInService"].clip(lower=1))
    d["care_per_100_min"] = 100 * d["CustomerCareCalls"] / (d["MonthlyMinutes"] + eps)
    d["unanswered_share"] = d["UnansweredCalls"] / (d["OutboundCalls"] + d["UnansweredCalls"] + eps)
    d["received_to_outbound"] = d["ReceivedCalls"] / (d["OutboundCalls"] + eps)
    d["peak_share"] = d["PeakCallsInOut"] / (d["PeakCallsInOut"] + d["OffPeakCallsInOut"] + eps)
    d["recurring_share"] = d["TotalRecurringCharge"] / (d["MonthlyRevenue"] + eps)
    d["minutes_change_abs"] = d["PercChangeMinutes"] * d["MonthlyMinutes"] / 100
    d["handsets_per_year"] = d["Handsets"] / (d["MonthsInService"].clip(lower=1) / 12)
    d["handset_price_x_age"] = d["HandsetPrice"].fillna(0) * d["CurrentEquipmentDays"]
    d[ENGINEERED] = d[ENGINEERED].replace([np.inf, -np.inf], np.nan)
    return d


def label(feature: str) -> str:
    base = feature.split("__")[-1]
    if base.startswith("tenure_band_"):
        return "Tenure band " + base.removeprefix("tenure_band_")
    return LABELS.get(base, base)


def split_frame(df: pd.DataFrame, split: str) -> tuple[pd.DataFrame, pd.Series]:
    part = df[df["split"] == split]
    return part[FEATURES], part[TARGET].astype(int)


def engineer() -> FunctionTransformer:
    """Pipeline step that adds ENGINEERED columns, so the API input contract (FEATURES) is unchanged."""
    return FunctionTransformer(add_engineered_features, validate=False)


def preprocessor(scale: bool, engineered: bool = True) -> ColumnTransformer:
    """Median imputation (any field may be missing at serving time) + one-hot tenure band.

    Scaling is applied only for logistic regression; tree models do not need it.
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [("num", Pipeline(num_steps), NUMERIC + (ENGINEERED if engineered else [])),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)],
        verbose_feature_names_out=False,
    )
