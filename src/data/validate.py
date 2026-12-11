"""Schema checks for the Cell2Cell files (FR1). Pandera rules are added in Sprint 2 (RR-06)."""

ID_COLUMN = "CustomerID"
TARGET = "Churn"
EXPECTED_N_COLUMNS = 58
RAW_COLUMNS = [
    "CustomerID",
    "Churn",
    "MonthlyRevenue",
    "MonthlyMinutes",
    "TotalRecurringCharge",
    "DirectorAssistedCalls",
    "OverageMinutes",
    "RoamingCalls",
    "PercChangeMinutes",
    "PercChangeRevenues",
    "DroppedCalls",
    "BlockedCalls",
    "UnansweredCalls",
    "CustomerCareCalls",
    "ThreewayCalls",
    "ReceivedCalls",
    "OutboundCalls",
    "InboundCalls",
    "PeakCallsInOut",
    "OffPeakCallsInOut",
    "DroppedBlockedCalls",
    "CallForwardingCalls",
    "CallWaitingCalls",
    "MonthsInService",
    "UniqueSubs",
    "ActiveSubs",
    "ServiceArea",
    "Handsets",
    "HandsetModels",
    "CurrentEquipmentDays",
    "AgeHH1",
    "AgeHH2",
    "ChildrenInHH",
    "HandsetRefurbished",
    "HandsetWebCapable",
    "TruckOwner",
    "RVOwner",
    "Homeownership",
    "BuysViaMailOrder",
    "RespondsToMailOffers",
    "OptOutMailings",
    "NonUSTravel",
    "OwnsComputer",
    "HasCreditCard",
    "RetentionCalls",
    "RetentionOffersAccepted",
    "NewCellphoneUser",
    "NotNewCellphoneUser",
    "ReferralsMadeBySubscriber",
    "IncomeGroup",
    "OwnsMotorcycle",
    "AdjustmentsToCreditRating",
    "HandsetPrice",
    "MadeCallToRetentionTeam",
    "CreditRating",
    "PrizmCode",
    "Occupation",
    "MaritalStatus",
]
NUMERIC_COLUMNS = [
    "MonthlyRevenue", "MonthlyMinutes", "TotalRecurringCharge", "OverageMinutes",
    "PercChangeMinutes", "DroppedCalls", "BlockedCalls", "CustomerCareCalls",
    "MonthsInService", "CurrentEquipmentDays", "RetentionCalls",
]
HELD_OUT_FOR_FAIRNESS = ["AgeHH1", "AgeHH2", "IncomeGroup", "CreditRating", "PrizmCode"]
EXCLUDED_DEMOGRAPHICS = [
    "ServiceArea", "ChildrenInHH", "TruckOwner", "RVOwner", "Homeownership",
    "BuysViaMailOrder", "RespondsToMailOffers", "NonUSTravel", "OwnsComputer",
    "HasCreditCard", "OwnsMotorcycle", "Occupation", "MaritalStatus",
]
CONTACT_CONSTRAINT = ["OptOutMailings"]


def check_columns(columns):
    """Return a list of problems found in a list of column names."""
    problems = []
    cols = list(columns)
    if len(cols) != EXPECTED_N_COLUMNS:
        problems.append(f"expected {EXPECTED_N_COLUMNS} columns, found {len(cols)}")
    for required in [ID_COLUMN, TARGET, *NUMERIC_COLUMNS]:
        if required not in cols:
            problems.append(f"missing column: {required}")
    return problems


def feature_columns(columns):
    """Columns allowed into the model (Ethical AI Charter: demographics never drive predictions)."""
    blocked = {ID_COLUMN, TARGET, *HELD_OUT_FOR_FAIRNESS, *EXCLUDED_DEMOGRAPHICS, *CONTACT_CONSTRAINT}
    return [c for c in columns if c not in blocked]
