"""Synthetic Cell2Cell-shaped fixtures built with Faker, so CI never touches real customer data."""
import os

import numpy as np
import pandas as pd
import pytest
from faker import Faker

from src.data.validate import RAW_COLUMNS

os.environ.setdefault("RR_HASH_SALT", "test-salt")
YES_NO_COLS = ["ChildrenInHH", "HandsetRefurbished", "HandsetWebCapable", "TruckOwner", "RVOwner",
               "BuysViaMailOrder", "RespondsToMailOffers", "OptOutMailings", "NonUSTravel", "OwnsComputer",
               "HasCreditCard", "NewCellphoneUser", "NotNewCellphoneUser", "OwnsMotorcycle",
               "MadeCallToRetentionTeam", "MaritalStatus"]


@pytest.fixture(autouse=True)
def _isolated_audit(tmp_path, monkeypatch):
    from src.governance import audit
    monkeypatch.setattr(audit, "AUDIT_PATH", tmp_path / "audit.jsonl")
    yield


def make_raw(n: int = 400, seed: int = 7, source: str = "train") -> pd.DataFrame:
    fake = Faker()
    Faker.seed(seed)
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 20, n).astype(float) for c in RAW_COLUMNS})
    df["CustomerID"] = [3000000 + i * 4 + (0 if source == "train" else 2) for i in range(n)]
    df["Churn"] = rng.choice(["Yes", "No"], n, p=[0.29, 0.71]) if source == "train" else np.nan
    df["MonthlyRevenue"] = rng.gamma(2, 30, n).round(2)
    df["MonthsInService"] = rng.integers(6, 61, n)
    df["CurrentEquipmentDays"] = rng.integers(-5, 1500, n).astype(float)
    df["PercChangeMinutes"] = rng.normal(-10, 80, n).round()
    df["ServiceArea"] = [fake.lexify("???").upper() + fake.bothify("???###").upper() for _ in range(n)]
    df["AgeHH1"] = rng.choice([0, 25, 40, 55, 70], n).astype(float)
    df["IncomeGroup"] = rng.integers(0, 10, n)
    df["HandsetPrice"] = rng.choice(["Unknown", "30", "60", "150"], n)
    df["Homeownership"] = rng.choice(["Known", "Unknown"], n)
    df["CreditRating"] = rng.choice(["1-Highest", "2-High", "3-Good", "4-Medium", "5-Low"], n)
    df["PrizmCode"] = rng.choice(["Other", "Suburban", "Town", "Rural"], n)
    df["Occupation"] = rng.choice(["Other", "Professional", "Clerical"], n)
    for c in YES_NO_COLS:
        df[c] = rng.choice(["Yes", "No"], n)
    df.loc[:4, ["MonthlyRevenue", "MonthlyMinutes", "TotalRecurringCharge", "DirectorAssistedCalls",
                "OverageMinutes", "RoamingCalls"]] = np.nan
    df.loc[5:9, ["PercChangeMinutes", "PercChangeRevenues"]] = np.nan
    df.loc[10, "MonthlyRevenue"] = -6.17
    df.insert(1, "source_file", source)
    return df


@pytest.fixture
def raw_df():
    return pd.concat([make_raw(400, 7, "train"), make_raw(150, 8, "holdout")], ignore_index=True)
