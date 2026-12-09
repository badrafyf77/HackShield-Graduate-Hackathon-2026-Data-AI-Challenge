"""Shared feature encoding for the fraud prior (Kaggle vehicle-claim-fraud data -> numeric features in real units).

Used by training/fraud_gbm.ipynb, training/fraud_model_selection.ipynb and later the pipeline's fraud aggregator,
so training and inference encode claims identically.
"""

import numpy as np
import pandas as pd

DAYS = {"none": 0, "1 to 7": 4, "8 to 15": 11.5, "15 to 30": 22.5, "more than 30": 45}
PAST_CLAIMS = {"none": 0, "1": 1, "2 to 4": 3, "more than 4": 5}
VEHICLE_AGE = {"new": 0, "2 years": 2, "3 years": 3, "4 years": 4, "5 years": 5, "6 years": 6, "7 years": 7, "more than 7": 8}
SUPPLEMENTS = {"none": 0, "1 to 2": 1.5, "3 to 5": 4, "more than 5": 6}
ADDRESS_CHANGE = {"under 6 months": 0.25, "1 year": 1, "2 to 3 years": 2.5, "4 to 8 years": 6, "no change": 10}
VEHICLE_PRICE = {"less than 20000": 15000, "20000 to 29000": 24500, "30000 to 39000": 34500,
                 "40000 to 59000": 49500, "60000 to 69000": 64500, "more than 69000": 75000}
NUM_CARS = {"1 vehicle": 1, "2 vehicles": 2, "3 to 4": 3.5, "5 to 8": 6.5, "more than 8": 9}
BASE_POLICY_LEVELS = ["Liability", "Collision", "All Perils"]
CATEGORICAL = ["Make", "MaritalStatus", "PolicyType", "VehicleCategory", "Month", "DayOfWeek", "MonthClaimed", "DayOfWeekClaimed"]


def encode(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["days_policy_accident"] = df.Days_Policy_Accident.map(DAYS)
    X["days_policy_claim"] = df.Days_Policy_Claim.map(DAYS)
    X["base_policy"] = pd.Categorical(df.BasePolicy, categories=BASE_POLICY_LEVELS)
    X["deductible"] = df.Deductible.astype(float)
    X["past_claims"] = df.PastNumberOfClaims.map(PAST_CLAIMS)
    X["police_report"] = (df.PoliceReportFiled == "Yes").astype(float)
    X["witness"] = (df.WitnessPresent == "Yes").astype(float)
    X["fault_policyholder"] = (df.Fault == "Policy Holder").astype(float)
    X["accident_urban"] = (df.AccidentArea == "Urban").astype(float)
    X["vehicle_age_years"] = df.AgeOfVehicle.map(VEHICLE_AGE)
    X["address_change_years"] = df.AddressChange_Claim.map(ADDRESS_CHANGE)
    X["supplements"] = df.NumberOfSuppliments.map(SUPPLEMENTS)
    # full-model-only features
    X["age"] = df.Age.replace(0, np.nan).astype(float)
    X["vehicle_price"] = df.VehiclePrice.map(VEHICLE_PRICE)
    X["num_cars"] = df.NumberOfCars.map(NUM_CARS)
    X["driver_rating"] = df.DriverRating.astype(float)
    X["agent_external"] = (df.AgentType == "External").astype(float)
    X["male"] = (df.Sex == "Male").astype(float)
    X["week_of_month"] = df.WeekOfMonth.astype(float)
    X["week_of_month_claimed"] = df.WeekOfMonthClaimed.astype(float)
    for c in CATEGORICAL:
        X[c] = df[c].astype("category")
    return X


# Features our synthetic claims can carry (the case generator fills them; real claim forms would too).
BRIDGE_FEATURES = ["days_policy_accident", "days_policy_claim", "base_policy", "deductible", "past_claims",
                   "police_report", "witness", "fault_policyholder", "accident_urban", "vehicle_age_years",
                   "address_change_years", "supplements"]

ID_COLUMNS = ["PolicyNumber", "RepNumber", "Year", "FraudFound_P"]


def full_features(X: pd.DataFrame) -> list[str]:
    return list(X.columns)
