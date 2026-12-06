from __future__ import annotations
from typing import Literal
from functools import lru_cache
from pathlib import Path
import time
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict, field_validator
from .config import ROOT, DB_PATH, TARGET, EXCLUDED_COLUMNS, THRESHOLD
from .model_registry import load_active_model
from .storage import connect

app = FastAPI(title="Insurance Fraud Risk API", version="1.0.0",
              description="API оценки риска мошенничества в страховых заявлениях")


class InsuranceClaim(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    policy_number: int = Field(alias="PolicyNumber", ge=1)
    month: str = Field(alias="Month", min_length=3, max_length=3)
    week_of_month: int = Field(alias="WeekOfMonth", ge=1, le=5)
    day_of_week: str = Field(alias="DayOfWeek", min_length=3)
    make: str = Field(alias="Make", min_length=1)
    accident_area: Literal["Urban", "Rural"] = Field(alias="AccidentArea")
    day_of_week_claimed: str = Field(alias="DayOfWeekClaimed", min_length=1)
    month_claimed: str = Field(alias="MonthClaimed", min_length=1)
    week_of_month_claimed: int = Field(alias="WeekOfMonthClaimed", ge=1, le=5)
    sex: Literal["Female", "Male"] = Field(alias="Sex")
    marital_status: str = Field(alias="MaritalStatus", min_length=1)
    age: int = Field(alias="Age", ge=0, le=100)
    fault: Literal["Policy Holder", "Third Party"] = Field(alias="Fault")
    policy_type: str = Field(alias="PolicyType", min_length=1)
    vehicle_category: str = Field(alias="VehicleCategory", min_length=1)
    vehicle_price: str = Field(alias="VehiclePrice", min_length=1)
    deductible: int = Field(alias="Deductible", ge=0)
    driver_rating: int = Field(alias="DriverRating", ge=1, le=4)
    days_policy_accident: str = Field(alias="Days_Policy_Accident", min_length=1)
    days_policy_claim: str = Field(alias="Days_Policy_Claim", min_length=1)
    past_number_of_claims: str = Field(alias="PastNumberOfClaims", min_length=1)
    age_of_vehicle: str = Field(alias="AgeOfVehicle", min_length=1)
    age_of_policy_holder: str = Field(alias="AgeOfPolicyHolder", min_length=1)
    police_report_filed: Literal["No", "Yes"] = Field(alias="PoliceReportFiled")
    witness_present: Literal["No", "Yes"] = Field(alias="WitnessPresent")
    agent_type: Literal["External", "Internal"] = Field(alias="AgentType")
    number_of_suppliments: str = Field(alias="NumberOfSuppliments", min_length=1)
    address_change_claim: str = Field(alias="AddressChange_Claim", min_length=1)
    number_of_cars: str = Field(alias="NumberOfCars", min_length=1)
    year: int = Field(alias="Year", ge=1990, le=2100)
    base_policy: Literal["Liability", "Collision", "All Perils"] = Field(alias="BasePolicy")

    @field_validator("month")
    @classmethod
    def valid_month(cls, value):
        if value not in "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split():
            raise ValueError("Month должен быть одним из Jan–Dec")
        return value


@lru_cache(maxsize=1)
def get_active():
    return load_active_model(ROOT / "models")


@app.get("/health")
def health():
    _, info = get_active()
    return {"status": "ok", "model_version": info["version"]}


@app.post("/predict")
def predict(claim: InsuranceClaim):
    model, info = get_active()
    row = pd.DataFrame([claim.model_dump(by_alias=True)])
    row = row.drop(columns=["PolicyNumber"])
    probability = float(model.predict_proba(row)[:, 1][0])
    return {
        "PolicyNumber": claim.policy_number,
        "fraud_risk_score": round(probability, 6),
        "experimental_threshold_flag": bool(probability >= THRESHOLD),
        "model_version": info["version"],
        "decision_note": "Оценка риска предназначена для поддержки ручной проверки; не является подтверждением мошенничества."
    }


@app.get("/metrics")
def metrics():
    con = connect(DB_PATH)
    row = con.execute("SELECT batch FROM metrics_history ORDER BY batch DESC LIMIT 1").fetchone()
    if not row:
        con.close()
        return {"status": "no_data", "metrics": {}}
    batch = row[0]
    values = con.execute("SELECT metric, value FROM metrics_history WHERE batch=?", (batch,)).fetchall()
    con.close()
    return {"status": "ok", "batch": batch, "metrics": {k: v for k, v in values}}
