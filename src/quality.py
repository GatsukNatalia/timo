from __future__ import annotations
import pandas as pd
from .config import TARGET

REQUIRED_COLUMNS = [
    "Month", "WeekOfMonth", "DayOfWeek", "Make", "AccidentArea",
    "DayOfWeekClaimed", "MonthClaimed", "WeekOfMonthClaimed", "Sex",
    "MaritalStatus", "Age", "Fault", "PolicyType", "VehicleCategory",
    "VehiclePrice", "PolicyNumber", "RepNumber", "Deductible",
    "DriverRating", "Days_Policy_Accident", "Days_Policy_Claim",
    "PastNumberOfClaims", "AgeOfVehicle", "AgeOfPolicyHolder",
    "PoliceReportFiled", "WitnessPresent", "AgentType",
    "NumberOfSuppliments", "AddressChange_Claim", "NumberOfCars",
    "Year", "BasePolicy"
]
MONTHS = {m for m in "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()}
FAULTS = {"Policy Holder", "Third Party"}


def quality_checks(df: pd.DataFrame, require_label: bool = False) -> dict:
    """Return blocking checks, warnings and row-level error rate."""
    rows = len(df)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if require_label and TARGET not in df.columns:
        missing_cols.append(TARGET)
    checks = []
    affected = pd.Series(False, index=df.index)

    def add(name: str, count: int, blocking: bool, mask=None):
        checks.append({"Проверка": name, "Нарушений": int(count), "Блокирующая": bool(blocking)})
        if mask is not None and len(mask) == len(df):
            affected.loc[mask.index[mask.astype(bool)]] = True

    add("Отсутствующие обязательные столбцы", len(missing_cols), True)
    if missing_cols:
        return {
            "ok": False,
            "table": pd.DataFrame(checks),
            "warnings": ["Отсутствуют столбцы: " + ", ".join(missing_cols)],
            "error_rate": 1.0 if rows else 0.0,
            "affected_rows": rows,
        }

    empty_id = df["PolicyNumber"].isna() | (df["PolicyNumber"].astype(str).str.strip() == "")
    dup_id = df["PolicyNumber"].duplicated(keep=False)
    invalid_fault = ~df["Fault"].isin(FAULTS)
    invalid_month = ~df["Month"].isin(MONTHS)
    bad_deductible = pd.to_numeric(df["Deductible"], errors="coerce").isna() | (pd.to_numeric(df["Deductible"], errors="coerce") < 0)
    bad_age = ~pd.to_numeric(df["Age"], errors="coerce").between(16, 100)
    full_dups = df.duplicated(keep=False)

    add("Пустые номера полисов", empty_id.sum(), True, empty_id)
    add("Повторные номера полисов", dup_id.sum(), True, dup_id)
    add("Недопустимый Fault", invalid_fault.sum(), True, invalid_fault)
    add("Недопустимый Month", invalid_month.sum(), True, invalid_month)
    add("Deductible отрицателен или отсутствует", bad_deductible.sum(), True, bad_deductible)
    add("Возраст 0, отсутствует или вне 16–100", bad_age.sum(), False, bad_age)
    add("Полные дубликаты", full_dups.sum(), False, full_dups)

    if TARGET in df.columns:
        invalid_target = ~df[TARGET].isin([0, 1])
        add("Целевая метка вне 0/1", invalid_target.sum(), True, invalid_target)

    table = pd.DataFrame(checks)
    blocking_failed = bool(((table["Нарушений"] > 0) & table["Блокирующая"]).any())
    warnings = table.loc[(table["Нарушений"] > 0) & (~table["Блокирующая"]), "Проверка"].tolist()
    affected_count = int(affected.sum())
    return {
        "ok": not blocking_failed,
        "table": table,
        "warnings": warnings,
        "error_rate": affected_count / rows if rows else 0.0,
        "affected_rows": affected_count,
    }
