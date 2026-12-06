from __future__ import annotations
import sys
from pathlib import Path
import sqlite3
import pandas as pd
import streamlit as st
import altair as alt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.config import DB_PATH, MODELS_DIR
from src.model_registry import read_current

st.set_page_config(page_title="Анализ риска страхового мошенничества", layout="wide")
st.title("Система анализа риска страхового мошенничества")
st.caption("Учебный прототип поддержки приоритетной ручной проверки. Оценка модели не подтверждает факт мошенничества.")

if not DB_PATH.exists():
    st.info("Пока нет обработанных порций. Сначала выполните process_batch.py для файлов data/incoming.")
    st.stop()

con = sqlite3.connect(DB_PATH)
metrics = pd.read_sql_query("SELECT batch, metric, value FROM metrics_history", con)
runs = pd.read_sql_query("SELECT * FROM runs ORDER BY run_id DESC", con)
batches = sorted(metrics["batch"].unique()) if not metrics.empty else []
if not batches:
    st.info("История показателей пока пуста.")
    st.stop()
selected = st.selectbox("Выберите порцию", batches, index=len(batches)-1)
cur = metrics[metrics.batch == selected].set_index("metric")["value"].to_dict()
prev_batch = batches[batches.index(selected)-1] if batches.index(selected) > 0 else None
prev = metrics[metrics.batch == prev_batch].set_index("metric")["value"].to_dict() if prev_batch else {}

cards = st.columns(4)
cards[0].metric("Новых заявлений", f"{int(cur.get('applications', 0)):,}")
cards[1].metric("Средний прогноз риска", f"{cur.get('mean_predicted_risk', 0):.1%}",
                f"{(cur.get('mean_predicted_risk',0)-prev.get('mean_predicted_risk',0))*100:+.1f} п.п." if prev else None)
cards[2].metric("Ожидаемое число мошенничеств", f"{cur.get('expected_fraud_count', 0):.1f}")
cards[3].metric("Очередь ручной проверки", f"{int(cur.get('review_queue_count', 0))} ({cur.get('review_queue_share', 0):.0%})")

alerts = []
if cur.get("retraining_signal", 0) >= 1:
    alerts.append("Сработал сигнал к рассмотрению переобучения модели.")
if cur.get("roc_auc") is not None and cur.get("roc_auc", 1) < 0.80:
    alerts.append(f"ROC-AUC ниже 0,80: {cur.get('roc_auc'):.3f}.")
for key in ["psi_age", "psi_deductible", "psi_fault", "psi_basepolicy"]:
    if cur.get(key) is not None and cur.get(key, 0) > 0.25:
        alerts.append(f"{key}: PSI = {cur[key]:.3f}, требуется проверка дрейфа.")
if alerts:
    for alert in alerts:
        st.warning(alert)
else:
    st.success("Критических сигналов по заданным правилам не обнаружено.")

st.subheader("Динамика показателей по порциям")
pivot = metrics.pivot(index="batch", columns="metric", values="value").reindex(batches).reset_index()
show_cols = [c for c in ["mean_predicted_risk", "actual_fraud_rate", "roc_auc", "average_precision"] if c in pivot.columns]
if show_cols:
    chart_df = pivot.melt(id_vars="batch", value_vars=show_cols, var_name="Показатель", value_name="Значение")
    chart = alt.Chart(chart_df).mark_line(point=True).encode(
        x=alt.X("batch:N", title="Порция"), y=alt.Y("Значение:Q", title="Значение"),
        color=alt.Color("Показатель:N"), tooltip=["batch", "Показатель", "Значение"]
    ).properties(height=300)
    st.altair_chart(chart, use_container_width=True)

st.subheader("Изменение распределений (PSI)")
psi_cols = [c for c in ["psi_age", "psi_deductible", "psi_fault", "psi_basepolicy"] if c in pivot.columns]
if psi_cols:
    psi_df = pivot.melt(id_vars="batch", value_vars=psi_cols, var_name="Признак", value_name="PSI")
    psi_chart = alt.Chart(psi_df).mark_line(point=True).encode(
        x=alt.X("batch:N", title="Порция"), y=alt.Y("PSI:Q", title="PSI"), color="Признак:N",
        tooltip=["batch", "Признак", "PSI"]
    ).properties(height=250)
    st.altair_chart(psi_chart + alt.Chart(pd.DataFrame({"limit":[0.25]})).mark_rule(strokeDash=[5,5], color="red").encode(y="limit:Q"), use_container_width=True)

st.subheader("Заявления с наибольшей оценкой риска")
pred = pd.read_sql_query(
    "SELECT policy_number AS PolicyNumber, probability, risk_rank, review_priority, model_version FROM predictions WHERE batch=? ORDER BY risk_rank LIMIT 20",
    con, params=(selected,)
)
if not pred.empty:
    pred["review_priority"] = pred["review_priority"].map({1:"Приоритетная проверка",0:"Обычная очередь"})
    st.dataframe(pred, use_container_width=True, hide_index=True)

st.subheader("История запусков")
st.dataframe(runs[runs.batch == selected], use_container_width=True, hide_index=True)
con.close()
