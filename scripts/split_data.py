from pathlib import Path
import pandas as pd
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]

import pandas as pd
import numpy as np

df = pd.read_csv(
    PROJECT / "data/raw/Dataset.csv"
)

# Фиксируем порядок месяцев
months = {
    "Jan": 1, "Feb": 2, "Mar": 3,
    "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9,
    "Oct": 10, "Nov": 11, "Dec": 12
}

# Временный технический столбец
df["_month_order"] = df["Month"].map(months)

# Сортируем в приближённом хронологическом порядке
df = df.sort_values(
    by=[
        "Year",
        "_month_order",
        "WeekOfMonth",
        "PolicyNumber"
    ]
).drop(columns=["_month_order"])

df = df.reset_index(drop=True)

# 60% исходных данных
n_initial = int(len(df) * 0.6)

initial = df.iloc[:n_initial].copy()
remaining = df.iloc[n_initial:].copy()

# Делим оставшиеся данные на 4 порции
batches = np.array_split(remaining, 4)

# Сохраняем исходную часть
initial.to_csv(
    PROJECT / "data/initial/initial.csv",
    index=False
)

# Сохраняем порции
for i, batch in enumerate(batches, start=1):
    batch.to_csv(
        PROJECT / f"data/incoming/batch_{i:02d}.csv",
        index=False
    )

print("Всего записей:", len(df))
print("Исходная выборка:", len(initial))

for i, batch in enumerate(batches, start=1):
    print(f"Порция {i}: {len(batch)} записей")
