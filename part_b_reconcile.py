# SQLite rounds an exact half away from zero, but pandas rounds it to the even digit,
# so the two engines can differ by exactly 0.01. We allow 0.01 plus a tiny 1e-9.
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

con = sqlite3.connect("data/care.db")
con.execute("PRAGMA foreign_keys = ON")

# DuckDB finds these tables by their variable names, so keep the names exactly as they are
subscribers = pd.read_sql_query("SELECT * FROM subscribers", con)
plans = pd.read_sql_query("SELECT * FROM plans", con)
tickets = pd.read_sql_query("SELECT * FROM tickets", con)
monthly_usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)

text = open("queries.sql", encoding="utf-8").read()
parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
QUERIES = {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def run_sql(name):
    return pd.read_sql_query(QUERIES[name], con)


def pandas_q02():
    df = subscribers.merge(plans, on="plan_id")
    out = df.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                    avg_charges_inr=("monthly_charges_inr", "mean"),     
                                    churn_rate_pct=("churned", "mean")).reset_index()
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = (out["churn_rate_pct"] * 100).round(2)                       
    return out


def pandas_q03():
    counts = subscribers.groupby("plan_id").size().rename("subscribers")
    out = plans[["plan_id", "plan_name"]].merge(counts, on="plan_id", how="left")         
    out["subscribers"] = out["subscribers"].fillna(0).astype(int)
    return out.sort_values("plan_id").reset_index(drop=True)


def pandas_q05():
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router),
                          "n_union": len(billing | router),
                          "n_intersect": len(billing & router),                         
                          "n_billing_only": len(billing - router)}])


def pandas_q07():
    df = subscribers.sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                                 ascending=[True, False, True]).copy()
    by_city = df.groupby("city")["monthly_charges_inr"]
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = by_city.rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = by_city.rank(method="dense", ascending=False).astype(int)            
    df["city_avg_charges_inr"] = by_city.transform("mean").round(2)
    df = df[df["row_num"] <= 3]
    return df[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk",
               "dense_rnk", "city_avg_charges_inr"]].reset_index(drop=True)


def pandas_q08():
    df = monthly_usage.sort_values(["subscriber_id", "month"]).copy()
    grouped = df.groupby("subscriber_id")["data_gb"]
    df["usage_sep_gb"] = grouped.shift(1)                                              
    df["usage_3m_avg_gb"] = grouped.transform(lambda s: s.rolling(3, min_periods=1).mean()).round(2) 
    df["usage_change_pct"] = (100 * (df["data_gb"] - df["usage_sep_gb"]) / df["usage_sep_gb"]).round(2)
    df = df[df["month"] == "2026-10"].rename(columns={"data_gb": "usage_oct_gb"})
    return df[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct",
               "usage_3m_avg_gb"]].reset_index(drop=True)


def duckdb_q07():
    return duckdb.sql(QUERIES["q07_top_per_city"]).df()


def same(a, b):
    if a.shape != b.shape:
        return False
    for column in a.columns:
        x, y = a[column], b[column]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.allclose(x.astype(float), y.astype(float),
                               atol=0.01 + 1e-9, rtol=0, equal_nan=True):
                return False
        elif not (x.astype(str).values == y.astype(str).values).all():
            return False
    return True


def timed(function):
    start = time.perf_counter()
    function()
    return time.perf_counter() - start


if __name__ == "__main__":
    checks = [("q02_plan_summary", "pandas", pandas_q02),
              ("q03_plan_leftjoin", "pandas", pandas_q03),
              ("q05_set_operations", "pandas", pandas_q05),
              ("q07_top_per_city", "pandas", pandas_q07),
              ("q08_usage_trend", "pandas", pandas_q08),
              ("q07_top_per_city", "duckdb", duckdb_q07)]
    rows = []
    for name, engine, function in checks:
        sql_result = run_sql(name)
        other = function()
        rows.append((name, engine, len(sql_result), len(other), same(sql_result, other)))
    report = pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"])
    report.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
    print(report)

    unpaged = QUERIES["q01_filter"].split("LIMIT")[0]                                       
    with open("outputs/q01_unpaged_rows.txt", "w") as f:
        f.write(f"{len(pd.read_sql_query(unpaged, con))}\n")

    timings = []
    for name, pandas_function in [("q07_top_per_city", pandas_q07), ("q08_usage_trend", pandas_q08)]:
        for engine, function in [("sqlite", lambda: run_sql(name)),
                                 ("pandas", pandas_function),
                                 ("duckdb", lambda: duckdb.sql(QUERIES[name]).df())]:
            timings.append((engine, name, round(timed(function), 4)))
    pd.DataFrame(timings, columns=["engine", "query", "seconds"]).to_csv(
        "outputs/engine_comparison.csv", index=False)

    shutil.copy("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")