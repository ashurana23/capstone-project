import os
import sqlite3

import pandas as pd

DB = "data/care.db"
TABLES = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")        
    return con


def load_tables(con):
    plans = pd.read_csv("data/plans.csv")
    agents = pd.read_csv("data/agents.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    subscribers = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})

   
    subscribers["autopay"] = subscribers["autopay"].map({"Yes": 1, "No": 0})
    bookkeeping = [c for c in subscribers.columns if c.endswith("_imputed")]
    bookkeeping += ["billing_mismatch", "signup_date_invalid"]
    subscribers = subscribers.drop(columns=bookkeeping)

    plans.to_sql("plans", con, if_exists="append", index=False)
    agents.to_sql("agents", con, if_exists="append", index=False)
    subscribers.to_sql("subscribers", con, if_exists="append", index=False)
    tickets.to_sql("tickets", con, if_exists="append", index=False)
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)  
    con.commit()


SUBSCRIBER = {"subscriber_id": "S9001", "name": "Test User", "phone": "9999900001", "city": "Delhi",
              "plan_id": "P01", "contract": "one-year", "tenure_months": 12,
              "monthly_charges_inr": 299, "autopay": 1,
              "retention_offer_declined": 0, "churned": 0}

TICKET = {"ticket_id": "T9001", "subscriber_id": "S9999", "created_at": "2026-10-01 10:00:00",
          "category": "billing", "channel": "app", "priority": "Low", "city": "Delhi",
          "agent_id": "A01", "text": "Test ticket"}


def insert(con, table, row):
    columns = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    con.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", list(row.values()))


def test_constraints(con):
    used_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]

    bad_inserts = [
        ("fk_unknown_plan", "subscribers", {**SUBSCRIBER, "plan_id": "P99"}),       
        ("pk_duplicate", "subscribers", {**SUBSCRIBER, "subscriber_id": "S0001"}),    
        ("unique_phone", "subscribers", {**SUBSCRIBER, "phone": used_phone}),              
        ("not_null_name", "subscribers", {**SUBSCRIBER, "name": None}),              
        ("fk_unknown_subscriber", "tickets", TICKET),
    ]
    results = []
    for test, table, row in bad_inserts:
        try:
            insert(con, table, row)
            results.append((test, "false", ""))
        except sqlite3.IntegrityError as error:
            results.append((test, "true", str(error)))
        con.rollback()                                                                   

    insert(con, "subscribers", SUBSCRIBER)
    country, calls = con.execute("SELECT country, support_calls_30d FROM subscribers "
                                 "WHERE subscriber_id = 'S9001'").fetchone()
    results.append(("defaults", "false", f"country={country};support_calls_30d={calls}"))
    con.rollback()
    return pd.DataFrame(results, columns=["test", "raised", "message"])




if __name__ == "__main__":
    if os.path.exists(DB):
        os.remove(DB)
    con = connect()
    with open("schema.sql") as f:
        con.executescript(f.read())
    load_tables(con)


    tests = test_constraints(con)
    tests.to_csv("outputs/constraint_tests.csv", index=False)
    print(tests.to_string())
    counts = [(table, con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
              for table in TABLES]
    pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)
    print(counts)
    con.close()

    