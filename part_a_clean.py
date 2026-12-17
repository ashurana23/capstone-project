import hashlib
import json
import os
import random
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all, remove_duplicates
from schema_check import count_violations

MISSING = ["", "NA", "null", "None"]


def is_missing(column):
    return column.str.strip().isin(MISSING)


def audit(raw, plans):
    tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")
    dates = pd.to_datetime(raw["signup_date"], errors="coerce")
    plan = raw["plan_id"].str.strip()

    no_exact = raw.drop_duplicates()
    good_rows = tenure.between(1, 72) & (charges > 0)

    checks = [
        ("rows", len(raw)),                              
        ("exact_duplicate_rows", raw.duplicated().sum()),
        ("key_duplicate_rows_after_exact", no_exact["subscriber_id"].duplicated().sum()), 
        ("missing_tenure_months", is_missing(raw["tenure_months"]).sum()),
        ("missing_monthly_charges_inr", is_missing(raw["monthly_charges_inr"]).sum()),           
        ("missing_support_calls_30d", is_missing(raw["support_calls_30d"]).sum()),
        ("missing_plan_id", is_missing(raw["plan_id"]).sum()),
        ("contract_distinct_raw", raw["contract"].nunique()),
        ("city_distinct_raw", raw["city"].nunique()),                             # 6
        ("tenure_out_of_range", (tenure.notna() & ~tenure.between(1, 72)).sum()),  # 7: lowest and highest allowed
        ("monthly_charges_not_positive", (charges <= 0).sum()),                # 8
        ("billing_total_mismatch", (good_rows & (total != tenure * charges)).sum()),
        ("unparseable_signup_date", dates.isna().sum()),
        ("unknown_plan_id", (~is_missing(plan) & ~plan.isin(plans["plan_id"])).sum()),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


def tidy_text(raw):
    df = raw.copy()
    for column in df.columns:
        df[column] = df[column].str.strip().str.replace(r"\s+", " ", regex=True)
        
        if column != "cancellation_reason":                                      
            df[column] = df[column].mask(df[column].isin(MISSING))

    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]  
    df["contract"] = (df["contract"].str.lower()
                      .str.replace(" ", "-")
                      .replace("mnth-to-month", "month-to-month"))           
    df["city"] = df["city"].str.title()                              
    return df


def drop_duplicates(df):
    no_exact = df.drop_duplicates(keep="first")
    unique = (no_exact.sort_values("last_updated", kind="stable")
              .drop_duplicates("subscriber_id", keep="last")       
              .sort_index())
    exact_dropped = len(df) - len(no_exact)
    stale_dropped = len(no_exact) - len(unique)
    return unique, exact_dropped, stale_dropped


def reject_bad_plans(df, plans):
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(plans["plan_id"])     
    rejected = pd.concat([
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[missing, "subscriber_id"],
                      "reason": "missing_plan_id"}),
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[unknown, "subscriber_id"],
                      "reason": "unknown_plan_id"}),                         
    ])
    good = df[~(missing | unknown)].copy()
    return good, rejected



NUMBER_COLUMNS = ["tenure_months", "monthly_charges_inr", "support_calls_30d",
                  "total_billed_inr", "retention_offer_declined", "churned"]

COLUMNS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
           "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
           "cancellation_reason", "retention_offer_declined", "churned",
           "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed",
           "billing_mismatch", "signup_date_invalid"]


def fix_numbers(df):
    df = df.copy()
    for column in NUMBER_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["tenure_months"] = df["tenure_months"].where(df["tenure_months"].between(1, 72))    
    df["monthly_charges_inr"] = df["monthly_charges_inr"].where(df["monthly_charges_inr"] > 0)  

    
    for column in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[column + "_imputed"] = df[column].isna()
    for column in ["tenure_months", "support_calls_30d"]:
        df[column] = df[column].fillna(df[column].median())                  
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")  
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)     
    return df


def finish_table(df):
    df = df.copy()
    dates = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = dates.isna()
    df["signup_date"] = dates.dt.strftime("%Y-%m-%d").fillna("")

    
    real = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    expected = df["tenure_months"] * df["monthly_charges_inr"]                             
    df["billing_mismatch"] = real & (df["total_billed_inr"] != expected)

    
    for column in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[column] = df[column].astype(int)
    return df.sort_values("subscriber_id").reset_index(drop=True)[COLUMNS]        




def clean_subscribers(raw, plans):
    """One full cleaning run. Returns the results and the file's fingerprint."""
    unique, exact_dropped, stale_dropped = drop_duplicates(tidy_text(raw))
    good, rejected = reject_bad_plans(unique, plans)
    clean = finish_table(fix_numbers(good))
    clean.to_csv("data/clean/subscribers.csv", index=False)
    with open("data/clean/subscribers.csv", "rb") as f:
        fingerprint = hashlib.sha256(f.read()).hexdigest()
    return clean, rejected, exact_dropped, stale_dropped, fingerprint


def drop_orphans(table, clean, entity, record_ids):
    orphan = ~table["subscriber_id"].isin(clean["subscriber_id"])                  
    rejected = pd.DataFrame({"entity": entity, "record_id": record_ids[orphan],
                             "reason": "orphan_subscriber"})
    return table[~orphan].copy(), rejected


def imputation_experiment(clean):
    known = clean[~clean["monthly_charges_inr_imputed"]].reset_index(drop=True)
    chosen = random.Random(7).sample(range(len(known)), 200)     # 1: the brief's seed is 7, and we hide 200 rows
    hidden = known.loc[chosen]
    rest = known.drop(index=chosen)

    charges = rest["monthly_charges_inr"]
    plan_medians = rest.groupby("plan_id")["monthly_charges_inr"].median()

    guesses = {
        "global_mean": charges.mean(),                              
        "global_median": charges.median(),                             
        "plan_median": hidden["plan_id"].map(plan_medians),
    }

    results = []
    for strategy, guess in guesses.items():
        error = (hidden["monthly_charges_inr"] - guess).abs().mean()               
        results.append((strategy, round(error, 2)))
    return pd.DataFrame(results, columns=["strategy", "mae_inr"])



if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv("data/plans.csv")
    audit(raw, plans).to_csv("outputs/audit_report.csv", index=False)

    clean, rejected_subs, exact_dropped, stale_dropped, hash1 = clean_subscribers(raw, plans)
    hash2 = clean_subscribers(raw, plans)[-1]

    
    rows, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    tickets = pd.DataFrame(remove_duplicates(rows))                    
    tickets, rejected_tickets = drop_orphans(tickets, clean, "ticket", tickets["ticket_id"])
    tickets["created_at"] = pd.to_datetime(tickets["created_at"])
    tickets = tickets.sort_values("ticket_id")                               
    tickets.to_csv("data/clean/tickets.csv", index=False)

    
    usage = pd.read_csv("data/monthly_usage.csv")
    usage, rejected_usage = drop_orphans(usage, clean, "monthly_usage",
    usage["subscriber_id"] + "|" + usage["month"]) 
    usage.to_csv("data/clean/monthly_usage.csv", index=False)

    
    all_rejected = pd.concat([rejected_subs, rejected_tickets, rejected_usage])
    all_rejected.to_csv("outputs/rejected_rows.csv", index=False)

    
    clean_text = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    violations = (count_violations(raw.to_dict("records"), "raw")
                  + count_violations(clean_text.to_dict("records"), "clean"))            
    pd.DataFrame(violations, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False)

    log = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected_subs),
        "imputed_tenure_months": int(clean["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean["signup_date_invalid"].sum()),
        "subscribers_out": len(clean),
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
        "sha256_run1": hash1,
        "sha256_run2": hash2,
    }
    with open("outputs/clean_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print(json.dumps(log, indent=2))
    experiment = imputation_experiment(clean)
    experiment.to_csv("outputs/imputation_experiment.csv", index=False)
    print(experiment)