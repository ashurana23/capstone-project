# Airtel Care and Retention Desk — Capstone Project

A churn model and care assistant built on synthetic data.

## How to run

Use Python 3.12 or newer, and run these from the main folder, in this order:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
python build_db.py
python run_queries.py
python part_b_reconcile.py
```

## Part A answers

### A-1

There are 3 findings that would distort and confuse the model if left alone:

1. 30 exact_duplicate_rows and 20 key_duplicate_rows_after_exact count the same customers twice, which can put the same person both in training and testing data.
2. contract_distinct_raw has 13 different text versions instead of 3 valid contract types, which can trick the model to think them as separate contract types.
3. Some numbers are beyond the valid limits: 6 tenures are out of range, 8 monthly charges are not positive, and some have missing numbers like there are 90 missing tenure_months with 60 missing monthly_charges_inr. The impossible values would distort the averages that the model learns from and the rows with missing values would either cause errors or have to be dropped.

### A-2

For monthly_charges_inr, I choose the within plan median(plan_median), which has an average error of INR 50.25 per subscriber because choosing the overall median or overall mean will add INR 136.90 and INR 144.13 respectively also the price of cheap plans and expensive have too much difference. There is one scenario in which the rejected global_median is better, if the company launches the new plan and the there will be any missing entry in the bill for the first 1 or 2 customers then we cannot calculate the plan_median.

## Part B answers

### B-1

In outputs/engine_comparison.csv, on our small tables (2,388 subscribers and 14,328 usage rows), q07_top_per_city took 0.0029 sec in pandas, 0.003 sec in DuckDB, and 0.0067 sec in SQLite, while q08_usage_trend took 0.0086 sec in DuckDB, 0.0244 sec in SQLite, and 0.118 sec in pandas. Because our dataset is tiny, those timings do not show how the engines behave at full scale—for a nightly job on 100 million rows, I would choose DuckDB. Pandas has to load the whole table into RAM and slowed down even at 14k rows (0.118 s) on grouped rolling windows, and SQLite reads row-by-row for app transactions rather than giant analytical scans, whereas DuckDB scans columns in fast batches and can spill to disk when RAM is full (though choosing DuckDB adds an extra analytics engine alongside our SQLite app database and is not built for live row-by-row writes). In q05_set_operations, UNION ALL gave 1,501 rows while UNION gave 1,261 rows because 240 subscribers (n_intersect) raised both a billing and a router ticket and UNION ALL counts them twice (1,261 + 240 = 1,501). Use UNION when you want unique customers with no duplicates, and use UNION ALL when duplicates are separate valid records or when you already know the sets do not overlap and want to skip the extra deduplication step.

### B-2

1. fk_unknown_plan: Prevents assigning a subscriber to a non-existent plan (P99); without it, inner joins like q02_plan_summary and q09_features would silently drop that subscriber from churn scoring and reporting.

2. pk_duplicate: Prevents adding two rows with the same subscriber_id (S0001); without it, joins would double-count that customer's tickets and revenue and leak them across train and test splits.

3. unique_phone: Prevents two subscriber accounts from sharing the same phone number; without it, support agents and SMS/porting systems would not know which account owns the number, risking misrouted calls or messages.

4. not_null_name: Prevents saving a customer with a missing name; without it, name filters like q01_filter silently skip the row and care-desk screens show blank customer names.

5. fk_unknown_subscriber: Prevents creating a ticket for a subscriber who does not exist (S9999); without it, orphan tickets inflate overall ticket counts while disappearing from customer-level feature tables like q09_features.