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
python part_c_stats.py
pytest -q tests/test_charts.py > outputs/pytest_charts.txt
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

## Part C answers
### C-1
T1 (One-sample t-test):

H0: The true average ticket resolution time is 24 hours.
H1: The true average ticket resolution time is not 24 hours.
Why this test: We are comparing one group's average (3,492 closed tickets) against a single target number (24 hours), not comparing two groups or counting categories.
Decision (reject_H0, t = 7.30, p = 3.44e-13): Tickets actually average 26.07 hours, so the care desk is missing its 24-hour promise and the gap is real, not luck.

T2 (Two-sample t-test):

H0: Weekday tickets and weekend tickets take the same average time to close.
H1: Weekday tickets and weekend tickets have different average resolution times.
Why this test: We are comparing the averages of two separate, unrelated groups (weekday tickets vs. weekend tickets), not the same people tested twice and not 3+ groups.
Decision (fail_to_reject_H0, t = -1.34, p = 0.180): We have no strong proof that weekend tickets are slower or faster than weekday tickets—any small gap looks like normal randomness.

T3 (Paired t-test):

H0: Training made zero average difference to each agent's resolution time (before - after = 0).
H1: Training changed each agent's average resolution time.
Why this test: We measured the exact same 30 agents twice (before and after training), so each agent's before and after numbers come as a linked pair.
Decision (reject_H0, t = 4.82, p = 4.19e-05): The training worked—the same agents solved tickets noticeably faster afterward.

T4 (One-way ANOVA):

H0: Bengaluru, Delhi, Hyderabad, and Mumbai all have the same average resolution time.
H1: At least one of those four metro cities has a different average resolution time.
Why this test: We are comparing averages across four groups at once; running lots of separate two-city tests would increase false alarms, while ANOVA checks all four together.
Decision (reject_H0, F = 12.38, p = 4.96e-08): Wait times truly differ across cities—for instance, Hyderabad averages 30.12 hours while Bengaluru averages 23.55 hours.

T5 (Chi-square test of independence):

H0: Which channel customers use (app, call, store) does not depend on which metro city they live in.
H1: Channel choice depends on the metro city.
Why this test: Both city and channel are categories rather than numbers like hours, so we must test a count table of tickets instead of comparing averages.
Decision (reject_H0, chi2 = 42.39, p = 1.54e-07): Customers in different cities prefer different support channels, so staffing across app, call, and store teams should be tailored by city.


### C-2
From outputs/error_rates.csv, when the true average really is 24 hours, the Type I error rate (false alarm rate—saying the team broke the 24-hour promise when they actually met it) is 0.0685 (6.85%) at sample size 40 and 0.0555 (5.55%) at sample size 160. When the true average slips to 28 hours, power (the chance of catching that real slowdown) is only 0.26 (26%) at 40 tickets—meaning we miss a real 4-hour delay 74% of the time—versus 0.8915 (89.15%) at 160 tickets. Moving from 40 to 160 tickets per study gives us reliable detection power, at the cost of checking 120 extra tickets (4x the review effort) each time we run the study.

### C-3
chart_city_bar:
Audience: City care managers and regional operations leads.
Message: Hyderabad has the slowest average ticket resolution at 30.1 hours, while Bengaluru is fastest at 23.5 hours.
Why this chart fits: A bar chart starting at 0 lets managers compare city averages side by side accurately without visual distortion.
chart_resolution_hist:
Audience: Care desk supervisors and quality analysts.
Message: Most tickets close fast with a median of 21.9 hours, but a long tail of very slow tickets pulls the mean up to 26.1 hours.
Why this chart fits: A histogram shows the full spread and skew of ticket times, exposing the slow right tail that a single average hides.
chart_corr_heatmap:
Audience: Analytics and churn-modeling team.
Message: retention_offer_declined has the strongest linear correlation with churned at r = 0.82.
Why this chart fits: A color-coded heatmap puts every feature-pair correlation in one view so strong predictors—and suspicious data leaks—stand out immediately.

### C-4
From outputs/outliers.csv, I would choose the iqr rule with multiplier 1.5, which sends 160 slow tickets for manual review. A looser rule (iqr 1.0) would send 254 tickets (94 extra tickets), wasting supervisor time on borderline delays that are fairly normal. A stricter rule (iqr 3.0 with 34 tickets, or zscore 3 with 64 tickets) cuts the workload, but would miss 126 (or 96) genuinely slow tickets—especially because our right-skewed wait times stretch the standard deviation and hide slow tickets from zscore.    