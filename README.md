Airtel Care and Retention Desk — Capstone Project

A Churn model and care assistant built on synthetic data.

#How to Run 

Use Python 3.12 or newer, and run these from the main folder, in this order:

```bash 
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
```

Part A Answers

### A-1

    3 findings that would distort the model if left alone:

    1. 30 exact_duplicate_rows and 20 key_duplicate_rows_after_exact count the same customers twice, which can put the same person both in training and testing data.
    2. contract_distinct_raw has 13 different text versions instead of 3 legit contract types, which can trick the model to think them as separate contract types.
    3. Some numbers are beyond the legit limit like 6 tenure are out of range 8 monthly_charges are not positive and some have missing numbers like there are 90  missing tenure_months with 60 missing monthly_charges_inr.


###


### A-2 

    For monthly_charges_inr, I choose the within plan median(plan_median), which has an average error of INR 50.25 per subscriber because choosing the overall median or overall mean will add INR 136.90 and INR 144.13 respectively also the price of cheap plans and expensive have too much difference. There is one scenrio in which the rejected global_median is better, if the company launches the new plan and the there will be any missing entry in the bill for the first 1 or 2 customers then we cannot calculate the plan_median