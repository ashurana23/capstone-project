import json

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed():
    tickets = pd.read_csv("data/clean/tickets.csv")
    return tickets[tickets["resolution_hours"].notna()].reset_index(drop=True)


def describe(hours):
    rows = [("n", len(hours)),
            ("mean", hours.mean()),
            ("median", hours.median()),
            ("std_sample", hours.std(ddof=1)),                   
            ("std_population", hours.std(ddof=0)),
            ("skew", hours.skew()),
            ("q1", hours.quantile(0.25)),
            ("q3", hours.quantile(0.75))]                           
    return pd.DataFrame(rows, columns=["metric", "value"])


def outliers(hours):
    q1, q3 = hours.quantile(0.25), hours.quantile(0.75)
    iqr = q3 - q1
    rows = [("iqr", k, int((hours > q3 + k * iqr).sum())) for k in [1.0, 1.5, 3.0]]
    z = (hours - hours.mean()) / hours.std(ddof=0)
    rows.append(("zscore", 3, int((z.abs() > 3).sum())))          
    return pd.DataFrame(rows, columns=["method", "parameter", "count"])


def city_tvd(sample, population):
    share_s = sample["city"].value_counts(normalize=True)
    share_p = population["city"].value_counts(normalize=True)
    return 0.5 * share_s.sub(share_p, fill_value=0).abs().sum()


def sampling(df):
    samples = {
        "srs": df.sample(400, random_state=7),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    true_mean = df["resolution_hours"].mean()
    rows = []
    for method, sample in samples.items():
        error = abs(sample["resolution_hours"].mean() - true_mean)
        rows.append((method, len(sample), error, city_tvd(sample, df)))
    return pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"])


def clt(hours):
    values = hours.to_numpy()
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    theoretical = values.std(ddof=0) / np.sqrt(50)
    empirical = means.std(ddof=1)
    return {"empirical_sd_of_means": float(empirical),
            "theoretical_se": float(theoretical),
            "ratio": float(empirical / theoretical),
            "skew_of_means": float(pd.Series(means).skew()),
            "skew_of_population": float(hours.skew())}


def decision(p):
    return "reject_H0" if p < 0.05 else "fail_to_reject_H0"         


def hypothesis_tests(df, agents):
    hours = df["resolution_hours"]
    rows = []

    # T1: is the mean 24 hours?
    n = len(hours)
    t1 = (hours.mean() - 24) / (hours.std(ddof=1) / np.sqrt(n))
    p1 = 2 * stats.t.sf(abs(t1), n - 1)
    rows.append(("T1", "mean resolution time equals 24 hours", t1, n - 1, p1, decision(p1)))

    # T2: weekday against weekend (Saturday = 5, Sunday = 6)
    weekend = pd.to_datetime(df["created_at"]).dt.dayofweek >= 5 
    a, b = hours[~weekend], hours[weekend]
    t2 = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    df2 = len(a) + len(b) - 2
    p2 = 2 * stats.t.sf(abs(t2), df2)
    rows.append(("T2", "weekday and weekend mean resolution time are equal", t2, df2, p2, decision(p2)))

    # T3: the same 30 agents before and after training (paired)
    d = agents["hours_before"] - agents["hours_after"]
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    p3 = 2 * stats.t.sf(abs(t3), len(d) - 1)
    rows.append(("T3", "mean before-after difference is 0", t3, len(d) - 1, p3, decision(p3)))

    # T4: four cities at once (ANOVA)
    metro = df[df["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"] for c in METROS]
    f, p4 = stats.f_oneway(*groups)
    rows.append(("T4", "mean resolution time equal in four metros", f, len(METROS) - 1, p4, decision(p4)))

    # T5: is channel mix linked to city? (counts, so chi-square)
    table = pd.crosstab(metro["city"], metro["channel"])               
    chi2, p5, dof, _ = stats.chi2_contingency(table)
    rows.append(("T5", "channel mix does not depend on city", chi2, dof, p5, decision(p5)))

    return pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value", "decision"])


def confidence_intervals(df):
    rows = []
    for city in METROS:
        x = df.loc[df["city"] == city, "resolution_hours"]
        n = len(x)
        margin = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)     
        rows.append((city, n, x.mean(), x.mean() - margin, x.mean() + margin))
    return pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"])


def error_rates(hours):
    values = hours.to_numpy()
    rows = []
    for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        population = values - values.mean() + true_mean
        rng = np.random.default_rng(11)
        critical = stats.t.ppf(0.975, size - 1)
        rejected = 0
        for _ in range(2000):
            sample = rng.choice(population, size=size, replace=True)
            t = (sample.mean() - 24) / (sample.std(ddof=1) / np.sqrt(size))  
            if abs(t) > critical:
                rejected += 1
        rows.append((true_mean, size, rejected / 2000))
    return pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"])




if __name__ == "__main__":
    df = load_closed()
    hours = df["resolution_hours"]
    agents = pd.read_csv("data/agents.csv")

    describe(hours).to_csv("outputs/descriptives.csv", index=False)
    outliers(hours).to_csv("outputs/outliers.csv", index=False)
    sampling(df).to_csv("outputs/sampling.csv", index=False)
    with open("outputs/clt.json", "w") as f:
        json.dump(clt(hours), f, indent=2)
        hypothesis_tests(df, agents).to_csv("outputs/hypothesis_tests.csv", index=False)
    confidence_intervals(df).to_csv("outputs/confidence_intervals.csv", index=False)
    error_rates(hours).to_csv("outputs/error_rates.csv", index=False)
    print("Part C tasks 1-3 done")