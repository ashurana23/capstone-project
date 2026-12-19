import json

import pandas as pd

URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def churn_rate(queue, churned):
    subscribers = queue["subscriber_id"].unique()
    return len(subscribers), round(float(churned.loc[subscribers].mean()), 4)


if __name__ == "__main__":
    results = pd.read_csv("outputs/extraction_results.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    churned = pd.read_csv("outputs/subscriber_features.csv").set_index("subscriber_id")["churned"]

    df = (results[results["status"] == "accepted"]
          .merge(tickets, on="ticket_id")
          .merge(scores, on="subscriber_id"))
    df["urgency_rank"] = df["urgency"].map(URGENCY_ORDER)
    df["band_rank"] = df["risk_band"].map(BAND_ORDER)

    urgency_only = df.sort_values(["urgency_rank", "created_at", "ticket_id"]).head(25)
    risk_aware = df.sort_values(["urgency_rank", "band_rank", "created_at", "ticket_id"]).head(25)  

    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False)

    base = round(float(churned.mean()), 4)
    u_n, u_rate = churn_rate(urgency_only, churned)
    r_n, r_rate = churn_rate(risk_aware, churned)
    evaluation = {"base_churn_rate": base,
                  "urgency_only_distinct_subscribers": u_n, "urgency_only_churn_rate": u_rate,
                  "risk_aware_distinct_subscribers": r_n, "risk_aware_churn_rate": r_rate,
                  "risk_aware_lift": round(r_rate / base, 2),
                  "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum())}
    with open("outputs/queue_evaluation.json", "w") as f:
        json.dump(evaluation, f, indent=2)
    print(json.dumps(evaluation, indent=2))