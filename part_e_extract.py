import json

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical",
                     "sim": "technical", "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    feedback = ""
    prompts = []
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompts.append(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as error:
            reason, detail = "parse", str(error)
        else:
            problems = check(result)
            if not problems:
                return {"status": "accepted", "attempts": attempt, "failure_reason": "",
                        "result": result, "prompts": prompts}
            reason, detail = "validation", "; ".join(problems)
        
        feedback = f"Your previous response was invalid: {detail}. Return only the JSON object."   
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason,
            "result": None, "prompts": prompts}


if __name__ == "__main__":
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300) 
    texts = [clean_for_prompt(t) for t in tickets["text"]]

    before = int(tickets["text"].str.len().sum())
    after = sum(len(t) for t in texts)
    with open("outputs/prompt_cleaning.json", "w") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100 * (before - after) / before, 2)}, f, indent=2)

    tradeoff = []
    for max_attempts in [1, 2, 3]:
        runs = [extract(tid, text, max_attempts) for tid, text in zip(tickets["ticket_id"], texts)]
        accepted = sum(r["status"] == "accepted" for r in runs)
        calls = sum(r["attempts"] for r in runs)
        chars = sum(len(p) for r in runs for p in r["prompts"])
        tradeoff.append((max_attempts, accepted, len(runs) - accepted, round(calls / len(runs), 4), chars))

        if max_attempts == 2:
            rows = []
            for tid, category, r in zip(tickets["ticket_id"], tickets["category"], runs):
                result = r["result"] or {}
                rows.append({"ticket_id": tid, "status": r["status"], "attempts": r["attempts"],
                             "failure_reason": r["failure_reason"],
                             "issue_type": result.get("issue_type", ""), "urgency": result.get("urgency", ""),
                             "category": category})
            results = pd.DataFrame(rows)
            ok = results[results["status"] == "accepted"]
            agreement = (ok["issue_type"] == ok["category"].map(CATEGORY_TO_ISSUE)).mean()
            with open("outputs/extraction_quality.json", "w") as f:
                json.dump({"accepted": len(ok), "issue_type_agreement": round(agreement, 4)}, f, indent=2)
            results.drop(columns="category").to_csv("outputs/extraction_results.csv", index=False)

    pd.DataFrame(tradeoff, columns=["max_attempts", "accepted", "rejected", "mean_attempts",
                                    "prompt_chars"]).to_csv("outputs/extraction_tradeoff.csv", index=False)
    print(pd.read_csv("outputs/extraction_tradeoff.csv"))