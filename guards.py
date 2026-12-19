import re

import pandas as pd

BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]


def guard(text):
    if not text.strip():
        return "empty"
    if len(text) > 300:                                  
        return "too_long"
    if any(phrase in text.lower() for phrase in BLOCKED):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text):                      
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = []

    def allow(self, timestamp):
        recent = [t for t in self.allowed_times if timestamp - self.window_seconds < t <= timestamp]
        if len(recent) < self.max_calls:                       
            self.allowed_times.append(timestamp)
            return True
        return False


if __name__ == "__main__":
    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    tests["got"] = tests["text"].apply(guard)
    tests["pass"] = tests["got"] == tests["expected"]
    tests[["test_id", "expected", "got", "pass"]].to_csv("outputs/guard_results.csv", index=False)
    print(tests[["test_id", "expected", "got", "pass"]])

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    times = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rows = [(i, t, limiter.allow(t)) for i, t in enumerate(times)]
    pd.DataFrame(rows, columns=["index", "timestamp", "allowed"]).to_csv("outputs/rate_limit_results.csv", index=False)
    print(rows)