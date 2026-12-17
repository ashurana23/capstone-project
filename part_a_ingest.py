import os
import time
import json
import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token}
    rows = []
    page = 1
    failures = 0
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0,
             "timeouts": 0, "simulated_wait_seconds": 0}

    while True:
        stats["api_calls"] += 1
        wait = 2 ** failures

        try:
            response = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            pass
        else:
            if response.status_code in (400, 401):
                raise RuntimeError(f"Request failed: {response.status_code}")

            if response.status_code == 200:
                tickets = response.json()
                if len(tickets) == 0:
                    break
                rows.extend(tickets)
                page += 1
                stats["pages_with_data"] += 1
                failures = 0
                continue

            if response.status_code == 429:
                stats["rate_limited_429"] += 1
                retry_after = response.headers.get("Retry-After")
                if retry_after:
                    wait = int(retry_after)

        failures += 1
        if failures == 5:
            raise RuntimeError("Too many attempts")
        stats["simulated_wait_seconds"] += wait
        sleep(wait)

    return rows, stats


def remove_duplicates(rows):
    seen = set()
    unique = []
    for ticket in rows:
        if ticket["ticket_id"] not in seen:       
            unique.append(ticket)
            seen.add(ticket["ticket_id"])
    return unique


class NoHeaderAPI:
    """Calls the ticket API without the key, to test a 401."""

    def __init__(self):
        self.api = MockTicketAPI()

    def get(self, page, per_page, headers):
        return self.api.get(page=page, per_page=per_page)


def check_auth_failure():
    no_key = NoHeaderAPI()
    status = None
    try:
        fetch_all(no_key, sleep=lambda s: None)
    except RuntimeError as error:
        status = int(str(error).split()[-1])     
    retried = no_key.api.calls > 1            
    return status, retried


if __name__ == "__main__":
    rows, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    unique = remove_duplicates(rows)
    status, retried = check_auth_failure()

    report = {
        "raw_rows_fetched": len(rows),           
        "unique_tickets": len(unique),             
        "duplicates_removed": len(rows) - len(unique),             
        **stats,                                
        "auth_failure_status": status,
        "auth_failure_retried": retried,
    }

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(report)