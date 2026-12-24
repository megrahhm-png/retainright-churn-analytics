"""Smoke test for a running deployment (standard library only). Exits 1 on any failure."""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import time
import urllib.error
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
CUSTOMER = {"MonthsInService": 12, "CurrentEquipmentDays": 340, "MonthlyRevenue": 58.0, "MonthlyMinutes": 520,
            "PercChangeMinutes": -260, "DroppedCalls": 30, "BlockedCalls": 23, "DroppedBlockedCalls": 53}


def call(url: str, body: dict | None = None, tries: int = 6):
    data = None if body is None else json.dumps(body).encode()
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
            with OPENER.open(req, timeout=90) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429 or i == tries - 1:
                return e.code, e.read()
        except OSError:
            if i == tries - 1:
                raise
        time.sleep(10)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--web", nargs="*", default=[])
    a = ap.parse_args()
    assert call(a.api + "/health")[0] == 200, "API health"
    t = time.time()
    status, raw = call(a.api + "/predict", CUSTOMER)
    res = json.loads(raw)
    assert status == 200 and 0 <= res["churn_probability"] <= 1 and len(res["reason_codes"]) == 3, res
    print(f"predict ok in {time.time() - t:.2f}s:", res)
    stored = json.loads(call(f"{a.api}/explanations/{res['explanation_id']}")[1])
    assert stored["score"] == res["churn_probability"], "explanation store"
    assert call(a.api + "/predict", {**CUSTOMER, "CreditRating": "5-Low"})[0] == 422, "protected field must be refused"
    for url in a.web:
        assert call(url)[0] == 200, url
        print("ok", url)


if __name__ == "__main__":
    main()
