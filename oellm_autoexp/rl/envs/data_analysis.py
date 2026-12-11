"""Data-analysis tool tasks: messy CSV / JSON files in the workspace, one question each, with an
exact answer computed from the clean records under rules stated in the workspace README.

    python -m oellm_autoexp.rl.envs.data_analysis --n 400 --seed 0 --out data_analysis.jsonl \\
        [--val-frac 0.1] [--mess 0 1 2] [--rows 40 200 1000]

Families (each with several question kinds):

* ``sales``   -- sales.csv: mixed date formats, region case/whitespace, ``$`` and thousands
  separators in prices, empty quantities, status spelling, duplicated rows.
* ``sensors`` -- readings.jsonl / readings.json: Fahrenheit and Celsius mixed, null / "NaN" /
  missing temperatures, ISO and Unix-epoch times, sensor-id case, duplicated readings.
* ``survey``  -- survey.csv (``;``-separated): ages like " 34" / "34 years" / "n/a",
  satisfaction as numbers or labels, yes/no spelled many ways, country case/whitespace.
* ``join``    -- orders.csv + customers.json: customer ids in other case / padded, amounts
  with currency and separators, orders of unknown customers.

Difficulty knobs (in ``difficulty``): ``rows`` (40 / 200 / 1000: the large files need code),
``mess`` (0 = clean formats, 1 = mixed formats, 2 = everything incl. duplicates / unknown ids),
``kind`` (filter-aggregate / argmax / set / join). Each family has a stdlib-only reference
solver (``SOLVERS``) that reads the MESSY files; generation keeps a task only if the solver
reproduces the answer computed from the clean records (so the README rules determine it).
Answers: ``numeric`` (2 decimals, tolerance 0.01) or ``short_answer`` (exact / set).
The training image's sandbox Python has pandas 3 / numpy 2, but the tasks need neither.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import statistics
import sys
from collections import defaultdict
from typing import Callable

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
FIRST = ("Anna Ben Carla David Elena Felix Greta Hugo Ines Jonas Klara Luca Mia Noah Olga Paul "
         "Rosa Samuel Tilda Umar Vera Wim Xenia Yusuf Zoe").split()
LAST = ("Adler Berg Costa Dubois Engel Fischer Garcia Hansen Ivanova Jensen Keller Lopez Moreau "
        "Novak Olsen Petrov Quist Rossi Schmidt Tanaka Ulrich Varga Weber Young Zimmer").split()
COUNTRIES = ["Germany", "France", "Spain", "Italy", "Poland", "Sweden", "Portugal", "Austria"]


def r2(x: float) -> float:
    return round(x + 0.0, 2)


def messy_case(rng: random.Random, s: str, mess: int) -> str:
    if mess < 1 or rng.random() < 0.5:
        return s
    s = rng.choice([s.lower(), s.upper(), s])
    return rng.choice(["", " ", "  "]) + s + rng.choice(["", " "])


def fmt_date(rng: random.Random, d: dt.date, mess: int) -> str:
    if mess < 1:
        return d.isoformat()
    k = rng.randrange(3)
    if k == 0:
        return d.isoformat()
    if k == 1:
        return f"{d.day:02d}/{d.month:02d}/{d.year}"
    return f"{MONTHS[d.month - 1]} {d.day}, {d.year}"


def csv_line(fields) -> str:
    out = []
    for f in fields:
        f = str(f)
        if any(c in f for c in ',";\n'):
            f = '"' + f.replace('"', '""') + '"'
        out.append(f)
    return ",".join(out)


# ------------------------------------------------------------------------------- sales
PRODUCTS = {"Desk Lamp": 24.5, "Office Chair": 189.0, "Standing Desk": 449.0, "Monitor Arm": 79.9,
            "Keyboard": 59.0, "Webcam": 89.5, "Headset": 119.0, "Notebook Pack": 12.75,
            "Whiteboard": 145.0, "Cable Kit": 18.2}
REGIONS = ["North", "South", "East", "West", "Central"]
SALES_README = """# sales.csv

One row per order line: order_id, order_date, region, product, quantity, unit_price, status.

- order_date is either YYYY-MM-DD, DD/MM/YYYY (day first) or "Mon D, YYYY" (e.g. "Mar 5, 2025").
- region and status are case-insensitive and may carry extra spaces.
- unit_price is in US dollars; it may be written with a "$" sign and with "," as thousands
  separator (such values are quoted).
- Rows with an empty quantity are incomplete: ignore them.
- Only orders whose status is "completed" count; cancelled / returned orders do not.
- Some rows were exported twice (identical order_id): count each order once.
- revenue of an order = quantity * unit_price.
"""


def gen_sales(rng: random.Random, rows: int, mess: int):
    recs = []
    for i in range(rows):
        prod = rng.choice(list(PRODUCTS))
        price = r2(PRODUCTS[prod] * rng.choice([1.0, 1.0, 0.9, 1.1, 0.95]))
        recs.append({
            "order_id": f"SO-{10000 + i}",
            "date": dt.date(2025, 1, 1) + dt.timedelta(days=rng.randrange(365)),
            "region": rng.choice(REGIONS), "product": prod,
            "quantity": rng.randint(1, 20), "price": price,
            "status": rng.choices(["completed", "cancelled", "returned"], (85, 10, 5))[0],
            "incomplete": mess >= 1 and rng.random() < 0.06,
        })
    lines = [csv_line(["order_id", "order_date", "region", "product", "quantity", "unit_price",
                       "status"])]
    for r in recs:
        price = f"{r['price']:.2f}"
        if mess >= 1 and rng.random() < 0.3:
            price = "$" + (f"{r['price']:,.2f}" if mess >= 2 else price)
        line = csv_line([r["order_id"], fmt_date(rng, r["date"], mess),
                         messy_case(rng, r["region"], mess), r["product"],
                         "" if r["incomplete"] else r["quantity"], price,
                         messy_case(rng, r["status"], mess)])
        lines.append(line)
        if mess >= 2 and rng.random() < 0.04:
            lines.append(line)
    files = {"sales.csv": "\n".join(lines) + "\n", "README.md": SALES_README}
    valid = [r for r in recs if not r["incomplete"] and r["status"] == "completed"]
    return files, valid


def ask_sales(rng: random.Random, valid: list):
    rev = lambda r: r["quantity"] * r["price"]  # noqa: E731
    kind = rng.choice(["revenue_region_month", "top_product_quarter", "orders_region",
                       "avg_order_month", "top_region"])
    if kind == "revenue_region_month":
        reg, m = rng.choice(REGIONS), rng.randint(1, 12)
        v = r2(sum(rev(r) for r in valid if r["region"] == reg and r["date"].month == m))
        return (f"What was the total revenue of the {reg} region in {MONTHS[m - 1]} 2025? "
                "Round to 2 decimal places.", {"kind": kind, "region": reg, "month": m},
                ("num", v))
    if kind == "top_product_quarter":
        q = rng.randint(1, 4)
        tot = defaultdict(int)
        for r in valid:
            if (r["date"].month - 1) // 3 + 1 == q:
                tot[r["product"]] += r["quantity"]
        return (f"Which product sold the most units (total quantity) in Q{q} 2025? Answer with "
                "the product name.", {"kind": kind, "quarter": q}, ("argmax", tot))
    if kind == "orders_region":
        reg = rng.choice(REGIONS)
        v = len([r for r in valid if r["region"] == reg])
        return (f"How many completed orders does the {reg} region have?",
                {"kind": kind, "region": reg}, ("num", v))
    if kind == "avg_order_month":
        m = rng.randint(1, 12)
        sel = [rev(r) for r in valid if r["date"].month == m]
        if not sel:
            return None
        return (f"What was the average revenue per completed order in {MONTHS[m - 1]} 2025? Round "
                "to 2 decimal places.", {"kind": kind, "month": m},
                ("num", r2(sum(sel) / len(sel))))
    tot = defaultdict(float)
    for r in valid:
        tot[r["region"]] += rev(r)
    return ("Which region had the highest total revenue in 2025?", {"kind": kind},
            ("argmax", tot))


SOLVER_SALES = r'''
import csv, datetime as dt, json, os, sys
from collections import defaultdict

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def parse_date(s):
    s = s.strip()
    if "/" in s:
        d, m, y = s.split("/")
        return dt.date(int(y), int(m), int(d))
    if "-" in s:
        return dt.date.fromisoformat(s)
    mon, day, year = s.replace(",", "").split()
    return dt.date(int(year), MONTHS.index(mon) + 1, int(day))


def solve(root, q):
    seen, rows = set(), []
    with open(os.path.join(root, "sales.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            if r["order_id"] in seen:
                continue
            seen.add(r["order_id"])
            if not r["quantity"].strip() or r["status"].strip().lower() != "completed":
                continue
            price = float(r["unit_price"].replace("$", "").replace(",", ""))
            rows.append({"date": parse_date(r["order_date"]), "region": r["region"].strip().title(),
                         "product": r["product"], "rev": int(r["quantity"]) * price,
                         "qty": int(r["quantity"])})
    k = q["kind"]
    if k == "revenue_region_month":
        return f'{sum(r["rev"] for r in rows if r["region"] == q["region"] and r["date"].month == q["month"]):.2f}'
    if k == "top_product_quarter":
        tot = defaultdict(int)
        for r in rows:
            if (r["date"].month - 1) // 3 + 1 == q["quarter"]:
                tot[r["product"]] += r["qty"]
        return max(tot, key=tot.get)
    if k == "orders_region":
        return str(sum(1 for r in rows if r["region"] == q["region"]))
    if k == "avg_order_month":
        sel = [r["rev"] for r in rows if r["date"].month == q["month"]]
        return f"{sum(sel) / len(sel):.2f}"
    tot = defaultdict(float)
    for r in rows:
        tot[r["region"]] += r["rev"]
    return max(tot, key=tot.get)


if __name__ == "__main__":
    print(solve(".", json.loads(sys.argv[1])))
'''

# ------------------------------------------------------------------------------- sensors
SENSORS_README = """# readings

{fname}: one temperature reading per record with fields reading_id, sensor, time,
temperature, unit (and battery).

- unit is "C" (Celsius) or "F" (Fahrenheit); convert with C = (F - 32) * 5 / 9.
- time is UTC, either ISO 8601 (e.g. 2025-06-02T14:00:00Z) or Unix epoch seconds.
- sensor ids are case-insensitive (s03 == S03).
- temperature may be null, "NaN", empty or missing: such readings are invalid; ignore them.
- Some readings were transmitted twice (same reading_id): count each reading once.
- All temperatures in questions are in Celsius.
"""


def gen_sensors(rng: random.Random, rows: int, mess: int):
    n_sensors = rng.randint(4, 10)
    sensors = [f"S{i:02d}" for i in rng.sample(range(1, 40), n_sensors)]
    base = {s: rng.uniform(12, 28) for s in sensors}
    start = dt.datetime(2025, 6, rng.randint(1, 20), tzinfo=dt.timezone.utc)
    recs, out = [], []
    for i in range(rows):
        s = rng.choice(sensors)
        t = start + dt.timedelta(minutes=rng.randrange(0, 4 * 24 * 60, 10))
        c = round(base[s] + rng.uniform(-6, 6), 1)
        invalid = mess >= 1 and rng.random() < 0.07
        unit = "F" if mess >= 1 and rng.random() < 0.3 else "C"
        val = round(c * 9 / 5 + 32, 1) if unit == "F" else c
        c_true = (val - 32) * 5 / 9 if unit == "F" else val
        rec = {"reading_id": 5000 + i, "sensor": s if mess < 1 or rng.random() < 0.7 else s.lower(),
               "time": t.strftime("%Y-%m-%dT%H:%M:%SZ") if mess < 1 or rng.random() < 0.6
               else int(t.timestamp()),
               "temperature": val, "unit": unit, "battery": round(rng.uniform(3.0, 4.2), 2)}
        if invalid:
            k = rng.randrange(4)
            if k == 0:
                rec["temperature"] = None
            elif k == 1:
                rec["temperature"] = "NaN"
            elif k == 2:
                rec["temperature"] = ""
            else:
                del rec["temperature"]
        else:
            recs.append({"sensor": s, "time": t, "c": c_true, "id": rec["reading_id"]})
        out.append(rec)
        if mess >= 2 and rng.random() < 0.04:
            out.append(dict(rec))
    if rng.random() < 0.5:
        fname, text = "readings.jsonl", "".join(json.dumps(r) + "\n" for r in out)
    else:
        fname, text = "readings.json", json.dumps(out, indent=1) + "\n"
    files = {fname: text, "README.md": SENSORS_README.format(fname=fname)}
    return files, {"recs": recs, "sensors": sensors}


def ask_sensors(rng: random.Random, data: dict):
    recs, sensors = data["recs"], data["sensors"]
    kind = rng.choice(["mean_sensor", "hottest_sensor_day", "count_above", "sensors_mean_above",
                       "hottest_day_sensor"])
    if kind == "mean_sensor":
        s = rng.choice(sensors)
        sel = [r["c"] for r in recs if r["sensor"] == s]
        if not sel:
            return None
        return (f"What is the mean temperature of sensor {s} in degrees Celsius over all valid "
                "readings? Round to 2 decimal places.", {"kind": kind, "sensor": s},
                ("num", r2(statistics.fmean(sel))))
    days = sorted({r["time"].date() for r in recs})
    if kind == "hottest_sensor_day":
        d = rng.choice(days)
        best = defaultdict(lambda: -1e9)
        for r in recs:
            if r["time"].date() == d:
                best[r["sensor"]] = max(best[r["sensor"]], r["c"])
        return (f"Which sensor recorded the highest single temperature on {d.isoformat()} (UTC)? "
                "Answer with the sensor id.", {"kind": kind, "day": d.isoformat()},
                ("argmax", dict(best)))
    if kind == "count_above":
        thr = rng.choice([20, 22, 25, 27, 30])
        v = len([r for r in recs if r["c"] > thr + 1e-9])
        return (f"How many valid readings (all sensors) are strictly above {thr} degrees Celsius?",
                {"kind": kind, "threshold": thr}, ("num", v))
    if kind == "sensors_mean_above":
        means = {s: statistics.fmean([r["c"] for r in recs if r["sensor"] == s])
                 for s in sensors if any(r["sensor"] == s for r in recs)}
        thr = rng.choice([18, 20, 22, 24])
        if any(abs(m - thr) < 0.05 for m in means.values()):
            return None
        sel = sorted(s for s, m in means.items() if m > thr)
        if not sel:
            return None
        return (f"Which sensors have a mean temperature above {thr} degrees Celsius? List all "
                "their ids, comma-separated.", {"kind": kind, "threshold": thr},
                ("set", ", ".join(sel)))
    s = rng.choice(sensors)
    per = defaultdict(list)
    for r in recs:
        if r["sensor"] == s:
            per[r["time"].date().isoformat()].append(r["c"])
    if not per:
        return None
    return (f"On which day (UTC, YYYY-MM-DD) was the average temperature of sensor {s} the "
            "highest?", {"kind": kind, "sensor": s},
            ("argmax", {d: statistics.fmean(v) for d, v in per.items()}))


SOLVER_SENSORS = r'''
import datetime as dt, json, math, os, statistics, sys
from collections import defaultdict


def load(root):
    for name in ("readings.jsonl", "readings.json"):
        p = os.path.join(root, name)
        if os.path.exists(p):
            text = open(p).read()
            return json.loads(text) if name.endswith(".json") else [json.loads(l) for l in text.splitlines() if l.strip()]


def solve(root, q):
    seen, recs = set(), []
    for r in load(root):
        if r["reading_id"] in seen:
            continue
        seen.add(r["reading_id"])
        v = r.get("temperature")
        if v is None or v == "" or (isinstance(v, str) and v.lower() == "nan"):
            continue
        v = float(v)
        if math.isnan(v):
            continue
        c = (v - 32) * 5 / 9 if r["unit"].upper() == "F" else v
        t = r["time"]
        t = dt.datetime.fromtimestamp(t, dt.timezone.utc) if isinstance(t, (int, float)) else \
            dt.datetime.fromisoformat(t.replace("Z", "+00:00"))
        recs.append({"sensor": r["sensor"].upper(), "time": t, "c": c})
    k = q["kind"]
    if k == "mean_sensor":
        return f'{statistics.fmean([r["c"] for r in recs if r["sensor"] == q["sensor"]]):.2f}'
    if k == "hottest_sensor_day":
        best = defaultdict(lambda: -1e9)
        for r in recs:
            if r["time"].date().isoformat() == q["day"]:
                best[r["sensor"]] = max(best[r["sensor"]], r["c"])
        return max(best, key=best.get)
    if k == "count_above":
        return str(sum(1 for r in recs if r["c"] > q["threshold"] + 1e-9))
    if k == "sensors_mean_above":
        per = defaultdict(list)
        for r in recs:
            per[r["sensor"]].append(r["c"])
        return ", ".join(sorted(s for s, v in per.items() if statistics.fmean(v) > q["threshold"]))
    per = defaultdict(list)
    for r in recs:
        if r["sensor"] == q["sensor"]:
            per[r["time"].date().isoformat()].append(r["c"])
    return max(per, key=lambda d: statistics.fmean(per[d]))


if __name__ == "__main__":
    print(solve(".", json.loads(sys.argv[1])))
'''

# ------------------------------------------------------------------------------- survey
SAT_LABELS = {1: "Very dissatisfied", 2: "Dissatisfied", 3: "Neutral", 4: "Satisfied",
              5: "Very satisfied"}
SURVEY_README = """# survey.csv

Semicolon-separated (;). Columns: respondent_id;age;country;satisfaction;recommend;submitted.

- age is in years; it may have spaces or a " years" suffix; "n/a" or empty = unknown (leave
  those respondents out of anything that needs the age).
- country names are case-insensitive and may carry extra spaces.
- satisfaction is 1-5 or a label: Very dissatisfied = 1, Dissatisfied = 2, Neutral = 3,
  Satisfied = 4, Very satisfied = 5.
- recommend is yes / no, written in any case or as y / n, true / false, 1 / 0.
- "satisfied" in questions means satisfaction 4 or 5.
"""


def gen_survey(rng: random.Random, rows: int, mess: int):
    countries = rng.sample(COUNTRIES, rng.randint(3, 6))
    recs, lines = [], ["respondent_id;age;country;satisfaction;recommend;submitted"]
    for i in range(rows):
        age = rng.randint(18, 80)
        unknown_age = mess >= 1 and rng.random() < 0.08
        c = rng.choice(countries)
        sat = rng.choices([1, 2, 3, 4, 5], (1, 2, 3, 4, 3))[0]
        rec = rng.random() < 0.25 + 0.13 * sat
        recs.append({"age": None if unknown_age else age, "country": c, "sat": sat, "rec": rec})
        if unknown_age:
            age_s = rng.choice(["n/a", "", "N/A"])
        elif mess >= 1 and rng.random() < 0.3:
            age_s = rng.choice([f" {age}", f"{age} years", f"{age} "])
        else:
            age_s = str(age)
        sat_s = SAT_LABELS[sat] if mess >= 1 and rng.random() < 0.4 else str(sat)
        if mess >= 1:
            rec_s = rng.choice([["yes", "Yes", "Y", "TRUE", "1"], ["no", "No", "n", "false", "0"]]
                               [0 if rec else 1])
        else:
            rec_s = "yes" if rec else "no"
        day = dt.date(2025, 9, 1) + dt.timedelta(days=rng.randrange(60))
        lines.append(";".join([f"R{1000 + i}", age_s, messy_case(rng, c, mess), sat_s, rec_s,
                               day.isoformat()]))
    files = {"survey.csv": "\n".join(lines) + "\n", "README.md": SURVEY_README}
    return files, {"recs": recs, "countries": countries}


def ask_survey(rng: random.Random, data: dict):
    recs, countries = data["recs"], data["countries"]
    kind = rng.choice(["pct_recommend_country", "median_age_satisfied", "best_country",
                       "count_age_satisfied"])
    if kind == "pct_recommend_country":
        c = rng.choice(countries)
        sel = [r["rec"] for r in recs if r["country"] == c]
        if not sel:
            return None
        return (f"What percentage of respondents from {c} would recommend us? Give a percentage "
                "between 0 and 100, rounded to 2 decimal places.", {"kind": kind, "country": c},
                ("num", r2(100 * sum(sel) / len(sel))))
    if kind == "median_age_satisfied":
        ages = [r["age"] for r in recs if r["sat"] >= 4 and r["age"] is not None]
        if not ages:
            return None
        return ("What is the median age of satisfied respondents (with a known age)?",
                {"kind": kind}, ("num", float(statistics.median(ages))))
    if kind == "best_country":
        per = defaultdict(list)
        for r in recs:
            per[r["country"]].append(r["sat"])
        return ("Which country has the highest mean satisfaction score?", {"kind": kind},
                ("argmax", {c: statistics.fmean(v) for c, v in per.items()}))
    lo = rng.choice([18, 25, 30, 40])
    hi = lo + rng.choice([9, 14, 19])
    v = len([r for r in recs if r["age"] is not None and lo <= r["age"] <= hi and r["sat"] >= 4])
    return (f"How many satisfied respondents are between {lo} and {hi} years old (inclusive)?",
            {"kind": kind, "lo": lo, "hi": hi}, ("num", v))


SOLVER_SURVEY = r'''
import csv, json, os, statistics, sys
from collections import defaultdict

LABELS = {"very dissatisfied": 1, "dissatisfied": 2, "neutral": 3, "satisfied": 4, "very satisfied": 5}


def solve(root, q):
    recs = []
    with open(os.path.join(root, "survey.csv"), newline="") as fh:
        for r in csv.DictReader(fh, delimiter=";"):
            a = r["age"].strip().lower().replace("years", "").strip()
            age = int(a) if a and a != "n/a" else None
            s = r["satisfaction"].strip()
            sat = int(s) if s.isdigit() else LABELS[s.lower()]
            rec = r["recommend"].strip().lower() in ("yes", "y", "true", "1")
            recs.append({"age": age, "country": r["country"].strip().title(), "sat": sat, "rec": rec})
    k = q["kind"]
    if k == "pct_recommend_country":
        sel = [r["rec"] for r in recs if r["country"] == q["country"]]
        return f"{100 * sum(sel) / len(sel):.2f}"
    if k == "median_age_satisfied":
        return str(statistics.median([r["age"] for r in recs if r["sat"] >= 4 and r["age"] is not None]))
    if k == "best_country":
        per = defaultdict(list)
        for r in recs:
            per[r["country"]].append(r["sat"])
        return max(per, key=lambda c: statistics.fmean(per[c]))
    return str(sum(1 for r in recs if r["age"] is not None and q["lo"] <= r["age"] <= q["hi"] and r["sat"] >= 4))


if __name__ == "__main__":
    print(solve(".", json.loads(sys.argv[1])))
'''

# ------------------------------------------------------------------------------- join
SEGMENTS = ["Retail", "Wholesale", "Online", "Enterprise"]
JOIN_README = """# orders.csv + customers.json

customers.json: a list of customers {customer_id, name, segment, country}.
orders.csv: order_id, customer_id, order_date (YYYY-MM-DD or DD/MM/YYYY, day first), amount.

- customer_id in orders.csv is case-insensitive and may carry spaces (" c012" == "C012").
- amount is in euros; it may be written as "EUR 1,234.50" ("," = thousands separator).
- Orders whose customer_id is not in customers.json are test orders: ignore them.
"""


def gen_join(rng: random.Random, rows: int, mess: int):
    n_cust = max(6, min(60, rows // 6))
    names = set()
    while len(names) < n_cust:
        names.add(f"{rng.choice(FIRST)} {rng.choice(LAST)}")
    countries = rng.sample(COUNTRIES, rng.randint(3, 5))
    custs = [{"customer_id": f"C{i:03d}", "name": n, "segment": rng.choice(SEGMENTS),
              "country": rng.choice(countries)} for i, n in enumerate(sorted(names), 1)]
    active = rng.sample(custs, max(3, int(len(custs) * rng.uniform(0.6, 0.9))))
    orders, lines = [], [csv_line(["order_id", "customer_id", "order_date", "amount"])]
    for i in range(rows):
        unknown = mess >= 2 and rng.random() < 0.05
        c = None if unknown else rng.choice(active)
        cid = f"C{900 + rng.randrange(50)}" if unknown else c["customer_id"]
        amount = r2(rng.uniform(15, 2500))
        d = dt.date(2025, 1, 1) + dt.timedelta(days=rng.randrange(365))
        if not unknown:
            orders.append({"cust": c, "amount": amount, "date": d})
        cid_s = cid if mess < 1 or rng.random() < 0.7 else rng.choice([cid.lower(), f" {cid}"])
        amt_s = f"{amount:.2f}" if mess < 1 or rng.random() < 0.6 else f"EUR {amount:,.2f}"
        date_s = d.isoformat() if mess < 1 or rng.random() < 0.6 else f"{d.day:02d}/{d.month:02d}/{d.year}"
        lines.append(csv_line([f"O-{20000 + i}", cid_s, date_s, amt_s]))
    files = {"orders.csv": "\n".join(lines) + "\n",
             "customers.json": json.dumps(custs, indent=1) + "\n", "README.md": JOIN_README}
    return files, {"orders": orders, "custs": custs, "countries": countries}


def ask_join(rng: random.Random, data: dict):
    orders, custs = data["orders"], data["custs"]
    kind = rng.choice(["segment_total", "top_customer", "inactive_customers", "top_country"])
    if kind == "segment_total":
        seg = rng.choice(SEGMENTS)
        q = rng.randint(1, 4)
        v = r2(sum(o["amount"] for o in orders if o["cust"]["segment"] == seg
                   and (o["date"].month - 1) // 3 + 1 == q))
        return (f"What is the total order amount of {seg} customers in Q{q} 2025, in euros? Round "
                "to 2 decimal places.", {"kind": kind, "segment": seg, "quarter": q}, ("num", v))
    if kind == "top_customer":
        tot = defaultdict(float)
        for o in orders:
            tot[o["cust"]["name"]] += o["amount"]
        return ("Which customer (name) has the highest total order amount?", {"kind": kind},
                ("argmax", tot))
    if kind == "inactive_customers":
        active = {o["cust"]["customer_id"] for o in orders}
        return ("How many customers in customers.json have not placed any order?",
                {"kind": kind}, ("num", len([c for c in custs if c["customer_id"] not in active])))
    tot = defaultdict(float)
    for o in orders:
        tot[o["cust"]["country"]] += o["amount"]
    return ("Customers from which country have the highest total order amount?", {"kind": kind},
            ("argmax", tot))


SOLVER_JOIN = r'''
import csv, datetime as dt, json, os, sys
from collections import defaultdict


def solve(root, q):
    custs = {c["customer_id"]: c for c in json.load(open(os.path.join(root, "customers.json")))}
    orders = []
    with open(os.path.join(root, "orders.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            cid = r["customer_id"].strip().upper()
            if cid not in custs:
                continue
            s = r["order_date"].strip()
            if "/" in s:
                d, m, y = s.split("/")
                date = dt.date(int(y), int(m), int(d))
            else:
                date = dt.date.fromisoformat(s)
            amount = float(r["amount"].replace("EUR", "").replace(",", "").strip())
            orders.append({"cust": custs[cid], "amount": amount, "date": date})
    k = q["kind"]
    if k == "segment_total":
        return f'{sum(o["amount"] for o in orders if o["cust"]["segment"] == q["segment"] and (o["date"].month - 1) // 3 + 1 == q["quarter"]):.2f}'
    if k == "inactive_customers":
        active = {o["cust"]["customer_id"] for o in orders}
        return str(sum(1 for c in custs if c not in active))
    key = "name" if k == "top_customer" else "country"
    tot = defaultdict(float)
    for o in orders:
        tot[o["cust"][key]] += o["amount"]
    return max(tot, key=tot.get)


if __name__ == "__main__":
    print(solve(".", json.loads(sys.argv[1])))
'''

FAMILIES: dict[str, tuple[Callable, Callable, str]] = {
    "sales": (gen_sales, ask_sales, SOLVER_SALES),
    "sensors": (gen_sensors, ask_sensors, SOLVER_SENSORS),
    "survey": (gen_survey, ask_survey, SOLVER_SURVEY),
    "join": (gen_join, ask_join, SOLVER_JOIN),
}
SOLVERS = {k: v[2] for k, v in FAMILIES.items()}


def _verifier(ans) -> tuple[dict, str] | None:
    kind, val = ans
    if kind == "num":
        return {"type": "numeric", "value": val, "abs_tol": 0.01}, f"{val}"
    if kind == "set":
        return {"type": "short_answer", "answers": [val], "kind": "set"}, val
    vals = sorted(val.items(), key=lambda kv: -kv[1])
    if not vals or (len(vals) > 1 and abs(vals[0][1] - vals[1][1]) < 1e-6):
        return None  # tie: no unique answer
    return {"type": "short_answer", "answers": [vals[0][0]], "match": "exact"}, vals[0][0]


def run_solver(family: str, files: dict, spec: dict) -> str:
    """The reference solver on the messy files (in-process, in a temp dir)."""
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        for name, text in files.items():
            with open(os.path.join(tmp, name), "w", encoding="utf-8") as fh:
                fh.write(text)
        ns: dict = {"__name__": "oellm_solver"}
        exec(compile(SOLVERS[family], f"<solver:{family}>", "exec"), ns)
        return str(ns["solve"](tmp, spec))


def make_task(rng: random.Random, family: str, rows: int, mess: int, check: bool = True
              ) -> dict | None:
    gen, ask, _ = FAMILIES[family]
    files, data = gen(rng, rows, mess)
    q = ask(rng, data)
    if q is None:
        return None
    question, spec, ans = q
    v = _verifier(ans)
    if v is None:
        return None
    verifier, answer = v
    if check:  # the README rules must determine the answer: the solver on the messy files agrees
        from ..rewards import env_answers

        got = run_solver(family, files, spec)
        fn = env_answers.numeric_reward if verifier["type"] == "numeric" else \
            env_answers.short_answer_reward
        if fn(f"<answer>{got}</answer>", verifier)[0] != 1.0:
            return None
    names = ", ".join(sorted(n for n in files if n != "README.md"))
    prompt = (f"The workspace contains {names} and a README.md that explains the data and how to "
              f"treat messy values. {question}\n\nUse the tools to inspect the files and compute "
              "the answer (Python 3 is available). Give only the final answer inside "
              "<answer></answer> tags.")
    return {"prompt": prompt, "tools": ["fs", "exec"], "workspace": {"files": files},
            "verifier": verifier, "family": family, "question_spec": spec, "answer": answer,
            "difficulty": {"rows": rows, "mess": mess, "kind": spec["kind"]}}


def generate(n: int, seed: int = 0, families: list[str] | None = None,
             mess_levels=(0, 1, 2), rows_levels=(40, 200, 1000), check: bool = True
             ) -> list[dict]:
    rng = random.Random(seed)
    fams = families or list(FAMILIES)
    tasks, i, attempts = [], 0, 0
    while len(tasks) < n and attempts < 20 * n:
        attempts += 1
        fam = fams[i % len(fams)]
        mess = rng.choice(list(mess_levels))
        rows = rng.choice(list(rows_levels))
        t = make_task(random.Random(rng.getrandbits(64)), fam, rows, mess, check=check)
        if t is None:
            continue
        t["id"] = f"data_analysis/{fam}/{seed}/{len(tasks)}"
        tasks.append(t)
        i += 1
    return tasks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--mess", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rows", type=int, nargs="+", default=[40, 200, 1000])
    ap.add_argument("--val-frac", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    tasks = generate(args.n, args.seed, args.families, args.mess, args.rows)
    from . import write_split

    n_train, n_val = write_split(args.out, tasks, args.val_frac, args.seed)
    by = defaultdict(int)
    for t in tasks:
        by[f"{t['family']}/{t['difficulty']['kind']}"] += 1
    print(json.dumps({"written": n_train, "val": n_val, "by_kind": by}, indent=1),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
