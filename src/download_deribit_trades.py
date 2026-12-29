#!/usr/bin/env python3
"""
VERSION 2 (pages by trade id; the time-range endpoint returns nothing for old dates).
Download Deribit BTC and ETH option trades (public data, no API key needed).

Usage (run on your own computer, needs Python 3.8+ and `pip install requests`):
    python download_deribit_trades.py --test            # 1-minute smoke test, run this first
    python download_deribit_trades.py                   # full download, 2021-03-01 to 2026-01-02
    python download_deribit_trades.py --currency BTC    # one asset only

Output: folder deribit_trades/ with one gzip CSV per currency per month,
e.g. deribit_trades/BTC_2023-05.csv.gz. The script is RESUMABLE: months already
downloaded are skipped, so you can stop (Ctrl+C) and restart at any time.

To keep files small it keeps only trades with 10 to 60 days to expiry and strikes
within 25% of the index price at trade time. That covers the 30-day at-the-money
region the paper uses. Nothing else is changed.
"""
import argparse, csv, gzip, os, re, sys, time
from datetime import datetime, timezone, timedelta
import requests

URLS = ["https://history.deribit.com/api/v2/public/get_last_trades_by_currency"]
FIELDS = ["trade_id", "timestamp", "instrument_name", "direction", "price", "amount",
          "index_price", "mark_price", "iv", "underlying_price"]
MON = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
INST = re.compile(r"^(BTC|ETH)-(\d{1,2})([A-Z]{3})(\d{2})-(\d+(?:d\d+)?)-([CP])$")


def parse(name):
    m = INST.match(name)
    if not m:
        return None
    _, d, mo, y, k, cp = m.groups()
    exp = datetime(2000 + int(y), MON[mo], int(d), 8, tzinfo=timezone.utc)  # Deribit expiry 08:00 UTC
    return exp, float(k.replace("d", ".")), cp


def get(session, params, tries=8):
    last = None
    for i in range(tries):
        for url in URLS:
            try:
                r = session.get(url, params=params, timeout=40)
                if r.status_code == 200:
                    j = r.json()
                    if "result" in j:
                        return j["result"]
                last = f"{url} -> HTTP {r.status_code} {r.text[:150]}"
            except Exception as e:  # network hiccup
                last = f"{url} -> {e}"
        time.sleep(min(60, 2 ** i))
    raise RuntimeError("request failed: " + str(last))


def month_ranges(start, end):
    cur = start
    while cur < end:
        nxt = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
        yield cur, min(nxt, end)
        cur = nxt


def num(x):
    """Trade ids are plain numbers for BTC but look like 'ETH-326462471' for ETH."""
    return int(str(x).split("-")[-1])


def sid(cur, n):
    return n if cur == "BTC" else f"{cur}-{n}"


def first_trade(session, cur, start_id):
    res = get(session, dict(currency=cur, kind="option", start_id=sid(cur, start_id), count=1,
                            include_old="true", sorting="asc"))
    tr = res.get("trades", [])
    return tr[0] if tr else None


def find_id(session, cur, target_ms, lo, hi):
    """Smallest trade id whose first option trade is at or after target_ms (binary search)."""
    while hi - lo > 50:
        mid = (lo + hi) // 2
        t = first_trade(session, cur, mid)
        if t is None or t["timestamp"] >= target_ms:
            hi = mid
        else:
            lo = mid
    return lo


def latest_id(session, cur):
    res = get(session, dict(currency=cur, kind="option", count=1, include_old="true"))
    return num(res["trades"][0]["trade_id"])


def download_month(session, cur, a, b, out, pause, lo_id, hi_id):
    start_ms, end_ms = int(a.timestamp() * 1000), int(b.timestamp() * 1000)
    cur_id = find_id(session, cur, start_ms, lo_id, hi_id)
    kept = raw = 0
    tmp = out + ".part"
    last_id = cur_id
    with gzip.open(tmp, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        while True:
            res = get(session, dict(currency=cur, kind="option", start_id=sid(cur, cur_id), count=1000,
                                    include_old="true", sorting="asc"))
            trades = res.get("trades", [])
            if not trades:
                break
            done = False
            for t in trades:
                if t["timestamp"] >= end_ms:
                    done = True
                    break
                last_id = num(t["trade_id"])
                if t["timestamp"] < start_ms:
                    continue
                raw += 1
                p = parse(t["instrument_name"])
                if not p:
                    continue
                exp, k, _ = p
                dte = (exp.timestamp() * 1000 - t["timestamp"]) / 86400000.0
                ix = t.get("index_price") or 0
                if not (10 <= dte <= 60) or ix <= 0 or abs(k / ix - 1) > 0.25:
                    continue
                w.writerow([t.get(f) for f in FIELDS])
                kept += 1
            if done:
                break
            cur_id = num(trades[-1]["trade_id"]) + 1
            time.sleep(pause)
    os.replace(tmp, out)
    return raw, kept, last_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--currency", choices=["BTC", "ETH"])
    ap.add_argument("--start", default="2021-03-01")
    ap.add_argument("--end", default="2026-01-02")
    ap.add_argument("--outdir", default="deribit_trades")
    ap.add_argument("--pause", type=float, default=0.12, help="seconds between requests")
    ap.add_argument("--test", action="store_true", help="download one hour only and print a sample")
    a = ap.parse_args()
    s = requests.Session()
    if a.test:
        hi = latest_id(s, "BTC")
        target = int(datetime(2024, 3, 1, 12, tzinfo=timezone.utc).timestamp() * 1000)
        i = find_id(s, "BTC", target, 1, hi)
        res = get(s, dict(currency="BTC", kind="option", start_id=i, count=5, include_old="true", sorting="asc"))
        print("Latest trade id:", hi, "| id found for 1 Mar 2024 12:00 UTC:", i)
        for t in res.get("trades", [])[:5]:
            when = datetime.fromtimestamp(t["timestamp"] / 1000, tz=timezone.utc)
            print(when, t["instrument_name"], t["direction"], t["price"], "iv", t.get("iv"))
        print("PASS if the dates printed above are close to 2024-03-01 12:00. Then run without --test.")
        return
    os.makedirs(a.outdir, exist_ok=True)
    start = datetime.fromisoformat(a.start).replace(tzinfo=timezone.utc)
    end = datetime.fromisoformat(a.end).replace(tzinfo=timezone.utc)
    for cur in ([a.currency] if a.currency else ["BTC", "ETH"]):
        lo_id, hi_id = 1, latest_id(s, cur)
        for m0, m1 in month_ranges(start, end):
            out = os.path.join(a.outdir, f"{cur}_{m0:%Y-%m}.csv.gz")
            if os.path.exists(out):
                print(f"skip {out}")
                continue
            t = time.time()
            raw, kept, lo_id = download_month(s, cur, m0, m1, out, a.pause, lo_id, hi_id)
            print(f"{cur} {m0:%Y-%m}: {raw:,} trades read, {kept:,} kept, {time.time()-t:.0f}s", flush=True)
    print("DONE. Zip the deribit_trades folder and send it to Claude.")


if __name__ == "__main__":
    sys.exit(main())
