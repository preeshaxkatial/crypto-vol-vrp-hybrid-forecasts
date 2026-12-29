"""Measured DVOL-vs-ATM implied-volatility gap from Deribit option trades.
Usage: python3 atm_gap.py TRADES_DIR DATA_DIR OUT_DIR [BAND]
TRADES_DIR holds BTC_YYYY-MM.csv.gz / ETH_YYYY-MM.csv.gz written by download_deribit_trades.py.
For each day and expiry the size-weighted mean of the Deribit-reported trade IV is taken over trades with |ln(K/S)| <= BAND
(default 0.04), requiring at least 5 trades; a constant-maturity 30-day ATM volatility is obtained by linear interpolation in
total variance between the two expiries that bracket 30 days (nearer expiry >= 7 days, bracket width <= 45 days).
DVOL is the average of the day's opening and closing index value."""
import pandas as pd, numpy as np, glob, sys
TR, DD, OUT = sys.argv[1:4]; BAND = float(sys.argv[4]) if len(sys.argv) > 4 else 0.04
MON = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}

def load(c):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{TR}/{c}_*.csv.gz"))]).drop_duplicates("trade_id")
    m = d.instrument_name.str.extract(r"-(\d+)([A-Z]{3})(\d{2})-([\d.d]+)-([CP])")
    d["exp"] = pd.to_datetime(dict(year=2000 + m[2].astype(int), month=m[1].map(MON), day=m[0].astype(int))) + pd.Timedelta(hours=8)
    d["K"] = m[3].str.replace("d", ".").astype(float)
    d["t"] = pd.to_datetime(d.timestamp, unit="ms"); d["date"] = d.t.dt.floor("D")
    d["dte"] = (d.exp - d.t).dt.total_seconds() / 86400
    d["mny"] = np.log(d.K / d.index_price); d["w"] = d.amount * d.index_price
    return d

def atm30(d, band):
    a = d[(d.mny.abs() <= band) & (d.iv > 5) & (d.iv < 400)]; out = {}
    for day, g in a.groupby("date"):
        e = g.groupby("exp").apply(lambda x: pd.Series(dict(iv=np.average(x.iv, weights=x.w), n=len(x), dte=x.dte.mean())), include_groups=False)
        e = e[e.n >= 5].sort_values("dte"); lo, hi = e[e.dte <= 30], e[e.dte > 30]
        if lo.empty or hi.empty: continue
        l, h = lo.iloc[-1], hi.iloc[0]
        if h.dte - l.dte > 45 or l.dte < 7: continue
        wl = (h.dte - 30) / (h.dte - l.dte)
        out[day] = np.sqrt((wl * l.iv ** 2 * l.dte + (1 - wl) * h.iv ** 2 * h.dte) / 30)
    return pd.Series(out, name="atm")

for c in ["BTC", "ETH"]:
    d = load(c); s = atm30(d, BAND)
    v = pd.read_csv(f"{DD}/dvol_{c}.csv", parse_dates=["date"]).set_index("date"); v["dvol_mid"] = (v.dvol_open + v.dvol_close) / 2
    j = pd.concat([s, v[["dvol_mid", "dvol_close"]]], axis=1, sort=True).dropna(); j["gap"] = j.dvol_mid - j.atm
    j.to_csv(f"{OUT}/gap_{c}.csv"); print(c, len(d), "trades;", len(j), "days; mean gap %.2f median %.2f" % (j.gap.mean(), j.gap.median()))
