"""Evaluation of the eleven-model forecasts: accuracy, MCS, DVOL-priced variance-swap ladder, regime (H3) and H4 tests,
and the measured DVOL-vs-ATM gap on the period for which Deribit trade data are available.
Usage: python3 evaluate_full.py FC_DIR OUT_DIR [GAP_DIR]"""
import numpy as np, pandas as pd, sys, json, statsmodels.api as sm
from scipy import stats as sps
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from stats import *
FC, OUT = sys.argv[1], sys.argv[2]; GAP = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
MODE = sys.argv[4] if len(sys.argv) > 4 else "main"   # main: eleven models + linear stacks (n=1,714); dvolin: adds HAR+DVOL (needs 150 days of DVOL history)
START = pd.Timestamp("2021-03-24"); END = pd.Timestamp("2025-12-01")
ELEVEN = ["Naive", "HAR-RV", "GARCH", "GJR", "MS-GJR", "GRU", "TDNN", "GRU-GJR", "TDNN-GJR", "GRU-MS-GJR", "TDNN-MS-GJR"]
EXTRA = ["GRU-GJR (linear)", "TDNN-GJR (linear)", "GRU-MS-GJR (linear)", "TDNN-MS-GJR (linear)"] + (["HAR+DVOL"] if MODE == "dvolin" else [])
MARKET = ["DVOL"]
res = {}


def maxdd(r):
    c = np.cumsum(r); return float(np.max(np.maximum.accumulate(c) - c))


for a in ["BTC", "ETH"]:
    P = pd.read_csv(f"{FC}/forecasts_{a}.csv", parse_dates=["date"])
    P = P[(P.date >= START) & (P.date <= END)].dropna(subset=ELEVEN + EXTRA + MARKET + ["y"]).reset_index(drop=True)
    y, K = P.y.values, P.DVOL.values; n = len(P)
    ALL = MARKET + ELEVEN + EXTRA
    L = np.column_stack([qlike(y, P[m].values) for m in ALL])
    acc = pd.DataFrame({"model": ALL, "QLIKE": L.mean(0), "RMSE": [np.sqrt(np.mean((P[m] - y) ** 2)) for m in ALL], "bias": [np.mean(P[m] - y) for m in ALL]})
    ih = ALL.index("HAR-RV"); dm = [dm_test(L[:, i], L[:, ih]) if m != "HAR-RV" else (np.nan, np.nan) for i, m in enumerate(ALL)]
    acc["DM_t_vs_HAR"] = [x[0] for x in dm]; acc["DM_p"] = [x[1] for x in dm]
    pv, log = mcs(L, ALL); acc["MCS_p"] = [pv[m] for m in ALL]; acc["in_90_set"] = acc.MCS_p >= 0.10
    acc.to_csv(f"{OUT}/{a}_accuracy_mcs.csv", index=False); pd.DataFrame(log).to_csv(f"{OUT}/{a}_mcs_steps.csv", index=False)
    s = acc.sort_values("QLIKE"); inm = s.in_90_set.values
    consistent = bool(np.argmax(~inm) >= inm.sum()) if (~inm).any() else True

    # ---------------- trading on the DVOL-priced variance-swap ladder
    def ladder(w, c):
        pi = w * (K ** 2 - y ** 2) / (2 * K) - c * np.abs(w)
        s_ = np.zeros(n); s_[30:] = pi[:-30] / 30; return s_[30:]
    gap = K - P.rv30_trailing.values
    mean_gap = pd.Series(np.maximum(gap, 0)).rolling(365, min_periods=60).mean().shift(30).bfill().values
    rows = []; HARR = {}; HYB = ["GRU-GJR", "TDNN-GJR", "GRU-MS-GJR", "TDNN-MS-GJR"]
    def tstat_nw(r, lags=30):
        r = np.asarray(r, float); n_ = len(r); e_ = r - r.mean(); v = e_ @ e_ / n_
        for l in range(1, lags + 1): v += 2 * (1 - l / (lags + 1)) * (e_[l:] @ e_[:-l]) / n_
        return r.mean() / np.sqrt(v / n_)
    def ci(r, B=3000):
        idx = block_idx(len(r), B, 30, np.random.default_rng(5)); m_ = np.array([r[i].mean() for i in idx]) * 365
        return np.percentile(m_, [2.5, 97.5])
    for c in [0.0, 0.5]:
        base = ladder(np.ones(n), c)
        rows.append(dict(cost_volpts=c, model="-", strategy="always_short", ann_mean=base.mean() * 365, sharpe_nw=sharpe_nw(base), t_nw=tstat_nw(base), exposure=1.0, maxdd=maxdd(base), p_vs_short=np.nan))
        for m in ELEVEN[1:] + EXTRA[:4] + (["HAR+DVOL"] if MODE == "dvolin" else []):
            f = P[m].values; sp = K - f
            strat = {"switch": np.where(sp > 0, 1., -1.), "short_or_flat": (sp > 0).astype(float),
                     "sized": np.nan_to_num(np.minimum(2, np.maximum(sp, 0) / np.where(mean_gap > 1e-6, mean_gap, np.nan)).clip(0), nan=1.0)}
            for k, w in strat.items():
                r = ladder(w, c)
                rows.append(dict(cost_volpts=c, model=m, strategy=k, ann_mean=r.mean() * 365, sharpe_nw=sharpe_nw(r), t_nw=tstat_nw(r), exposure=float(np.mean(np.abs(w))),
                                 share_short=float(np.mean(w > 0)), maxdd=maxdd(r), p_vs_short=sharpe_diff_pvalue(r, base) if c == 0.5 else np.nan,
                                 p_vs_har=(sharpe_diff_pvalue(r, HARR[(c, k)]) if (c == 0.5 and m in HYB) else np.nan), ci_lo=ci(r)[0], ci_hi=ci(r)[1]))
                if m == "HAR-RV": HARR[(c, k)] = r
    T = pd.DataFrame(rows)
    for k in ["switch", "short_or_flat", "sized"]:
        msk = (T.cost_volpts == 0.5) & (T.strategy == k); T.loc[msk, "holm_p"] = holm(T.loc[msk, "p_vs_short"].values)
        mh = msk & T.model.isin(HYB); T.loc[mh, "holm_p_vs_har"] = holm(T.loc[mh, "p_vs_har"].values)
    T.to_csv(f"{OUT}/{a}_trading.csv", index=False)

    # ---------------- H3: does the regime layer lower loss in turbulent markets?  (turbulent market = trailing 30-day vol in its top quartile, ex ante)
    d0 = pd.read_csv(f"{FC}/../../data/panel_{a}.csv", parse_dates=["date"]).set_index("date")
    def top(s): return (s > s.rolling(365, min_periods=120).quantile(.75).shift(1)).where(s.rolling(365, min_periods=120).quantile(.75).shift(1).notna())
    defs = {"trailing volatility": top(d0.rv30_trailing).reindex(P.date).values, "DVOL": top(d0.dvol_close).reindex(P.date).values,
            "model state (P>0.5)": (P.P_turb.values > .5).astype(float)}
    h3 = []
    for dn, tb in defs.items():
        okq = ~pd.isna(tb); tm = tb[okq].astype(float)
        for a_, b_ in [("MS-GJR", "GJR"), ("GRU-MS-GJR", "GRU-GJR"), ("TDNN-MS-GJR", "TDNN-GJR")]:
            dl = (qlike(y, P[a_].values) - qlike(y, P[b_].values))[okq]
            r_ = sm.OLS(dl, np.c_[1 - tm, tm]).fit(cov_type="HAC", cov_kwds={"maxlags": 29})
            h3.append(dict(definition=dn, comparison=f"{a_} - {b_}", share_turbulent=tm.mean(), d_calm=r_.params[0], p_calm=r_.pvalues[0], d_turb=r_.params[1], p_turb=r_.pvalues[1]))
    h3 = pd.DataFrame(h3); h3["p_turb_one_sided_gain"] = np.where(h3.d_turb < 0, h3.p_turb / 2, 1 - h3.p_turb / 2); h3["holm_gain"] = holm(h3.p_turb_one_sided_gain.values)
    h3.to_csv(f"{OUT}/{a}_h3.csv", index=False)
    # is the model's turbulent state a turbulent market?
    pt = P.P_turb.values; fwd_hi = (y > np.median(y)).astype(int)
    auc = float(sps.mannwhitneyu(pt[fwd_hi == 1], pt[fwd_hi == 0]).statistic / (np.sum(fwd_hi == 1) * np.sum(fwd_hi == 0)))
    state = dict(corr_Pturb_fwdvol=float(np.corrcoef(pt, y)[0, 1]), corr_Pturb_trailing=float(np.corrcoef(pt, P.rv30_trailing.values)[0, 1]),
                 auc_Pturb_fwd_above_median=auc, mean_Pturb=float(pt.mean()), mean_fwdvol_Pturb_gt_half=float(y[pt > .5].mean()) if (pt > .5).any() else None,
                 mean_fwdvol_Pturb_le_half=float(y[pt <= .5].mean()), share_Pturb_gt_half=float(np.mean(pt > .5)))

    # ---------------- H4: statistical rank vs economic rank
    h4 = []
    for k in ["switch", "short_or_flat", "sized"]:
        t = T[(T.cost_volpts == 0.5) & (T.strategy == k) & (T.model.isin(ELEVEN[1:]))]
        ql = acc.set_index("model").QLIKE.reindex(t.model).values
        rho, p = sps.spearmanr(ql, t.sharpe_nw.values); h4.append(dict(strategy=k, rho=rho, p=p, n=len(t)))
    pd.DataFrame(h4).to_csv(f"{OUT}/{a}_h4.csv", index=False)

    # ---------------- DVOL vs traded (ATM) implied volatility on the Deribit-trade subsample
    atm = None
    if GAP:
        g = pd.read_csv(f"{GAP}/gap_{a}.csv", index_col=0, parse_dates=True)
        S = P.set_index("date").join(g[["atm", "dvol_mid"]], how="inner").dropna(subset=["atm", "y"])
        yy = S.y.values; Kd = S.DVOL.values; Ka = S.atm.values
        def lad(K_, w, c):
            pi = w * (K_ ** 2 - yy ** 2) / (2 * K_) - c * np.abs(w); s_ = np.zeros(len(yy)); s_[30:] = pi[:-30] / 30; return s_[30:]
        gp = (S.dvol_mid - S.atm)
        atm = dict(n=len(S), start=str(S.index.min().date()), end=str(S.index.max().date()),
                   gap_mean=float(gp.mean()), gap_median=float(gp.median()), gap_sd=float(gp.std()), share_pos=float((gp > 0).mean()),
                   corr_dvol_atm=float(np.corrcoef(S.dvol_mid, S.atm)[0, 1]),
                   premium_dvol=float((S.DVOL - S.y).mean()), premium_atm=float((S.atm - S.y).mean()),
                   qlike_dvol=float(qlike(yy, S.DVOL.values).mean()), qlike_atm=float(qlike(yy, Ka).mean()), qlike_har=float(qlike(yy, S["HAR-RV"].values).mean()),
                   short_ann_dvol_priced=float(lad(Kd, np.ones(len(yy)), 0).mean() * 365), short_ann_atm_priced=float(lad(Ka, np.ones(len(yy)), 0).mean() * 365))
    res[a] = dict(n=n, start=str(P.date.iloc[0].date()), end=str(P.date.iloc[-1].date()), mcs_consistent=consistent, regime_state=state, atm_subsample=atm,
                  qlike_best_model=str(acc[acc.model.isin(ELEVEN)].sort_values("QLIKE").model.iloc[0]))
    print(a, n, "MCS consistent:", consistent)
json.dump(res, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
