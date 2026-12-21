"""共用回測骨架：網站模型（個股30% + 0050 49% + 現金），exec 後提供 px, build(), sim3(), blend(), st(), BASE_ON, SPLIT"""
import sys, numpy as np, pandas as pd
D = "/home/claude/data"
sys.argv = ["x", f"{D}/old/price_adj,{D}/price_adj,{D}/etf", f"{D}/old/factors/disposition.parquet,{D}/factors/disposition.parquet", "/tmp/_r.md"]
exec(open("scripts/risk_opt.py").read().split("GRID = dict")[0])
REVF = [f"{D}/old/factors/revenue.parquet", f"{D}/factors/revenue.parquet"]; FINF = [f"{D}/old/factors/fin.parquet", f"{D}/factors/fin.parquet"]; MK = f"{D}/market"
g = px.groupby("stock_id")
rev = pd.concat([pd.read_parquet(f) for f in REVF]).drop_duplicates(["stock_id", "revenue_year", "revenue_month"], keep="last")
rev = rev.sort_values(["stock_id", "revenue_year", "revenue_month"]); rev["ym"] = rev.revenue_year * 12 + rev.revenue_month
ly = rev[["stock_id", "ym", "revenue"]].assign(ym=lambda x: x.ym + 12).rename(columns={"revenue": "rly"})
rv = rev.merge(ly, on=["stock_id", "ym"], how="left"); gr = rv.groupby("stock_id")
rv["yoy"] = rv.revenue / rv.rly - 1
rv["yoy3"] = gr.revenue.transform(lambda s: s.rolling(3).sum()) / gr.rly.transform(lambda s: s.rolling(3).sum()) - 1
rv["acc"] = rv.yoy3 > rv.groupby("stock_id").yoy3.shift(3)
rv["avail"] = pd.to_datetime(rv.date) + pd.Timedelta(days=10)
fin = pd.concat([pd.read_parquet(f) for f in FINF]).drop_duplicates(["stock_id", "date"], keep="last")
fin["date"] = pd.to_datetime(fin.date); fin = fin.sort_values(["stock_id", "date"])
fin["gm"] = fin.GrossProfit / fin.Revenue; fin["gm_up"] = fin.gm > fin.groupby("stock_id").gm.shift(4)
dl = {3: (5, 15), 6: (8, 14), 9: (11, 14), 12: (3, 31)}
fin["avail"] = [pd.Timestamp(d.year + (d.month == 12), *dl[d.month]) + pd.Timedelta(days=1) if d.month in dl else pd.NaT for d in fin.date]
def asof(df, cols_):
    global px
    df = df.dropna(subset=["avail"]).sort_values("avail")[["stock_id", "avail"] + cols_]
    px = px.sort_values("date")
    px = pd.merge_asof(px, df, left_on="date", right_on="avail", by="stock_id", direction="backward").drop(columns="avail")
asof(rv, ["yoy", "yoy3", "acc"]); asof(fin, ["gm_up"])
px = px.sort_values(["stock_id", "date"]).reset_index(drop=True)
px["score"] = ((px.yoy > .2).astype(int) + (px.yoy3 > .15) + (px.acc == True) + (px.gm_up == True) + (px.r120 > .3))
def piv(col): return px.pivot(index="date", columns="stock_id", values=col).reindex(tdates)[list(C.columns)].to_numpy()
lt = pd.read_parquet(f"{MK}/TaiwanFuturesOpenInterestLargeTraders_TX.parquet"); lt = lt[lt.contract_type == "all"]
lt["date"] = pd.to_datetime(lt.date); lt = lt.drop_duplicates("date").set_index("date").sort_index()
net = (lt.buy_top10_specific_open_interest - lt.sell_top10_specific_open_interest).astype(float)
pcn = net.rolling(250, min_periods=120).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
BIG = (pcn < 0.2).reindex(tdates, method="ffill").shift(1).fillna(False).astype(bool).to_numpy()
BASE_ON = REG["a"] & ~BIG
base_sig = (px.close >= 0.98 * px.hi250) & (px.val20 >= 2e7) & (px.close >= 10) & (px.close < px.prevc * 1.095) & ~px.disposed & px.date.isin(tdates)
def build(mask=None, rank=("score", "r120")):
    m = base_sig if mask is None else base_sig & mask.fillna(False)
    ev = px.loc[m, ["date", "stock_id"] + list(rank)].copy(); ev["d"] = ev.date.map(di)
    ev = ev.sort_values(["d"] + list(rank), ascending=[True] + [False] * len(rank), na_position="last")
    return {k: list(v.stock_id) for k, v in ev.groupby("d")}
def sim3(byd, on, hold=20, stop=-0.10, slots=10):
    cash, pos, eq, trades = 1.0, [], np.zeros(T), []
    for i in range(T):
        keep = []
        for p in pos:
            j, e0, amt, px0 = p; c, l = Cv[i, j], Lv[i, j]
            if c != c: keep.append(p); continue
            out = None
            if i > e0 and l == l and l <= px0 * (1 + stop): out = px0 * (1 + stop)
            elif i - e0 >= hold: out = c
            if out is not None: r = out / px0 - 1 - COST; cash += amt * (1 + r); trades.append(r)
            else: keep.append(p)
        pos = keep
        mv = lambda p: p[2] * ((Cv[i, p[0]] if Cv[i, p[0]] == Cv[i, p[0]] else p[3]) / p[3])
        val = cash + sum(mv(p) for p in pos)
        if on[i] and i in byd:
            held = {p[0] for p in pos}
            for s_ in byd[i]:
                if len(pos) >= slots: break
                j = cols[s_]
                if j in held: continue
                amt = min(val / slots, cash)
                if amt <= val * 0.01: break
                cash -= amt; pos.append((j, i, amt, Cv[i, j])); held.add(j)
        eq[i] = cash + sum(mv(p) for p in pos)
    return pd.Series(eq, index=tdates), np.array(trades)
r50 = etf.reindex(tdates).ffill().pct_change().fillna(0)
def blend(eq, on50):
    sr = eq.pct_change().fillna(0); o = pd.Series(on50, index=tdates).shift(1).fillna(False).astype(bool)
    sw = o.astype(int).diff().abs().fillna(0); return 0.3 * sr + 0.49 * (r50 * o - sw * 0.00385 / 2)
def st(x):
    q = (1 + x).cumprod(); yrs = (q.index[-1] - q.index[0]).days / 365.25
    cg = q.iloc[-1] ** (1 / yrs) - 1; md = (q / q.cummax() - 1).min(); return cg, md, cg / abs(md)
SPLIT = pd.Timestamp("2021-01-01")
def report(name, byd, on=None):
    on = BASE_ON if on is None else on
    eq, tr = sim3(byd, on); x = blend(eq, on); f, a, b = st(x), st(x[:SPLIT - pd.Timedelta(days=1)]), st(x[SPLIT:])
    print(f"{name} | {f[0]:+.1%} | {f[1]:.1%} | {a[0]:+.1%}/{a[1]:.1%} cal {a[2]:.2f} | {b[0]:+.1%}/{b[1]:.1%} cal {b[2]:.2f} | win {(tr>0).mean():.0%} n {len(tr)}", flush=True)
    return dict(name=name, cagr=f[0], mdd=f[1], a_cal=a[2], b_cal=b[2], a=a, b=b, win=(tr > 0).mean())
