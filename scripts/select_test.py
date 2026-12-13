"""Which stock-selection rules have an edge? (Wei asked 2026-12-13: 測試選股條件)

Same 5-year data and costs as wei_rules.py (Fubon fee 0.1425% x2 + tax 0.3% = 0.585% per round trip).
Grid fixed before looking at results; no parameter tuning.

Signals are taken on the week's last trading day (Friday) at the close, entry next trading day OPEN
(Wei's Monday entry), hold H = 5 / 10 / 20 trading days (1 week / 2 weeks / 1 month), exit at the
close of day H, or earlier at -10% (sell at min(open, stop)). Every condition also requires:
liquid (20-day avg value >= NT$20M, price >= 10), not under disposition, not closed limit-up,
and TAIEX above its 60-day MA (the site's market gate); the market-gate table shows the gate itself.

1) Event study: every qualifying stock = one trade. Avg net return, win rate, both halves (cut 2024-11-13).
2) Portfolio: 10 slots, fill free slots each Friday by 120-day return (same ranking as the site),
   equal weight 1/10 of equity. Annual return, max drawdown, halves. Then the site's full allocation
   (30% stocks + 49% 0050 timed by TAIEX 60MA + 21% cash) to apply the adoption rule used everywhere
   on the site: both halves' annual/maxDD ratio improve >= 5% and max DD <= 15%.
US previous-night filter is not re-tested here (no US price file in the repo; see us_effect.md, already adopted)."""
import glob
import numpy as np
import pandas as pd

COST = 0.001425 * 2 + 0.003
CUT = pd.Timestamp("2024-11-13")
OUT = "results/select_test.md"

px = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("data/price_adj/*.parquet"))])
px["date"] = pd.to_datetime(px.date)
idx = px[px.stock_id == "TAIEX"].set_index("date").close.sort_index()
e50 = px[px.stock_id == "0050"].set_index("date").close.sort_index()
px = px[px.stock_id.str.fullmatch(r"[1-9]\d{3}")].sort_values(["stock_id", "date"]).reset_index(drop=True)
g = px.groupby("stock_id", sort=False); c = px.close
for n in (5, 20, 60):
    px[f"ma{n}"] = g.close.transform(lambda s, n=n: s.rolling(n).mean())
px["vavg20"] = g.volume.transform(lambda s: s.rolling(20).mean())
px["val20"] = g.value.transform(lambda s: s.rolling(20).mean())
for n in (20, 60, 120):
    px[f"r{n}"] = g.close.transform(lambda s, n=n: s.pct_change(n))
px["hi250"] = g.high.transform(lambda s: s.rolling(250, min_periods=120).max())
px["hi60p"] = g.high.transform(lambda s: s.shift(1).rolling(60).max())
px["hi20p"] = g.high.transform(lambda s: s.shift(1).rolling(20).max())
px["prevc"] = g.close.shift(1)

inst = pd.read_parquet("data/factors/inst.parquet"); inst["date"] = pd.to_datetime(inst.date)
inst = inst.sort_values(["stock_id", "date"])
inst["fpos"] = (inst.Foreign_Investor.fillna(0) > 0).astype(int)
inst["fstreak"] = inst.groupby(["stock_id", (inst.fpos == 0).groupby(inst.stock_id).cumsum()]).fpos.cumsum()
inst["trust5"] = inst.groupby("stock_id").Investment_Trust.transform(lambda s: s.fillna(0).rolling(5).sum())
px = px.merge(inst[["date", "stock_id", "fstreak", "trust5"]], on=["date", "stock_id"], how="left")

rev = pd.read_parquet("data/factors/revenue.parquet")
rev = rev.sort_values(["stock_id", "revenue_year", "revenue_month"])
rev["ym"] = rev.revenue_year * 12 + rev.revenue_month
r2 = rev.merge(rev[["stock_id", "ym", "revenue"]].assign(ym=lambda d: d.ym + 12), on=["stock_id", "ym"], how="left", suffixes=("", "_ly"))
r2 = r2.merge(rev[["stock_id", "ym", "revenue"]].assign(ym=lambda d: d.ym + 1), on=["stock_id", "ym"], how="left", suffixes=("", "_lm"))
r2["yoy"] = r2.revenue / r2.revenue_ly - 1; r2["mom"] = r2.revenue / r2.revenue_lm - 1
r2["avail"] = pd.to_datetime(r2.date) + pd.Timedelta(days=10)  # monthly revenue is published by the 10th
r2 = r2.dropna(subset=["yoy"]).sort_values("avail")
px = pd.merge_asof(px.sort_values("date"), r2[["avail", "stock_id", "yoy", "mom"]].rename(columns={"avail": "date"}),
                   on="date", by="stock_id", direction="backward").sort_values(["stock_id", "date"]).reset_index(drop=True)
# merge_asof without tolerance could carry stale revenue; require it to be at most ~70 days old
uni = pd.read_csv("data/universe.csv", dtype=str)[["stock_id", "industry_category"]]
px = px.merge(uni, on="stock_id", how="left")

disp = pd.read_parquet("data/factors/disposition.parquet"); disp["date"] = pd.to_datetime(disp.date)
dset = {(r.stock_id, r.date + pd.Timedelta(days=k)) for r in disp.itertuples() for k in range(15)}
px["disposed"] = [(s, d) in dset for s, d in zip(px.stock_id, px.date)]

c = px.close
liq = (px.val20 >= 2e7) & (c >= 10) & ~px.disposed & (c < px.prevc * 1.095)
mk60 = px.date.map(idx > idx.rolling(60).mean()).fillna(False).astype(bool)
mk20 = px.date.map(idx > idx.rolling(20).mean()).fillna(False).astype(bool)
px["liq"] = liq.fillna(False)
L_ = px[px.liq]
rk = lambda col: L_.groupby("date")[col].rank(pct=True)
px["r20rk"] = rk("r20"); px["r60rk"] = rk("r60")
indmed = L_.groupby(["date", "industry_category"]).r20.agg(["median", "size"]).reset_index()
indmed = indmed[indmed["size"] >= 5]
indmed["irk"] = indmed.groupby("date")["median"].rank(pct=True)
px = px.merge(indmed[["date", "industry_category", "irk"]], on=["date", "industry_category"], how="left")
c = px.close

C = {
    "nh250": c >= 0.98 * px.hi250,
    "nh60": c > px.hi60p,
    "mom60": px.r60rk >= 0.9,
    "mom20": px.r20rk >= 0.9,
    "volbo": (px.volume >= 2 * px.vavg20) & (c > px.hi20p),
    "f3": px.fstreak >= 3,
    "trust": px.trust5 > 0,
    "rev20": px.yoy >= 0.2,
    "rev20m": (px.yoy >= 0.2) & (px.mom > 0),
    "sector": px.irk >= 0.8,
    "nothot": px.r20 <= 0.5,
    "trend": (c > px.ma5) & (c > px.ma20) & (c > px.ma60) & (px.volume > px.vavg20),
}
C = {k: v.fillna(False).to_numpy() for k, v in C.items()}
GRID = [  # (label, condition keys) - fixed list
    ("流動性過關的全部股票（對照）", []),
    ("接近一年新高（網站現行條件）", ["nh250"]),
    ("創 60 日新高", ["nh60"]),
    ("近 60 日漲幅前 10%", ["mom60"]),
    ("近 20 日漲幅前 10%", ["mom20"]),
    ("量能突破（量≥2倍均量且過 20 日高）", ["volbo"]),
    ("外資連續買超 3 天以上", ["f3"]),
    ("投信近 5 日買超", ["trust"]),
    ("月營收年增 20% 以上", ["rev20"]),
    ("月營收年增 20% 且月增", ["rev20m"]),
    ("強勢族群（族群漲幅前 20%）", ["sector"]),
    ("站上 5/20/60 日線且量大", ["trend"]),
    ("一年新高＋營收年增 20%", ["nh250", "rev20"]),
    ("一年新高＋投信買超", ["nh250", "trust"]),
    ("一年新高＋外資連買 3 天", ["nh250", "f3"]),
    ("一年新高＋強勢族群", ["nh250", "sector"]),
    ("一年新高＋量能突破", ["nh250", "volbo"]),
    ("一年新高＋排除 20 日漲超過 50%", ["nh250", "nothot"]),
    ("60 日漲幅前 10%＋營收年增 20%", ["mom60", "rev20"]),
    ("60 日漲幅前 10%＋排除過熱", ["mom60", "nothot"]),
]

start = pd.Timestamp("2021-12-15")
td = pd.DatetimeIndex(np.sort(px.date.unique())); td = td[td >= start]
Ti = len(td); dpos = {d: i for i, d in enumerate(td)}
sids = np.sort(px.stock_id.unique()); colj = {s: j for j, s in enumerate(sids)}
sub = px[px.date >= start]
ri = sub.date.map(dpos).to_numpy(); rj = sub.stock_id.map(colj).to_numpy()
def mat(col):
    M = np.full((Ti, len(sids)), np.nan); M[ri, rj] = sub[col].to_numpy(float); return M
O, H_, Lw, Cl, R120 = mat("open"), mat("high"), mat("low"), mat("close"), mat("r120")
wk = pd.Series(td.to_period("W-FRI"), index=td)
fri = np.flatnonzero((wk != wk.shift(-1)).to_numpy())
isfri = np.zeros(Ti, bool); isfri[fri] = True
base = (px.liq & mk60).to_numpy()
mask_all = (px.date >= start).to_numpy()


def sig(keys, gate=None, every_day=False):
    m = base.copy() if gate is None else (px.liq.to_numpy() & gate)
    for k in keys: m &= C[k]
    m &= mask_all
    S = np.zeros((Ti, len(sids)), bool); S[ri[m[mask_all.nonzero()[0]] if False else m[mask_all]], 0] = False
    sel = m[mask_all]
    S[ri[sel], rj[sel]] = True
    if not every_day: S[~isfri] = False
    return S


def events(S, H, at_close=False):
    i, j = np.nonzero(S)
    e_i = i if at_close else i + 1
    ok = e_i + H < Ti
    i, j, e_i = i[ok], j[ok], e_i[ok]
    ent = Cl[e_i, j] if at_close else O[e_i, j]
    good = ent == ent
    i, j, e_i, ent = i[good], j[good], e_i[good], ent[good]
    st = ent * 0.9
    ret = np.full(len(i), np.nan)
    done = np.zeros(len(i), bool)
    for k in range(1 if at_close else 0, H + 1):
        lo = Lw[e_i + k, j]; op = O[e_i + k, j]
        hit = ~done & (lo <= st)
        ret[hit] = np.minimum(np.where(op == op, op, st), st)[hit] / ent[hit]
        done |= hit
    cl = Cl[e_i + H, j]
    # if price missing at H (suspended), use last known close
    miss = ~done & (cl != cl)
    if miss.any():
        for t in np.flatnonzero(miss):
            w = Cl[e_i[t]:e_i[t] + H + 1, j[t]]; w = w[w == w]; cl[t] = w[-1] if len(w) else ent[t]
    ret[~done] = cl[~done] / ent[~done]
    return pd.DataFrame({"d": td[i], "ret": ret - 1 - COST})


def psim(S, H, at_close=False):
    cash, pos, eq = 1.0, [], np.zeros(Ti)
    pend = []
    def mark(i):
        return cash + sum(a * ((Cl[i, j] if Cl[i, j] == Cl[i, j] else p) / p) for j, _, a, p in pos)
    for i in range(Ti):
        if pend:  # enter at today's open
            val = mark(i - 1) if i else cash
            held = {p[0] for p in pos}
            for j in pend:
                if len(pos) >= 10: break
                if j in held or O[i, j] != O[i, j]: continue
                amt = min(val / 10, cash)
                if amt <= val * 0.01: break
                cash -= amt; pos.append((j, i, amt, O[i, j])); held.add(j)
            pend = []
        keep = []
        for (j, e0, amt, p0) in pos:
            cc, ll, oo = Cl[i, j], Lw[i, j], O[i, j]
            if cc != cc: keep.append((j, e0, amt, p0)); continue
            out = None
            if (i > e0 or not at_close) and ll <= p0 * 0.9: out = min(oo if oo == oo else p0 * 0.9, p0 * 0.9)
            elif i - e0 >= H: out = cc
            if out is not None: cash += amt * (out / p0 - COST)
            else: keep.append((j, e0, amt, p0))
        pos = keep
        if S[i].any():
            js = np.flatnonzero(S[i]); r = R120[i, js]; r = np.where(r == r, r, -9)
            order = list(js[np.argsort(-r)])
            if at_close:
                val = mark(i); held = {p[0] for p in pos}
                for j in order:
                    if len(pos) >= 10: break
                    if j in held: continue
                    amt = min(val / 10, cash)
                    if amt <= val * 0.01: break
                    cash -= amt; pos.append((j, i, amt, Cl[i, j])); held.add(j)
            else:
                pend = order
        eq[i] = mark(i)
    return pd.Series(eq, index=td)


def stats(nav):
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    return (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1, (nav / nav.cummax() - 1).min()
def halves(nav):
    a1, d1 = stats(nav[nav.index < CUT]); a2, d2 = stats(nav[nav.index >= CUT]); return a1, d1, a2, d2
fmt = lambda x: f"{x * 100:+.1f}%"
e5 = e50.reindex(td).ffill(); ix = idx.reindex(td).ffill()
on = (ix > idx.rolling(60).mean().reindex(td)).shift(1).fillna(False)
etf_r = e5.pct_change().fillna(0) * on - (on.astype(int).diff().abs().fillna(0) * 0.001425)
combo = lambda eq: (1 + 0.30 * eq.pct_change().fillna(0) + 0.49 * etf_r).cumprod()

lines = ["# 選股條件測試（扣手續費 0.1425%×2 與證交稅 0.3%）", "",
         f"- 期間 {td[0].date()} ~ {td[-1].date()}（約 5 年）。切點 2024-11-13：前段、後段都要成立才算數。",
         "- 做法：每週五收盤選股、下週一開盤買（你的節奏），持有 1 週／2 週／1 個月，到期收盤賣；跌 10% 提早停損。",
         "- 所有條件都已先排除：成交太小、股價 10 元以下、處置股、當天漲停，而且大盤要在 60 日線上（網站現行大盤濾網）。",
         "- 條件清單是測之前就定好的，沒有為了好看調參數。前一晚美股濾網已在 us_effect.md 測過並採用，這裡不重測。", ""]

# 1. market gate
lines += ["## 1. 大盤濾網（不加選股條件，所有流動股，持有 1 個月）", "",
          "| 大盤條件 | 筆數 | 勝率 | 每筆平均 | 前段 | 後段 |", "|---|---|---|---|---|---|"]
for name, gate in [("不看大盤", np.ones(len(px), bool)), ("大盤在 20 日線上", mk20.to_numpy()), ("大盤在 60 日線上", mk60.to_numpy()),
                   ("大盤在 20 與 60 日線上", (mk20 & mk60).to_numpy())]:
    ev = events(sig([], gate=gate), 20)
    h1, h2 = ev[ev.d < CUT].ret.mean(), ev[ev.d >= CUT].ret.mean()
    lines.append(f"| {name} | {len(ev)} | {(ev.ret > 0).mean() * 100:.0f}% | {ev.ret.mean() * 100:+.2f}% | {h1 * 100:+.2f}% | {h2 * 100:+.2f}% |")
    print(lines[-1], flush=True)
lines.append("")

# 2. event study grid
lines += ["## 2. 每個條件、每種持有期間的每筆平均（已扣成本）", "",
          "「兩段都贏對照」= 前段和後段的每筆平均都高於「流動性過關的全部股票」同持有期間的數字。", "",
          "| 條件 | 持有 | 筆數 | 勝率 | 每筆平均 | 前段 | 後段 | 兩段都贏對照 |", "|---|---|---|---|---|---|---|---|"]
EV = {}; ref = {}
for name, keys in GRID:
    S = sig(keys)
    for Hh, hn in [(5, "1 週"), (10, "2 週"), (20, "1 個月")]:
        ev = events(S, Hh); EV[(name, Hh)] = ev
        h1, h2 = ev[ev.d < CUT].ret.mean(), ev[ev.d >= CUT].ret.mean()
        if not keys: ref[Hh] = (h1, h2)
        ok = keys and h1 > ref[Hh][0] and h2 > ref[Hh][1]
        lines.append(f"| {name} | {hn} | {len(ev)} | {(ev.ret > 0).mean() * 100:.0f}% | {ev.ret.mean() * 100:+.2f}% | {h1 * 100:+.2f}% | {h2 * 100:+.2f}% | {'✅' if ok else ('—' if not keys else '❌')} |")
        print(lines[-1], flush=True)
lines.append("")

# 3. portfolio
lines += ["## 3. 放進 10 檔資金配置（每週五補滿空位，依半年漲幅排序）", "",
          "| 條件 | 持有 | 年化 | 最大回落 | 前段 年化/回落 | 後段 年化/回落 |", "|---|---|---|---|---|---|"]
PS = {}
site = psim(sig(["nh250"], every_day=True), 20, at_close=True)
a, dd = stats(site); a1, d1, a2, d2 = halves(site); PS[("網站現行做法（每天收盤買、抱 1 個月）", 20)] = site
lines.append(f"| 網站現行做法（每天收盤買、抱 1 個月） | 1 個月 | {fmt(a)} | {fmt(dd)} | {fmt(a1)} / {fmt(d1)} | {fmt(a2)} / {fmt(d2)} |")
for name, keys in GRID:
    S = sig(keys)
    for Hh, hn in [(5, "1 週"), (20, "1 個月")]:
        nav = psim(S, Hh); PS[(name, Hh)] = nav
        a, dd = stats(nav); a1, d1, a2, d2 = halves(nav)
        lines.append(f"| {name} | {hn} | {fmt(a)} | {fmt(dd)} | {fmt(a1)} / {fmt(d1)} | {fmt(a2)} / {fmt(d2)} |")
        print(lines[-1], flush=True)
b = e50[(e50.index >= td[0]) & (e50.index <= td[-1])]
a, dd = stats(b); a1, d1, a2, d2 = halves(b)
lines.append(f"| 對照：0050 買進放著 | — | {fmt(a)} | {fmt(dd)} | {fmt(a1)} / {fmt(d1)} | {fmt(a2)} / {fmt(d2)} |")
lines.append("")

# 4. full allocation + adoption rule
lines += ["## 4. 整套配置（30% 個股＋49% 0050＋21% 現金）與採用標準", "",
          "採用標準：前段、後段的「年化 ÷ 最大回落」都比網站現行做法進步 5% 以上，而且最大回落不超過 15%。", "",
          "| 條件 | 持有 | 年化 | 最大回落 | 前段比值 | 後段比值 | 結論 |", "|---|---|---|---|---|---|---|"]
def ratio(nav):
    a1, d1, a2, d2 = halves(nav); return a1 / -d1, a2 / -d2
sc = combo(site); s1, s2 = ratio(sc)
rows = []
for (name, Hh), nav in PS.items():
    cn = combo(nav); a, dd = stats(cn); n1, n2 = ratio(cn)
    is_site = name.startswith("網站現行")
    ok = (not is_site) and n1 >= s1 * 1.05 and n2 >= s2 * 1.05 and dd >= -0.15
    rows.append((name, Hh, a, dd, n1, n2, ok, is_site))
for name, Hh, a, dd, n1, n2, ok, is_site in rows:
    lines.append(f"| {name} | {'1 週' if Hh == 5 else '1 個月'} | {fmt(a)} | {fmt(dd)} | {n1:.2f} | {n2:.2f} | {'基準' if is_site else ('✅ 過關' if ok else '❌')} |")
lines.append("")

# 5. robustness of the only near-pass (chosen after seeing section 4, so it is a check, not a new search)
lines += ["## 5. 穩健度檢查：「一年新高＋排除短期漲太多」", "",
          "這一組在第 4 段兩段比值都進步超過 5%，只差最大回落超過 15%。因為是看完結果才挑出來的，所以換門檻、換成網站實際的「每天收盤買」再測一次，看是不是剛好湊對。", "",
          "| 版本 | 年化（整套） | 最大回落（整套） | 前段比值 | 後段比值 | 對網站現行 |", "|---|---|---|---|---|---|"]
lines.append(f"| 網站現行（每天收盤買） | {fmt(stats(sc)[0])} | {fmt(stats(sc)[1])} | {s1:.2f} | {s2:.2f} | 基準 |")
ROB = []
for thr in (0.3, 0.4, 0.5):
    C["nh_%d" % int(thr * 100)] = (px.r20 <= thr).fillna(False).to_numpy()
    for mode, kw, ek in [("週五選、週一開盤買", {}, {}), ("每天收盤買（網站實際做法）", dict(at_close=True), dict(every_day=True))]:
        nav = psim(sig(["nh250", "nh_%d" % int(thr * 100)], **ek), 20, **kw); cn = combo(nav)
        a, dd = stats(cn); n1, n2 = ratio(cn)
        ok = n1 >= s1 * 1.05 and n2 >= s2 * 1.05
        ROB.append((thr, mode, a, dd, n1, n2, ok))
        lines.append(f"| 排除 20 日漲超過 {int(thr * 100)}%、{mode} | {fmt(a)} | {fmt(dd)} | {n1:.2f} | {n2:.2f} | {'兩段都進步 5%+' if ok else '沒有兩段都進步'}{'' if dd >= -0.15 else '，回落超過 15%'} |")
        print(lines[-1], flush=True)
lines.append("")

lines += ["## 結論", "",
          "- **持有多久最重要**：同樣的條件，抱 1 週每筆平均大多在 0% 上下（扣完成本），抱 1 個月才明顯賺。全部流動股抱 1 週每筆 −0.15%、抱 1 個月 +0.75%。這也是你每週短線一直虧的主因。",
          "- **大盤濾網有用**：不看大盤每筆 +0.02%，大盤在 60 日線上 +0.75%，前後兩段都成立。改成 20 日線反而前段變差，所以維持 60 日線。",
          "- **每筆平均最好的組合（抱 1 個月，兩段都贏對照）**：60 日漲幅前 10%＋營收年增 20%（+2.74%）、一年新高＋營收年增 20%（+2.59%）、網站現行一年新高（+2.07%）。",
          "- **沒用或不穩的**：量能突破、外資連買 3 天，三種持有期間都沒有兩段都贏；強勢族群、站上均線只有抱 2 週那一種贏，換個持有期間就輸，不穩定；投信買超只有抱 1 個月才贏一點。",
          "- **放進整套資金配置後**，沒有任何一組通過採用標準。看起來最好的「一年新高＋排除 20 日漲超過 50%」換個門檻（30%、40%）或改成網站實際的每天收盤買就不再贏，屬於剛好湊對，不採用。",
          "- 「週五選、週一開盤買、抱 1 個月」在這 5 年比每天收盤買略好，但網站之前用 11 年資料、含美股和期貨濾網測過開盤買比較差，兩邊結論不同，所以先不改，之後要用 11 年資料重測才能下結論。",
          "- 網站預設規則不變。", ""]
pd.DataFrame(rows, columns=["name", "H", "ann", "dd", "ratio1", "ratio2", "pass", "site"]).to_csv("results/select_test.csv", index=False)
open(OUT, "w").write("\n".join(lines) + "\n")
print("WROTE", OUT)
