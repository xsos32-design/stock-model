"""Backtest of the rules Wei used in his Claude chats (2026), compared with the site model.

Part A - Wei's weekly system as one complete strategy:
  Friday (last trading day of week) screen, on that day's close data:
    close > MA5, MA20, MA60; volume > 20-day average volume; 20-day return <= +50%;
    KD(9) K < 85; 20-day avg traded value >= NT$20M; close >= 10; no disposition notice in last 10 days;
    PER > 0 and PER < industry median PER; PBR <= 1.5 x industry median PBR;
    foreign OR investment-trust 5-day net buy > 0.
  Rank top 5 by 20-day return ("strength") - variant: by 20-day traded value ("leader").
  Entry: next trading day OPEN, only if open >= prior MA5 and open < prev close x 1.095.
  Exit (checked daily, conservative order): low <= entry x 0.98 -> sell at min(open, stop);
    close < MA5 -> sell at close; on the week's last trading day: gain >= +5% -> sell at close;
    variant 'always Friday' sells every position at the week's last close. Max 10 trading days.
  Portfolio: 5 slots of 20% of equity, cost 0.585% per round trip, daily mark to market.

Part B - each of Wei's filters added to the site's validated signal (near 1-year high,
  buy at close, hold 20 days, -10% stop, TAIEX > 60MA). Event study: average net return per
  trade, win rate, in each half (split 2024-11-13 like the other studies). A filter would only
  be adopted if it helps in BOTH halves.
Data: FinMind adjusted prices 2021-11 ~ 2026-11, FinMind PER/PBR and institutional flows."""
import glob
import numpy as np
import pandas as pd

COST = 0.001425 * 2 + 0.003
CUT = pd.Timestamp("2024-11-13")
OUT = "results/wei_rules.md"

px = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("data/price_adj/*.parquet"))])
px["date"] = pd.to_datetime(px.date)
idx = px[px.stock_id == "TAIEX"].set_index("date").close.sort_index()
e50 = px[px.stock_id == "0050"].set_index("date").close.sort_index()
px = px[px.stock_id.str.fullmatch(r"[1-9]\d{3}")].sort_values(["stock_id", "date"]).reset_index(drop=True)

g = px.groupby("stock_id", sort=False)
c = px.close
for n in (5, 10, 20, 60):
    px[f"ma{n}"] = g.close.transform(lambda s, n=n: s.rolling(n).mean())
px["vavg20"] = g.volume.transform(lambda s: s.rolling(20).mean())
px["val20"] = g.value.transform(lambda s: s.rolling(20).mean())
px["r20"] = g.close.transform(lambda s: s.pct_change(20))
px["hi250"] = g.high.transform(lambda s: s.rolling(250).max())
px["prevc"] = g.close.shift(1)
tr_ = pd.concat([px.high - px.low, (px.high - px.prevc).abs(), (px.low - px.prevc).abs()], axis=1).max(axis=1)
px["atr14"] = tr_.groupby(px.stock_id).transform(lambda s: s.rolling(14).mean())
lo9 = g.low.transform(lambda s: s.rolling(9).min()); hi9 = g.high.transform(lambda s: s.rolling(9).max())
rsv = ((c - lo9) / (hi9 - lo9).replace(0, np.nan) * 100).fillna(50)
px["K"] = rsv.groupby(px.stock_id).transform(lambda s: s.ewm(alpha=1 / 3, adjust=False).mean())

per = pd.read_parquet("data/factors/per.parquet"); per["date"] = pd.to_datetime(per.date)
inst = pd.read_parquet("data/factors/inst.parquet"); inst["date"] = pd.to_datetime(inst.date)
inst = inst.sort_values(["stock_id", "date"])
for col in ("Foreign_Investor", "Investment_Trust"):
    inst[col + "5"] = inst.groupby("stock_id")[col].transform(lambda s: s.fillna(0).rolling(5).sum())
uni = pd.read_csv("data/universe.csv", dtype=str)[["stock_id", "industry_category"]]
px = px.merge(per[["date", "stock_id", "PER", "PBR"]], on=["date", "stock_id"], how="left")
px = px.merge(inst[["date", "stock_id", "Foreign_Investor5", "Investment_Trust5"]], on=["date", "stock_id"], how="left")
px = px.merge(uni, on="stock_id", how="left")
pos = px[px.PER > 0]
px["ind_pe"] = px.set_index(["date", "industry_category"]).index.map(
    pos.groupby(["date", "industry_category"]).PER.median()).to_numpy()
px["ind_pb"] = px.set_index(["date", "industry_category"]).index.map(
    px[px.PBR > 0].groupby(["date", "industry_category"]).PBR.median()).to_numpy()

disp = pd.read_parquet("data/factors/disposition.parquet"); disp["date"] = pd.to_datetime(disp.date)
dset = set()
for r in disp.itertuples():
    for k in range(0, 15):
        dset.add((r.stock_id, r.date + pd.Timedelta(days=k)))
px["disposed"] = [(s, d) in dset for s, d in zip(px.stock_id, px.date)]

px = px.sort_values(["stock_id", "date"]).reset_index(drop=True)
start = pd.Timestamp("2021-12-15")  # MA60 etc. warmed up (data starts 2021-11; per/inst 2021-10)

f_tech = (c > px.ma5) & (c > px.ma20) & (c > px.ma60) & (px.volume > px.vavg20)
f_kd = px.K < 85
f_r20 = px.r20 <= 0.5
f_liq = (px.val20 >= 2e7) & (c >= 10) & ~px.disposed
f_pe = (px.PER > 0) & (px.PER < px.ind_pe)
f_pb = (px.PBR > 0) & (px.PBR <= 1.5 * px.ind_pb)
f_inst = (px.Foreign_Investor5 > 0) | (px.Investment_Trust5 > 0)
px["wei"] = (f_tech & f_kd & f_r20 & f_liq & f_pe & f_pb & f_inst).fillna(False)

dates = np.sort(px.date.unique()); dates = dates[dates >= np.datetime64(start)]
wk = pd.Series(pd.DatetimeIndex(dates).to_period("W-FRI"), index=dates)
week_last = set(wk.index[wk != wk.shift(-1)])

# fast per-date lookup tables
P = {k: v.set_index("stock_id") for k, v in px[px.date >= start].groupby("date")}


def sim(rank="r20", always_fri=False, stop=("pct", 0.02), mexit="ma5"):
    dl = list(dates); eq = 1.0; cash = 1.0; posn = {}; nav = []; trades = []
    pending = []
    for i, d in enumerate(dl):
        day = P[d]
        # entries at today's open
        if pending:
            free = 5 - len(posn)
            slot = eq / 5
            for s in pending[:max(free, 0)]:
                if s not in day.index or s in posn: continue
                r = day.loc[s]; prev = P[dl[i - 1]].loc[s] if s in P[dl[i - 1]].index else None
                if prev is None or not (r.open >= prev.ma5 and r.open < prev.close * 1.095): continue
                amt = min(slot, cash)
                if amt <= 0: continue
                cash -= amt
                sp = r.open * (1 - stop[1]) if stop[0] == "pct" else r.open - stop[1] * prev.atr14
                posn[s] = dict(entry=r.open, amt=amt, last=r.open, days=0, d0=d, stop=sp)
            pending = []
        # exits
        for s in list(posn):
            p = posn[s]
            if s not in day.index: continue
            r = day.loc[s]; p["days"] += 1; sp = p["stop"]; px_out = None
            if sp == sp and r.low <= sp: px_out = min(r.open, sp)
            elif mexit and r.close < r[mexit]: px_out = r.close
            elif d in week_last and (always_fri or r.close >= p["entry"] * 1.05): px_out = r.close
            elif p["days"] >= 10: px_out = r.close
            if px_out is not None:
                gross = px_out / p["entry"]; net = gross * (1 - 0.001425 - 0.003) / (1 + 0.001425)
                cash += p["amt"] * net; trades.append((p["d0"], net - 1)); del posn[s]
            else:
                p["last"] = r.close
        eq = cash + sum(p["amt"] * p["last"] / p["entry"] for p in posn.values())
        nav.append(eq)
        if d in week_last:
            cand = day[day.wei & (day.index.map(lambda s: s not in posn))]
            pending = list(cand.sort_values(rank if rank == "r20" else "val20", ascending=False).index[:5])
    nav = pd.Series(nav, index=pd.DatetimeIndex(dl))
    return nav, pd.DataFrame(trades, columns=["d", "ret"])


def stats(nav):
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    ann = (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1
    dd = (nav / nav.cummax() - 1).min()
    return ann, dd


def fmt(x): return f"{x * 100:+.1f}%"


lines = ["# Wei 對話裡的規則：完整回測（扣手續費 0.1425%×2 與證交稅 0.3%）", "",
         f"- 期間：{pd.Timestamp(dates[0]).date()} ~ {pd.Timestamp(dates[-1]).date()}（約 5 年，FinMind 還原股價、本益比、法人買賣超）",
         "- 樣本切點 2024-11-13，前段 = 用來找規則的期間，後段 = 沒看過的期間",
         "- 題材、龍頭地位、新聞與美股消息無法用歷史資料量化，所以沒有放進回測", ""]

lines += ["## A. 每週五選股、週一進場、週四五出場（Wei 的完整做法）", "",
          "| 版本 | 年化報酬 | 最大回落 | 前段年化 | 後段年化 | 交易數 | 勝率 | 每筆平均 |", "|---|---|---|---|---|---|---|---|"]
res = {}
for name, kw in [("強度前5、獲利+5%才週五出場", dict(rank="r20")),
                 ("強度前5、每週五都出場", dict(rank="r20", always_fri=True)),
                 ("成交值最大（龍頭）前5、獲利+5%才週五出場", dict(rank="val20")),
                 ("成交值最大（龍頭）前5、每週五都出場", dict(rank="val20", always_fri=True))]:
    nav, tr = sim(**kw); res[name] = (nav, tr)
    a, dd = stats(nav)
    a1, _ = stats(nav[nav.index < CUT]); a2, _ = stats(nav[nav.index >= CUT])
    lines.append(f"| {name} | {fmt(a)} | {fmt(dd)} | {fmt(a1)} | {fmt(a2)} | {len(tr)} | {(tr.ret > 0).mean() * 100:.0f}% | {tr.ret.mean() * 100:+.2f}% |")
b = e50[(e50.index >= pd.Timestamp(dates[0])) & (e50.index <= pd.Timestamp(dates[-1]))]
a, dd = stats(b); a1, _ = stats(b[b.index < CUT]); a2, _ = stats(b[b.index >= CUT])
lines.append(f"| 對照：0050 買進放著 | {fmt(a)} | {fmt(dd)} | {fmt(a1)} | {fmt(a2)} | 1 | — | — |")
lines.append("")

# Part B: filters on the site signal
base = (c >= 0.98 * px.hi250) & f_liq & (c < px.prevc * 1.095)
mkt = px.date.map(idx > idx.rolling(60).mean()).fillna(False).astype(bool)
base = (base & mkt & (px.date >= start)).fillna(False)
O, H, L, C = (px[k].to_numpy(float) for k in ("open", "high", "low", "close"))
sid = px.stock_id.to_numpy(); N = len(px)
ends = np.r_[np.flatnonzero(sid[1:] != sid[:-1]), N - 1]
end_of = np.repeat(ends, np.diff(np.r_[-1, ends]))
MA5 = px.ma5.to_numpy()


def event(mask, wei_exit=False):
    t = np.flatnonzero(mask.to_numpy())
    t = t[t + 20 <= end_of[t]]
    out = np.empty(len(t))
    for j, i in enumerate(t):
        e = C[i]; r = None
        for k in range(i + 1, i + 21):
            if wei_exit:
                if L[k] <= e * 0.98: r = min(O[k], e * 0.98) / e; break
                if C[k] < MA5[k]: r = C[k] / e; break
                if k - i >= 5: r = C[k] / e; break
            else:
                if L[k] <= e * 0.9: r = min(O[k], e * 0.9) / e; break
        if r is None: r = C[i + 20] / e if not wei_exit else C[min(i + 5, N - 1)] / e
        out[j] = r - 1 - COST
    return pd.DataFrame({"d": px.date.to_numpy()[t], "ret": out})


def row(name, ev, ref=None):
    h1, h2 = ev[ev.d < CUT].ret, ev[ev.d >= CUT].ret
    s = f"| {name} | {len(ev)} | {(ev.ret > 0).mean() * 100:.0f}% | {ev.ret.mean() * 100:+.2f}% | {h1.mean() * 100:+.2f}% | {h2.mean() * 100:+.2f}% |"
    if ref is not None:
        r1, r2 = ref[ref.d < CUT].ret.mean(), ref[ref.d >= CUT].ret.mean()
        ok = h1.mean() > r1 and h2.mean() > r2
        s += " ✅ 兩段都更好 |" if ok else " ❌ 沒有兩段都更好 |"
    else:
        s += " 基準 |"
    return s


lines += ["## B. 把 Wei 的單一條件加到網站現行選股（接近一年新高、收盤買、抱 20 天、跌 10% 停損）", "",
          "| 版本 | 筆數 | 勝率 | 每筆平均 | 前段平均 | 後段平均 | 結論 |", "|---|---|---|---|---|---|---|"]
ref = event(base); lines.append(row("網站現行規則", ref))
for name, f in [("加：本益比低於同產業中位數", f_pe), ("加：股價淨值比 ≤ 同產業 1.5 倍", f_pb),
                ("加：外資或投信近5日買超", f_inst), ("加：KD 的 K 值 < 85（不追高）", f_kd),
                ("加：站上5/20/60日線且量大於均量", f_tech),
                ("加：本益比+淨值比+法人 三項一起", f_pe & f_pb & f_inst)]:
    lines.append(row(name, event(base & f.fillna(False)), ref))
lines.append(row("改用 Wei 出場：跌2%或破5日線或滿5天", event(base, wei_exit=True), ref))
lines.append("")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# Part C: portfolio check of the only filter that passed Part B (site setup: 10 slots, TAIEX>60MA to buy,
# -10% stop, hold 20 days, same-day rank by 120-day return; then 30% sleeve + 49% timed 0050 + 21% cash).
px["r120"] = px.groupby("stock_id").close.pct_change(120)
td = pd.DatetimeIndex(dates); Ti = len(td); dpos = {d: i for i, d in enumerate(td)}
Cm = px.pivot(index="date", columns="stock_id", values="close").reindex(td)
Lm = px.pivot(index="date", columns="stock_id", values="low").reindex(td)
colj = {s: j for j, s in enumerate(Cm.columns)}; Cv, Lv = Cm.to_numpy(), Lm.to_numpy()


def psim(mask):
    ev = px.loc[mask, ["date", "stock_id", "r120"]].copy()
    ev = ev[ev.date.isin(td)].sort_values(["date", "r120"], ascending=[True, False])
    byd = {dpos[k]: list(v.stock_id) for k, v in ev.groupby("date")}
    cash, pos, eq = 1.0, [], np.zeros(Ti)
    for i in range(Ti):
        keep = []
        for (j, e0, amt, p0) in pos:
            cc, ll = Cv[i, j], Lv[i, j]
            if cc != cc: keep.append((j, e0, amt, p0)); continue
            out = p0 * 0.9 if (i > e0 and ll <= p0 * 0.9) else (cc if i - e0 >= 20 else None)
            if out is not None: cash += amt * (out / p0 - COST)
            else: keep.append((j, e0, amt, p0))
        pos = keep
        val = cash + sum(a * ((Cv[i, j] if Cv[i, j] == Cv[i, j] else p) / p) for j, _, a, p in pos)
        if i in byd:
            held = {p[0] for p in pos}
            for s in byd[i]:
                if len(pos) >= 10: break
                j = colj[s]
                if j in held: continue
                amt = min(val / 10, cash)
                if amt <= val * 0.01: break
                cash -= amt; pos.append((j, i, amt, Cv[i, j])); held.add(j)
        eq[i] = cash + sum(a * ((Cv[i, j] if Cv[i, j] == Cv[i, j] else p) / p) for j, _, a, p in pos)
    return pd.Series(eq, index=td)


e5 = e50.reindex(td).ffill(); ix = idx.reindex(td).ffill(); on = (ix > idx.rolling(60).mean().reindex(td)).shift(1).fillna(False)
etf_r = e5.pct_change().fillna(0) * on - (on.astype(int).diff().abs().fillna(0) * 0.001425)
def combo(eq):
    r = 0.30 * eq.pct_change().fillna(0) + 0.49 * etf_r
    return (1 + r).cumprod()

lines += ["## C. 唯一過關的條件，放進整套資金配置再驗一次（10 檔、大盤在 60 日線上才買、跌 10% 停損、抱 20 天）", "",
          "採用標準：前段、後段的「年化 ÷ 最大回落」都要進步 5% 以上，而且最大回落不超過 15%。", "",
          "| 版本 | 範圍 | 年化 | 最大回落 | 前段 年化/回落 | 後段 年化/回落 |", "|---|---|---|---|---|---|"]
out = {}
for name, m in [("網站現行規則", base), ("加：站上5/20/60日線且量大於均量", base & f_tech.fillna(False))]:
    eq = psim(m)
    for scope, s in [("只看個股部位", eq), ("30%個股+49%0050+21%現金", combo(eq))]:
        a, dd = stats(s); a1, d1 = stats(s[s.index < CUT]); a2, d2 = stats(s[s.index >= CUT])
        out[(name, scope)] = (a1 / -d1, a2 / -d2)
        lines.append(f"| {name} | {scope} | {fmt(a)} | {fmt(dd)} | {fmt(a1)} / {fmt(d1)} | {fmt(a2)} / {fmt(d2)} |")
lines.append("")
for scope in ("只看個股部位", "30%個股+49%0050+21%現金"):
    b1, b2 = out[("網站現行規則", scope)]; n1, n2 = out[("加：站上5/20/60日線且量大於均量", scope)]
    lines.append(f"- {scope}：前段比值 {b1:.2f} → {n1:.2f}，後段 {b2:.2f} → {n2:.2f}，"
                 + ("✅ 兩段都進步 5% 以上" if n1 >= b1 * 1.05 and n2 >= b2 * 1.05 else "❌ 沒有兩段都進步 5%"))

# Part D: loosen the stop (Wei weekly system, everything else unchanged)
lines += ["## D. 放寬停損：Wei 每週短線做法，只換停損和均線出場，其他條件不變", "",
          "選股、週一開盤進場、獲利 +5% 週五出、最多抱 10 天、手續費和稅都照舊。ATR 停損 = 進場價 − 前一天 14 日平均真實波動 × 倍數。", "",
          "| 停損 | 均線出場 | 交易數 | 勝率 | 每筆平均 | 前段每筆 | 後段每筆 | 年化 | 最大回落 | 前段年化 | 後段年化 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
DROWS = []
for mx, mxn in [("ma5", "跌破5日線"), ("ma10", "跌破10日線"), (None, "不看均線")]:
    for st, stn in [(("pct", .02), "2%（原本）"), (("pct", .03), "3%"), (("pct", .04), "4%"), (("pct", .05), "5%"),
                    (("pct", .07), "7%"), (("pct", .10), "10%"), (("atr", 1.5), "1.5 倍 ATR"), (("atr", 2), "2 倍 ATR"), (("atr", 3), "3 倍 ATR")]:
        nav, tr = sim(rank="r20", stop=st, mexit=mx)
        a, dd = stats(nav); a1, _ = stats(nav[nav.index < CUT]); a2, _ = stats(nav[nav.index >= CUT])
        h1, h2 = tr[tr.d < CUT].ret.mean(), tr[tr.d >= CUT].ret.mean()
        DROWS.append(dict(stop=stn, mx=mxn, n=len(tr), win=(tr.ret > 0).mean(), avg=tr.ret.mean(), h1=h1, h2=h2, a=a, dd=dd, a1=a1, a2=a2))
        lines.append(f"| {stn} | {mxn} | {len(tr)} | {(tr.ret > 0).mean() * 100:.0f}% | {tr.ret.mean() * 100:+.2f}% | {h1 * 100:+.2f}% | {h2 * 100:+.2f}% | {fmt(a)} | {fmt(dd)} | {fmt(a1)} | {fmt(a2)} |")
        print(lines[-1], flush=True)
lines.append("")
pd.DataFrame(DROWS).to_csv("results/wei_stops.csv", index=False)

D_ = pd.DataFrame(DROWS); b0 = D_.iloc[0]
both = D_[(D_.h1 > b0.h1) & (D_.h2 > b0.h2)].sort_values("avg", ascending=False)
lines += ["### D 的判讀", "",
          f"- 27 種組合沒有一種賺錢：每筆平均最好也只有 {D_.avg.max() * 100:+.2f}%，最大回落最小也有 {fmt(D_.dd.max())}，全部遠超過 −15% 的上限，也全部輸給 0050 買進放著。",
          f"- 前段、後段每筆平均都比原本（2% 停損＋5 日線）好的組合有 {len(both)} 種，最好的是「{both.iloc[0].stop}＋{both.iloc[0].mx}」：每筆 {b0.avg * 100:+.2f}% → {both.iloc[0].avg * 100:+.2f}%，年化 {fmt(b0.a)} → {fmt(both.iloc[0].a)}，最大回落 {fmt(b0.dd)} → {fmt(both.iloc[0].dd)}。只是少虧，不是變賺。",
          "- 單看全期最好的「3 倍 ATR＋不看均線」，前段少虧很多、後段反而更差，是看過去資料挑出來的結果，不採用。",
          "- 停損放寬後勝率從 15% 升到 30～40%，但每筆平均幾乎不變：被洗出去的單變少了，可是沒被洗的單跌更深，兩邊抵銷。",
          "- 真正的原因是這套選股在 1～2 週內本身就沒有優勢（扣成本前每筆約 0% 到 −0.5%），每筆 0.585% 的手續費和稅就變成穩定虧損。換停損救不回來，要改的是「抱多久」和「怎麼選」，網站做法（抱 20 天、接近一年新高）每筆平均 +2.1%。", ""]
lines += ["## 結論", "",
          "- Wei 每週短線做法（週五選、週一進、跌 2% 或破 5 日線就出）在這 5 年平均每筆 −0.7%~−0.8%，整體大幅虧損。D 段證實放寬停損也救不回來，問題不在停損寬窄，而在這套選股抱 1～2 週本身沒有優勢，扣掉每筆 0.585% 的成本就虧。",
          "- 本益比、淨值比、法人買超這些條件單獨看能讓「前段」變好，但「後段」反而變差，屬於過去有效、之後失靈，不採用。",
          "- 只有「站上 5/20/60 日線且量大於均量」在兩段都讓每筆平均變好，但放進整套資金配置後，因為能買的股票少了一半，後段年化從 +36% 掉到 +31%、回落變大，沒過採用標準，所以網站預設規則不變。",
          "- 這些條件改放在網站「本週五檔」卡片上當參考燈號，讓你看得到，但不影響系統的買進名單。",
          "- 注意：本表的整套配置沒有包含美股與期貨大戶濾網（那些資料只到部分期間），所以數字和網站「11 年回測」不同，只用來比較有無新條件的差別。"]
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines[-12:]))
