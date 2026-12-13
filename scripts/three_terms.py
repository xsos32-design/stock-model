"""Short / medium / long term plans for Wei (asked 2026-12-13: 綜合所有心法給我短中長期的勝率、獲利高的方式).
Reuses the data preparation and signal helpers of select_test.py (same 5-year data, same costs).
Grid fixed in advance from earlier evidence (wei_rules.md, select_test.md); no parameter search.
  short  : Friday pick, Monday open entry, hold 10 trading days (2 weeks)   - Wei's weekly rhythm
  medium : pick and buy at the close any day, hold 20 trading days (1 month) - the site's current model
  long   : pick and buy at the close any day, hold 60 / 120 trading days (3 / 6 months)
All: 10 slots of 1/10 equity, ranked by 120-day return, liquid, not disposed, not limit-up, TAIEX > 60MA.
Win-rate-first variant: sell early once a position is +10% (short) / +20% (medium) / +30% (long).
Full account: 30% stocks + 49% 0050 (held only while TAIEX > 60MA) + 21% cash, as on the site."""
import numpy as np, pandas as pd
src = open("scripts/select_test.py").read().split("# 1. market gate")[0]
exec(src)
OUT = "results/three_terms.md"
C["rev20"] = C["rev20"]; C["nothot30"] = (px.r20 <= 0.3).fillna(False).to_numpy()


def psim2(S, H, at_close, stop=0.10, tp=None):
    cash, pos, eq, trades = 1.0, [], np.zeros(Ti), []
    pend = []
    def mark(i):
        return cash + sum(a * ((Cl[i, j] if Cl[i, j] == Cl[i, j] else p) / p) for j, _, a, p in pos)
    def buy(i, order, price):
        nonlocal cash
        val = mark(i if at_close else max(i - 1, 0)); held = {p[0] for p in pos}
        for j in order:
            if len(pos) >= 10: break
            pr = price[i, j]
            if j in held or pr != pr: continue
            amt = min(val / 10, cash)
            if amt <= val * 0.01: break
            cash -= amt; pos.append((j, i, amt, pr)); held.add(j)
    for i in range(Ti):
        if pend: buy(i, pend, O); pend = []
        keep = []
        for (j, e0, amt, p0) in pos:
            cc, ll, oo, hh = Cl[i, j], Lw[i, j], O[i, j], H_[i, j]
            if cc != cc: keep.append((j, e0, amt, p0)); continue
            out = None
            started = i > e0 or not at_close
            if started and ll <= p0 * (1 - stop): out = min(oo if oo == oo else p0, p0 * (1 - stop))
            elif started and tp and hh >= p0 * (1 + tp): out = max(oo if oo == oo else 0, p0 * (1 + tp))
            elif i - e0 >= H: out = cc
            if out is not None:
                r = out / p0 - 1 - COST; cash += amt * (1 + r); trades.append((td[e0], r))
            else: keep.append((j, e0, amt, p0))
        pos = keep
        if S[i].any():
            js = np.flatnonzero(S[i]); r = R120[i, js]; r = np.where(r == r, r, -9)
            order = list(js[np.argsort(-r)])
            if at_close: buy(i, order, Cl)
            else: pend = order
        eq[i] = mark(i)
    return pd.Series(eq, index=td), pd.DataFrame(trades, columns=["d", "ret"])


def halves(nav):
    a1, d1 = stats(nav[nav.index < CUT]); a2, d2 = stats(nav[nav.index >= CUT]); return a1, d1, a2, d2
GRID = [
    # term, label, keys, every_day, at_close, H, tp
    ("短期", "一年新高（網站條件）", ["nh250"], False, False, 10, None),
    ("短期", "一年新高＋營收年增20%", ["nh250", "rev20"], False, False, 10, None),
    ("短期", "一年新高＋營收年增20%，賺10%先賣", ["nh250", "rev20"], False, False, 10, 0.10),
    ("短期", "60日漲幅前10%＋營收年增20%", ["mom60", "rev20"], False, False, 10, None),
    ("短期", "60日漲幅前10%＋營收年增20%，賺10%先賣", ["mom60", "rev20"], False, False, 10, 0.10),
    ("中期", "一年新高（網站現行做法）", ["nh250"], True, True, 20, None),
    ("中期", "一年新高，賺20%先賣", ["nh250"], True, True, 20, 0.20),
    ("中期", "一年新高＋營收年增20%", ["nh250", "rev20"], True, True, 20, None),
    ("中期", "一年新高＋營收年增20%，賺20%先賣", ["nh250", "rev20"], True, True, 20, 0.20),
    ("中期", "60日漲幅前10%＋營收年增20%", ["mom60", "rev20"], True, True, 20, None),
    ("長期", "一年新高，抱3個月", ["nh250"], True, True, 60, None),
    ("長期", "一年新高＋營收年增20%，抱3個月", ["nh250", "rev20"], True, True, 60, None),
    ("長期", "一年新高＋營收年增20%，抱3個月，賺30%先賣", ["nh250", "rev20"], True, True, 60, 0.30),
    ("長期", "一年新高＋營收年增20%，抱6個月", ["nh250", "rev20"], True, True, 120, None),
    ("長期", "營收年增20%且月增，抱3個月", ["rev20m"], True, True, 60, None),
    ("長期", "一年新高＋營收年增20%，抱3個月，停損放寬到20%", ["nh250", "rev20"], True, True, 60, None, 0.20),
]
fmt = lambda x: f"{x * 100:+.1f}%"
rows = []
NAV = {}
for gi in GRID:
    term, label, keys, ed, ac, Hh, tp = gi[:7]; st = gi[7] if len(gi) > 7 else 0.10
    nav, tr = psim2(sig(keys, every_day=ed), Hh, ac, tp=tp, stop=st); NAV[label] = nav
    cn = combo(nav)
    a, dd = stats(nav); a1, d1, a2, d2 = halves(nav)
    ca, cdd = stats(cn); c1, cd1, c2, cd2 = halves(cn)
    t1, t2 = tr[tr.d < CUT].ret, tr[tr.d >= CUT].ret
    rows.append(dict(term=term, label=label, H=Hh, n=len(tr), win=(tr.ret > 0).mean(), avg=tr.ret.mean(),
                     win1=(t1 > 0).mean(), win2=(t2 > 0).mean(), avg1=t1.mean(), avg2=t2.mean(),
                     ann=a, dd=dd, ann1=a1, ann2=a2, cann=ca, cdd=cdd, cann1=c1, cann2=c2, cdd1=cd1, cdd2=cd2))
    print(term, label, len(tr), f"win {(tr.ret>0).mean():.0%} avg {tr.ret.mean():+.2%} ann {a:+.1%} dd {dd:+.1%} halves {a1:+.1%}/{a2:+.1%} | combo {ca:+.1%} {cdd:+.1%} {c1:+.1%}/{c2:+.1%}", flush=True)
b = e50[(e50.index >= td[0]) & (e50.index <= td[-1])]; e = e50.reindex(td).ffill()
tim = (1 + etf_r).cumprod()
for label, nav in [("0050 買進放著", b), ("0050 大盤在60日線上才抱", tim)]:
    a, dd = stats(nav); a1, d1, a2, d2 = halves(nav)
    rows.append(dict(term="對照", label=label, H=None, n=None, win=None, avg=None, win1=None, win2=None, avg1=None, avg2=None,
                     ann=a, dd=dd, ann1=a1, ann2=a2, cann=a, cdd=dd, cann1=a1, cann2=a2, cdd1=d1, cdd2=d2))
    print(label, f"{a:+.1%} {dd:+.1%} {a1:+.1%}/{a2:+.1%}")
R = pd.DataFrame(rows); R.to_csv("results/three_terms.csv", index=False)

# account size: largest stock share (with 49% timed 0050, rest cash) that kept the account's worst drop within -15%
def acct(nav, x):
    return (1 + x * nav.pct_change().fillna(0) + 0.49 * etf_r).cumprod()
SIZE = {}
for label, nav in NAV.items():
    best = None
    for x in (0.1, 0.2, 0.3, 0.4, 0.5):
        if stats(acct(nav, x))[1] >= -0.15: best = x
    SIZE[label] = best
    print("size", label, best)
R["size"] = R.label.map(SIZE)
R.to_csv("results/three_terms.csv", index=False)

# ---------- markdown report ----------
P = lambda x: "—" if x is None or pd.isna(x) else f"{x * 100:+.1f}%"
W = lambda x: "—" if x is None or pd.isna(x) else f"{x * 100:.0f}%"
L = []
L.append("# 短中長期三套做法：回測結果\n")
L.append(f"資料期間 {td[0].date()} ～ {td[-1].date()}（約 5 年），前後兩段以 {str(CUT)[:10]} 分開。")
L.append("每筆都扣掉富邦手續費（買賣各 0.1425%）＋賣出證交稅 0.3%，合計約 0.585%。停損一律 −10%（除非註明），10 檔各 5 萬。")
L.append("「股票部分」= 只看 10 檔股票的部分；「整個帳戶」= 股票 30%＋0050（大盤在 60 日線上才抱）49%＋現金 21%，也就是網站現在建議的分配。")
L.append("注意：這個 5 年測試沒有加網站的美股和期貨大戶濾網，所以最大跌幅會比網站 11 年回測（約 −13%）多幾個百分點。\n")
L.append("| 期別 | 做法 | 筆數 | 勝率 | 每筆平均 | 股票年化 | 股票最大跌 | 前段年化 | 後段年化 | 帳戶年化 | 帳戶最大跌 | 帳戶跌幅守住 −15% 時股票最多放 |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for _, r in R.iterrows():
    n = "—" if pd.isna(r.n) else int(r.n)
    sz = "—" if pd.isna(r.get("size")) else f"{int(round(r['size'] * 100))}%"
    L.append(f"| {r.term} | {r.label} | {n} | {W(r.win)} | {P(r.avg)} | {P(r.ann)} | {P(r.dd)} | {P(r.ann1)} | {P(r.ann2)} | {P(r.cann)} | {P(r.cdd)} | {sz} |")
L.append("\n「—」在最後一欄 = 就算股票只放 10%，帳戶最大跌幅還是超過 −15%。")
L.append("""
## 怎麼讀

- **勝率高 ≠ 賺得多。** 追強勢股的方法，勝率本來就只有 35～45%：大部分小賠，少數大賺把整體拉上來。加上「賺到 X% 先賣」可以把勝率拉到 45～50%，但會把大賺的那幾筆砍掉，所以總報酬變少。這就是「勝率優先」和「報酬優先」的取捨。
- **抱越久越好賺（在這 5 年）。** 同樣條件，抱 1 週幾乎打平，抱 2 週小賺，抱 1 個月、3 個月明顯賺。手續費＋稅每筆 0.585% 是固定的，抱越短越吃虧。
- **短期打不贏 0050。** 最好的短期版本（一年新高＋營收年增 20%，抱 2 週）前後兩段都賺，年化約 +12%，但 0050 買進放著同期 +28%。短期只適合想練盤感、資金小部分玩的人。
- **「60 日漲幅前 10%」後段失效**，不採用。
- **營收年增 20% 是有用的加分條件**：中期加了報酬差不多，長期加了明顯變好、跌幅變小，兩段都穩。
- **帳戶最大跌幅要守在 −15%**，這個 5 年測試裡股票只能放約 10%（其餘 0050 擇時＋現金）。網站 11 年回測有加美股與期貨濾網，30% 股票約 −13%。保守一點，用 10～20% 起步。

## 三套做法（建議版本）

| 期別 | 報酬優先 | 勝率優先 |
|---|---|---|
| 短期（約 2 週） | 一年新高＋營收年增 20%，週五收盤後選、週一開盤買，抱 10 個交易日，跌 10% 停損 | 同左，但漲 10% 就先賣 |
| 中期（約 1 個月） | 網站現行：一年新高，13:25～13:30 收盤價買，抱 20 個交易日，跌 10% 停損 | 同左，但漲 20% 就先賣 |
| 長期（約 3 個月） | 一年新高＋營收年增 20%，收盤價買，抱 60 個交易日，跌 10% 停損 | 同左，但停損放寬到 20%（勝率約 49%） |

都只在大盤（加權指數）站在 60 日線上時買新股票。這不是投資建議，過去不代表未來。
""")
open("results/three_terms.md", "w").write("\n".join(L))
print("wrote results/three_terms.md")
