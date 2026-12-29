"""Daily update for the website (runs in GitHub Actions after the TW close and again before the open).
Sources: TWSE / TPEx OpenAPI (official, free) for prices, TAIEX, revenue, income statements, disposition;
FinMind USStockPrice for the US night. Writes docs/data/*.json.
Usage: python scripts/daily_update.py [--init]"""
import os, sys, json, re, time, datetime as dt, urllib.request, urllib.parse
import numpy as np, pandas as pd

LIVE = "data/live"
DOCS = os.path.join(os.environ.get("SITE", "_site"), "data")
os.makedirs(LIVE, exist_ok=True); os.makedirs(f"{DOCS}/px", exist_ok=True)
TOKEN = os.environ.get("FINMIND_TOKEN", "")
COST = 0.001425 * 2 + 0.003
UA = {"User-Agent": "Mozilla/5.0 stock-model"}

def get(url, headers=UA, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as r:
                return json.loads(r.read().decode("utf-8-sig"))
        except Exception as e:
            print("fetch fail", url, e, flush=True); time.sleep(10 * (k + 1))
    return None

def roc(s):
    s = re.sub(r"\D", "", str(s))
    if len(s) == 8: return pd.Timestamp(s)
    if len(s) == 7: return pd.Timestamp(int(s[:3]) + 1911, int(s[3:5]), int(s[5:7]))
    return pd.NaT

def f(x):
    try: return float(str(x).replace(",", "").replace("+", ""))
    except: return np.nan

# ---------------- state: fixed research history + small append-only daily files ----------------
import glob
SITE = os.environ.get("SITE", "_site")
os.makedirs(f"{LIVE}/daily", exist_ok=True); os.makedirs(f"{LIVE}/history", exist_ok=True)
import shutil
for _f in glob.glob("docs/*.png") + glob.glob("docs/*.jpg"):   # app icons and link-preview picture used by index.html
    shutil.copy(_f, SITE)
base = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob("data/price_adj/*.parquet")) + sorted(glob.glob("data/etf/202[5-9].parquet"))])
base["date"] = pd.to_datetime(base.date)
taiex = base[base.stock_id == "TAIEX"][["date", "close"]]
SID = r"[1-9]\d{3}|00\d{2,4}[A-Z]?"   # common stocks + ETFs (ETFs: lookup/charts only, never signals)
base = base[base.stock_id.str.fullmatch(SID)]
base = base[base.date >= base.date.max() - pd.Timedelta(days=500)]
adds = [pd.read_parquet(p) for p in sorted(glob.glob(f"{LIVE}/daily/*.parquet"))]
px = pd.concat([base] + adds) if adds else base
px["date"] = pd.to_datetime(px.date)
px = px.drop_duplicates(["date", "stock_id"], keep="last")
if os.path.exists(f"{LIVE}/taiex_add.csv"):
    taiex = pd.concat([taiex, pd.read_csv(f"{LIVE}/taiex_add.csv", parse_dates=["date"])]).drop_duplicates("date", keep="last")
taiex = taiex.sort_values("date")
r0 = pd.read_parquet("data/factors/revenue.parquet"); r0["avail"] = pd.to_datetime(r0.date) + pd.Timedelta(days=10)
rev = r0[["stock_id", "revenue_year", "revenue_month", "revenue", "avail"]]
if os.path.exists(f"{LIVE}/rev_add.parquet"): rev = pd.concat([rev, pd.read_parquet(f"{LIVE}/rev_add.parquet")])
f0 = pd.read_parquet("data/factors/fin.parquet"); f0["gm"] = f0.GrossProfit / f0.Revenue
fin = f0[["date", "stock_id", "gm"]]
if os.path.exists(f"{LIVE}/fin_add.parquet"): fin = pd.concat([fin, pd.read_parquet(f"{LIVE}/fin_add.parquet")])
fin["date"] = pd.to_datetime(fin.date)
names = pd.read_csv("data/universe.csv", dtype=str).set_index("stock_id")
names = names[~names.index.duplicated()]
mkt_of = names["type"].to_dict(); name_of = names["stock_name"].to_dict(); ind_of = names["industry_category"].to_dict()
# ---------------- daily prices (TWSE + TPEx) ----------------
rows = []
tw = get("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL") or []
for x in tw:
    c = x.get("Code", "")
    if re.fullmatch(SID, c):
        rows.append(dict(date=roc(x["Date"]), stock_id=c, open=f(x["OpeningPrice"]), high=f(x["HighestPrice"]), low=f(x["LowestPrice"]),
                         close=f(x["ClosingPrice"]), volume=f(x["TradeVolume"]), value=f(x["TradeValue"])))
        name_of.setdefault(c, x.get("Name")); mkt_of.setdefault(c, "twse")
# TWSE OpenAPI STOCK_DAY_ALL lags one trading day; the main-site CSV has today's close after ~14:30
try:
    import csv, io
    _t = urllib.request.urlopen(urllib.request.Request("https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY_ALL?response=csv", headers={"User-Agent": "Mozilla/5.0"}), timeout=90).read().decode("utf-8-sig", "ignore")
    for rr in csv.reader(io.StringIO(_t)):
        if len(rr) >= 9 and re.fullmatch(SID, rr[1].strip()):
            rows.append(dict(date=roc(rr[0]), stock_id=rr[1].strip(), open=f(rr[5]), high=f(rr[6]), low=f(rr[7]), close=f(rr[8]), volume=f(rr[3]), value=f(rr[4])))
            name_of.setdefault(rr[1].strip(), rr[2].strip()); mkt_of.setdefault(rr[1].strip(), "twse")
except Exception as e:
    print("twse rwd daily failed", e)
tp = get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes") or []
for x in tp:
    c = x.get("SecuritiesCompanyCode", "")
    if re.fullmatch(SID, c):
        rows.append(dict(date=roc(x["Date"]), stock_id=c, open=f(x["Open"]), high=f(x["High"]), low=f(x["Low"]),
                         close=f(x["Close"]), volume=f(x["TradingShares"]), value=f(x["TransactionAmount"])))
        name_of.setdefault(c, x.get("CompanyName")); mkt_of.setdefault(c, "tpex")
new = pd.DataFrame(rows).dropna(subset=["date", "close"])
new = new[new.close > 0]
if len(new):
    for d, g_ in new.groupby("date"):
        fp = f"{LIVE}/daily/{d:%Y-%m-%d}.parquet"
        if os.path.exists(fp):   # merge: one market's API can fail on a later run; never drop rows already saved
            g_ = pd.concat([pd.read_parquet(fp), g_]).drop_duplicates(["date", "stock_id"], keep="last")
        g_.to_parquet(fp, index=False)
    px = pd.concat([px[~px.date.isin(new.date.unique())], new]).drop_duplicates(["date", "stock_id"], keep="last")

mi = get("https://openapi.twse.com.tw/v1/exchangeReport/MI_INDEX") or []
for x in mi:
    if x.get("指數") == "發行量加權股價指數":
        d = roc(x["日期"]); c = f(x["收盤指數"])
        taiex = pd.concat([taiex[taiex.date != d], pd.DataFrame([{"date": d, "close": c}])]).sort_values("date")
        ta = pd.read_csv(f"{LIVE}/taiex_add.csv", parse_dates=["date"]) if os.path.exists(f"{LIVE}/taiex_add.csv") else pd.DataFrame(columns=["date", "close"])
        pd.concat([ta[pd.to_datetime(ta.date) != d], pd.DataFrame([{"date": d, "close": c}])]).to_csv(f"{LIVE}/taiex_add.csv", index=False)

try:
    _j = json.loads(urllib.request.urlopen(urllib.request.Request("https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?type=IND&response=json", headers={"User-Agent": "Mozilla/5.0"}), timeout=90).read().decode("utf-8"))
    for _tb in _j.get("tables") or []:
        for _r in _tb.get("data") or []:
            if _r and _r[0] == "發行量加權股價指數":
                d = roc(_j.get("date")); c_ = f(_r[1])
                if pd.notna(d) and c_ == c_:
                    taiex = pd.concat([taiex[taiex.date != d], pd.DataFrame([{"date": d, "close": c_}])]).sort_values("date")
                    ta = pd.read_csv(f"{LIVE}/taiex_add.csv", parse_dates=["date"]) if os.path.exists(f"{LIVE}/taiex_add.csv") else pd.DataFrame(columns=["date", "close"])
                    pd.concat([ta[pd.to_datetime(ta.date) != d], pd.DataFrame([{"date": d, "close": c_}])]).to_csv(f"{LIVE}/taiex_add.csv", index=False)
except Exception as e:
    print("twse rwd index failed", e)

# ---------------- monthly revenue ----------------
have = set(zip(rev.stock_id, rev.revenue_year, rev.revenue_month)); add = []
for url in ("https://openapi.twse.com.tw/v1/opendata/t187ap05_L", "https://openapi.twse.com.tw/v1/opendata/t187ap05_P", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O"):
    for x in get(url) or []:
        c = x.get("公司代號", ""); ym = re.sub(r"\D", "", str(x.get("資料年月", "")))
        if not re.fullmatch(r"[1-9]\d{3}", c) or len(ym) < 4: continue
        y, m = int(ym[:-2]) + 1911, int(ym[-2:])
        rv = f(x.get("營業收入-當月營收")) * 1000
        if (c, y, m) not in have:
            have.add((c, y, m)); add.append(dict(stock_id=c, revenue_year=y, revenue_month=m, revenue=rv, avail=roc(x.get("出表日期"))))
if add:
    ad = pd.DataFrame(add); ad["avail"] = pd.to_datetime(ad.avail)
    old = pd.read_parquet(f"{LIVE}/rev_add.parquet") if os.path.exists(f"{LIVE}/rev_add.parquet") else ad.iloc[:0]
    pd.concat([old, ad]).to_parquet(f"{LIVE}/rev_add.parquet", index=False)
    rev = pd.concat([rev, ad], ignore_index=True)
rev["avail"] = pd.to_datetime(rev.avail)

# ---------------- quarterly income statement (gross margin) ----------------
haveq = set(zip(fin.stock_id, fin.date)); addq = []
for url in ("https://openapi.twse.com.tw/v1/opendata/t187ap06_L_ci", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap06_O_ci"):
    for x in get(url) or []:
        c = x.get("公司代號", "")
        try: y, q = int(x["年度"]) + 1911, int(x["季別"])
        except: continue
        if not re.fullmatch(r"[1-9]\d{3}", c): continue
        d = pd.Timestamp(y, q * 3, 1) + pd.offsets.MonthEnd(0)
        gp = f(x.get("營業毛利（毛損）淨額", x.get("營業毛利（毛損）"))); rv = f(x.get("營業收入"))
        if rv and rv == rv and (c, d) not in haveq:
            haveq.add((c, d)); addq.append(dict(date=d, stock_id=c, gm=gp / rv))
if addq:
    aq = pd.DataFrame(addq)
    old = pd.read_parquet(f"{LIVE}/fin_add.parquet") if os.path.exists(f"{LIVE}/fin_add.parquet") else aq.iloc[:0]
    pd.concat([old, aq]).to_parquet(f"{LIVE}/fin_add.parquet", index=False)
    fin = pd.concat([fin, aq], ignore_index=True)

# ---------------- disposition (current) ----------------
disposed = {}
for x in get("https://openapi.twse.com.tw/v1/announcement/punish") or []:
    disposed[x.get("Code")] = f"{x.get('DispositionPeriod','')} {x.get('DispositionMeasures','')}"
for x in get("https://www.tpex.org.tw/openapi/v1/tpex_disposal_information") or []:
    disposed[x.get("SecuritiesCompanyCode")] = x.get("DispositionPeriod", "")
notice = {x.get("Code"): x.get("TradingInfoForAttention", "") for x in (get("https://openapi.twse.com.tw/v1/announcement/notice") or [])}

# ---------------- US night (FinMind, free tier) ----------------
us = {}
for k, sid in {"費半SOX": "^SOX", "S&P500": "^GSPC", "Nasdaq": "^IXIC", "台積電ADR": "TSM"}.items():
    q = urllib.parse.urlencode({"dataset": "USStockPrice", "data_id": sid, "start_date": (dt.date.today() - dt.timedelta(days=15)).isoformat()})
    j = get("https://api.finmindtrade.com/api/v4/data?" + q, {**UA, "Authorization": f"Bearer {TOKEN}"}) or {}
    d = pd.DataFrame(j.get("data") or [])
    if len(d) >= 2:
        d = d.sort_values("date"); us[k] = dict(date=d.date.iloc[-1], close=float(d.Close.iloc[-1]), chg=float(d.Close.iloc[-1] / d.Close.iloc[-2] - 1))
    time.sleep(2)
gate_reasons = []
if us.get("費半SOX", {}).get("chg", 0) <= -0.03: gate_reasons.append("前一晚費半跌 3% 以上")
if us.get("台積電ADR", {}).get("chg", 0) <= -0.02: gate_reasons.append("前一晚台積電 ADR 跌 2% 以上")

# ---------------- 十大特定法人台指期淨部位 (backtest: avoid when in lowest 20% of past 250 days) ----------------
big = dict(ok=False)
q = urllib.parse.urlencode({"dataset": "TaiwanFuturesOpenInterestLargeTraders", "data_id": "TX",
                            "start_date": (dt.date.today() - dt.timedelta(days=420)).isoformat()})
j = get("https://api.finmindtrade.com/api/v4/data?" + q, {**UA, "Authorization": f"Bearer {TOKEN}"}) or {}
d = pd.DataFrame(j.get("data") or [])
if len(d):
    d = d[d.contract_type == "all"].drop_duplicates("date").sort_values("date")
    net = (d.buy_top10_specific_open_interest - d.sell_top10_specific_open_interest).astype(float).to_numpy()
    if len(net) >= 120:
        w = net[-250:]; pct = float((w[:-1] < w[-1]).mean())
        big = dict(ok=True, date=d.date.iloc[-1], net=int(net[-1]), pct=round(pct, 3), low=pct < 0.2)
etf_gate = bool(big.get("low"))
if etf_gate: gate_reasons.append("大型法人台指期偏空（過去一年最低 20%）")

# ---------------- signals ----------------
px = px.sort_values(["stock_id", "date"]).reset_index(drop=True)
g = px.groupby("stock_id")
px["hi250"] = g.high.transform(lambda s: s.rolling(250, min_periods=200).max())
px["val20"] = g.value.transform(lambda s: s.rolling(20).mean())
px["ma20"] = g.close.transform(lambda s: s.rolling(20).mean())
px["prevc"] = g.close.shift(1)
px["r120"] = g.close.pct_change(120); px["r20"] = g.close.pct_change(20)
cnt = px[px.stock_id.str.fullmatch(r"[1-9]\d{3}")].groupby("date").size()
T = cnt[cnt >= 0.8 * cnt.tail(10).max()].index.max()   # latest day with (nearly) all stocks, so a half-loaded day is skipped
cur = px[px.date == T].set_index("stock_id")
tdates = np.sort(px.date.unique())
tx = taiex.set_index("date").close; ma60 = tx.rolling(60).mean()
mkt_up = bool(tx.iloc[-1] > ma60.iloc[-1])

rev = rev.sort_values(["stock_id", "revenue_year", "revenue_month"])
rev["ym"] = rev.revenue_year * 12 + rev.revenue_month
ly = rev[["stock_id", "ym", "revenue"]].assign(ym=lambda x: x.ym + 12).rename(columns={"revenue": "rev_ly"})
rv = rev.merge(ly, on=["stock_id", "ym"], how="left")
rv = rv[pd.to_datetime(rv.avail) <= T + pd.Timedelta(days=1)]
gr = rv.groupby("stock_id")
rv["yoy"] = rv.revenue / rv.rev_ly - 1
rv["yoy3"] = gr.revenue.transform(lambda s: s.rolling(3).sum()) / gr.rev_ly.transform(lambda s: s.rolling(3).sum()) - 1
rv["yoy3_prev"] = gr.yoy3.shift(3)
rv["mom"] = rv.revenue / gr.revenue.shift(1) - 1; rv["yoy_prev"] = gr.yoy.shift(1)
lastrev = rv.groupby("stock_id").tail(1).set_index("stock_id")
fin = fin.sort_values(["stock_id", "date"]); fin["gm_ly"] = fin.groupby("stock_id").gm.shift(4)
dl = {3: (5, 15), 6: (8, 14), 9: (11, 14), 12: (3, 31)}
fin["avail"] = [pd.Timestamp(d.year + (d.month == 12), *dl[d.month]) if d.month in dl else pd.NaT for d in fin.date]
lastfin = fin[fin.avail <= T].groupby("stock_id").tail(1).set_index("stock_id")

out = []
for sid_, r in cur.iterrows():
    lr = lastrev.loc[sid_] if sid_ in lastrev.index else None
    lf = lastfin.loc[sid_] if sid_ in lastfin.index else None
    facts = {
        "月營收年增>20%": bool(lr is not None and lr.yoy > 0.2),
        "近3月營收年增>15%": bool(lr is not None and lr.yoy3 > 0.15),
        "營收成長加速": bool(lr is not None and lr.yoy3 > lr.yoy3_prev),
        "毛利率較去年同季提升": bool(lf is not None and lf.gm > lf.gm_ly),
        "120日漲幅>30%": bool(r.r120 > 0.3),
    }
    checks = {
        "流動性(20日均成交值≥2千萬)": bool(r.val20 >= 2e7), "股價≥10元": bool(r.close >= 10),
        "非處置股": sid_ not in disposed, "收盤未漲停(買得到)": bool(r.close < r.prevc * 1.095),
        "接近一年新高(≥98%)": bool(r.hi250 == r.hi250 and r.close >= 0.98 * r.hi250),
    }
    out.append(dict(id=sid_, name=name_of.get(sid_, ""), mkt=mkt_of.get(sid_, ""), ind=ind_of.get(sid_, ""),
                    close=round(float(r.close), 2), pct_hi=round(float(r.close / r.hi250), 4) if r.hi250 == r.hi250 else None,
                    r20=None if r.r20 != r.r20 else round(float(r.r20), 4), r120=None if r.r120 != r.r120 else round(float(r.r120), 4),
                    val20=None if r.val20 != r.val20 else round(float(r.val20) / 1e8, 2),
                    yoy=None if lr is None or lr.yoy != lr.yoy else round(float(lr.yoy), 4),
                    yoy3=None if lr is None or lr.yoy3 != lr.yoy3 else round(float(lr.yoy3), 4),
                    rev_month=None if lr is None else f"{int(lr.revenue_year)}-{int(lr.revenue_month):02d}",
                    rev=None if lr is None or lr.revenue != lr.revenue else round(float(lr.revenue) / 1e8, 2),
                    mom=None if lr is None or lr.mom != lr.mom else round(float(lr.mom), 4),
                    yoy_prev=None if lr is None or lr.yoy_prev != lr.yoy_prev else round(float(lr.yoy_prev), 4),
                    score=int(sum(facts.values())), factors=facts, checks=checks,
                    etf=sid_.startswith("00"), signal=all(checks.values()) and not sid_.startswith("00"), disposed=disposed.get(sid_), notice=notice.get(sid_)))
def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list): return [clean(v) for v in o]
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))): return None
    if isinstance(o, (np.floating,)): return None if (o != o or np.isinf(o)) else float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    return o
out = clean(out)
S = pd.DataFrame(out)
cand = S[S.signal].sort_values(["score", "r120"], ascending=[False, False])

# ---------------- Wei's checklist for the top candidates (shown on the site as reference lights only;
# backtest results/wei_rules.md: these filters did not improve the model, so they never change the picks) ----------------
def fm(dataset, sid_, days):
    q = urllib.parse.urlencode({"dataset": dataset, "data_id": sid_, "start_date": (dt.date.today() - dt.timedelta(days=days)).isoformat()})
    j = get("https://api.finmindtrade.com/api/v4/data?" + q, {**UA, "Authorization": f"Bearer {TOKEN}"}, tries=1) or {}
    return pd.DataFrame(j.get("data") or [])

def pe_table():
    """Whole-market PE/PB (TWSE + TPEx OpenAPI) for industry medians. Field names matched loosely."""
    rows_ = []
    for url in ("https://openapi.twse.com.tw/v1/exchangeReport/BWIBBU_ALL",
                "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_peratio_analysis"):
        for x in get(url, tries=2) or []:
            k = {kk.lower(): vv for kk, vv in x.items()}
            code = k.get("code") or k.get("securitiescompanycode") or k.get("companycode")
            pe = next((f(v) for kk, v in k.items() if "pe" in kk and "ratio" in kk or kk == "priceearningratio"), np.nan)
            pb = next((f(v) for kk, v in k.items() if "pb" in kk or "pricebook" in kk), np.nan)
            if code: rows_.append((str(code).strip(), pe, pb))
    t = pd.DataFrame(rows_, columns=["id", "pe", "pb"]).drop_duplicates("id").set_index("id")
    t["ind"] = t.index.map(ind_of)
    return t

wei = {}
try:
    PT = pe_table(); print("pe table", len(PT))
    ind_pe = PT[PT.pe > 0].groupby("ind").pe.median(); ind_pb = PT[PT.pb > 0].groupby("ind").pb.median()
except Exception as e:
    print("pe table failed", e); PT = pd.DataFrame(); ind_pe = ind_pb = pd.Series(dtype=float)
for sid_ in list(cand.id.head(10)):
    w = {}
    try:
        d = fm("TaiwanStockPER", sid_, 20)
        if len(d):
            r = d.sort_values("date").iloc[-1]
            w.update(pe=f(r.PER), pb=f(r.PBR), dy=f(r.dividend_yield), pe_date=str(r.date))
        elif sid_ in PT.index:
            w.update(pe=f(PT.loc[sid_, "pe"]), pb=f(PT.loc[sid_, "pb"]))
        ind = ind_of.get(sid_)
        if ind in ind_pe.index: w["ind_pe"] = round(float(ind_pe[ind]), 2)
        if ind in ind_pb.index: w["ind_pb"] = round(float(ind_pb[ind]), 2)
        time.sleep(1)
        d = fm("TaiwanStockInstitutionalInvestorsBuySell", sid_, 20)
        if len(d):
            d["net"] = d.buy.astype(float) - d.sell.astype(float)
            last5 = sorted(d.date.unique())[-5:]
            d = d[d.date.isin(last5)]
            w["foreign5"] = int(round(d[d.name == "Foreign_Investor"].net.sum() / 1000))
            w["trust5"] = int(round(d[d.name == "Investment_Trust"].net.sum() / 1000))
            w["inst_to"] = str(last5[-1])
        time.sleep(1)
        d = fm("TaiwanStockDividend", sid_, 400)
        if len(d):
            today_ = dt.date.today().isoformat()
            for col, cash_cols in (("CashExDividendTradingDate", ("CashEarningsDistribution", "CashStatutorySurplus")),
                                   ("StockExDividendTradingDate", ("StockEarningsDistribution", "StockStatutorySurplus"))):
                if col not in d: continue
                fut = d[d[col].astype(str) >= today_]
                if len(fut):
                    r = fut.sort_values(col).iloc[0]
                    amt = sum(float(np.nan_to_num(f(r.get(c_, 0)))) for c_ in cash_cols)
                    w.setdefault("exdiv", []).append(dict(kind="除息" if col.startswith("Cash") else "除權", date=str(r[col]), amt=round(float(amt), 4)))
        time.sleep(1)
    except Exception as e:
        print("wei checklist failed", sid_, e)
    if w: wei[sid_] = clean(w)
print("wei checklist", len(wei))
i = np.searchsorted(tdates, T)
exit_est = (pd.Timestamp(T) + pd.offsets.BDay(20)).strftime("%Y-%m-%d")

# ---------------- next trading day (TWSE holiday schedule) & data health ----------------
closed = set()
for x in get("https://openapi.twse.com.tw/v1/holidaySchedule/holidaySchedule") or []:
    try:
        nm, dd = x.get("Name", ""), str(x.get("Date", ""))
        if "開始交易" in nm or "最後交易" in nm: continue
        closed.add(dt.date(int(dd[:-4]) + 1911, int(dd[-4:-2]), int(dd[-2:])))
    except Exception: pass
nd = T.date() + dt.timedelta(days=1)
while nd.weekday() >= 5 or nd in closed: nd += dt.timedelta(days=1)
warn = []
if "費半SOX" not in us or "台積電ADR" not in us: warn.append("美股資料沒抓到，燈號沒有考慮昨晚美股")
if not big.get("ok"): warn.append("期貨大戶資料沒抓到，0050 只依大盤 60 日線判斷")
if (dt.date.today() - T.date()).days > 5: warn.append(f"股價資料停在 {T.date()}，可能抓取失敗")

today = dict(date=T.strftime("%Y-%m-%d"), next_td=nd.isoformat(), warn=warn, generated=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
             taiex=dict(close=round(float(tx.iloc[-1]), 2), ma60=round(float(ma60.iloc[-1]), 2), chg=round(float(tx.iloc[-1] / tx.iloc[-2] - 1), 4),
                        series=[[d.strftime("%Y-%m-%d"), round(float(c), 2), None if m != m else round(float(m), 2)] for d, c, m in zip(tx.index[-120:], tx.values[-120:], ma60.values[-120:])]),
             mkt_up=mkt_up, us=us, big=big, gate=gate_reasons, can_enter=mkt_up and not gate_reasons, etf_hold=mkt_up and not etf_gate,
             exit_est=exit_est, n_cand=len(cand), candidates=clean(cand.to_dict("records")), wei=wei,
             disposed=[{"id": k, "name": name_of.get(k, ""), "info": v} for k, v in disposed.items() if re.fullmatch(r"[1-9]\d{3}", str(k))])
json.dump(today, open(f"{DOCS}/today.json", "w"), ensure_ascii=False, default=str)
json.dump({k: v for k, v in name_of.items() if isinstance(k, str) and re.fullmatch(SID, k) and v}, open(f"{DOCS}/names.json", "w"), ensure_ascii=False, separators=(",", ":"))

# ---------------- intraday pack: lets the website rebuild the signal at ~13:10 from live quotes ----------------
# signal at today's close needs: max(high of previous 249 days, today's high) ; 20-day avg value incl. today ;
# close 119 sessions ago (for 120-day return) ; static fundamentals ; TAIEX MA60 incl. today.
ip = {}
for sid_, g_ in px[px.stock_id.str.fullmatch(r"[1-9]\d{3}")].groupby("stock_id"):
    g_ = g_.tail(250)
    if len(g_) < 200: continue
    hi249 = float(g_.high.tail(249).max()); c = float(g_.close.iloc[-1])
    if c < 0.85 * hi249 or c < 9: continue          # too far from the 1-year high to qualify today
    v19 = float(g_.value.tail(19).sum())
    if v19 / 19 < 1e7: continue
    fx = next((x["factors"] for x in out if x["id"] == sid_), {})
    st0 = int(sum(bool(v) for k, v in fx.items() if not k.startswith("120")))
    ip[sid_] = [round(hi249, 2), round(v19), round(float(g_.close.iloc[-120]), 2) if len(g_) >= 120 else None, round(c, 2), st0,
                1 if sid_ in disposed else 0, name_of.get(sid_, ""), mkt_of.get(sid_, "")]
json.dump(dict(date=today["date"], for_date=today["next_td"], taiex_sum59=round(float(tx.tail(59).sum()), 2),
               cols=["hi249", "val19sum", "c119", "prev", "score_static", "disposed", "name", "mkt"], s=ip),
          open(f"{DOCS}/intraday.json", "w"), ensure_ascii=False, separators=(",", ":"))
json.dump(clean(S.to_dict("records")), open(f"{DOCS}/stocks.json", "w"), ensure_ascii=False, default=str)
json.dump(dict(date=today["date"], can_enter=today["can_enter"], mkt_up=mkt_up, gate=gate_reasons,
               picks=[dict(id=x["id"], name=x["name"], close=x["close"], score=x["score"]) for x in cand.head(20).to_dict("records")]),
          open(f"{LIVE}/history/{today['date']}.json", "w"), ensure_ascii=False)

# ---------------- upcoming events: ex-rights / ex-dividend (TWSE + TPEx official schedules) ----------------
try:
    evs = []
    def _roc(x):
        x = str(x or "").strip()
        return f"{int(x[:-4]) + 1911}-{x[-4:-2]}-{x[-2:]}" if len(x) >= 6 and x.isdigit() else None
    for x in get("https://openapi.twse.com.tw/v1/exchangeReport/TWT48U_ALL", UA) or []:
        d = _roc(x.get("Date")); cd = x.get("CashDividend") or ""
        if d: evs.append(dict(id=x.get("Code"), date=d, kind="除" + (x.get("Exdividend") or "息"), cash=float(cd) if cd.replace(".", "", 1).isdigit() and float(cd) > 0 else None))
    for x in get("https://www.tpex.org.tw/openapi/v1/tpex_exright_prepost", UA) or []:
        d = _roc(x.get("ExRrightsExDividendDate")); cd = x.get("CashDividend") or ""
        try: cdv = float(cd)
        except Exception: cdv = 0
        if d: evs.append(dict(id=x.get("SecuritiesCompanyCode"), date=d, kind=x.get("ExRrightsExDividend") or "除權息", cash=cdv if cdv > 0 else None))
    json.dump(dict(date=today["date"], events=[e for e in evs if e["id"] and e["date"] >= today["date"]]), open(f"{DOCS}/events.json", "w"), ensure_ascii=False)
except Exception as e:
    print("events failed", e)

# ---------------- live track record: candidates archived >= 20 trading days ago ----------------
recs = []
closes = px.pivot(index="date", columns="stock_id", values="close")
for p in sorted(glob.glob(f"{LIVE}/history/*.json")):
    h = json.load(open(p)); d0 = pd.Timestamp(h["date"])
    if d0 not in closes.index: continue
    k = closes.index.get_loc(d0)
    for x in h["picks"][:10]:
        if x["id"] not in closes: continue
        k2 = min(k + 20, len(closes) - 1)
        ret = closes[x["id"]].iloc[k2] / x["close"] - 1 - COST
        recs.append(dict(date=h["date"], id=x["id"], name=x["name"], score=x["score"], can_enter=h["can_enter"],
                         days=int(k2 - k), done=bool(k2 - k >= 20), ret=round(float(ret), 4)))
R = pd.DataFrame(recs)
summ = {}
if len(R):
    dn = R[R.done & R.can_enter]
    summ = dict(n_done=int(len(dn)), win=None if not len(dn) else round(float((dn.ret > 0).mean()), 4),
                avg=None if not len(dn) else round(float(dn.ret.mean()), 4), n_open=int((~R.done).sum()), n_green=int(R.can_enter.sum()), n_red=int((~R.can_enter).sum()))
json.dump(dict(summary=summ, records=R.to_dict("records") if len(R) else []), open(f"{DOCS}/track.json", "w"), ensure_ascii=False)
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ledger import build as build_ledger
    LG = build_ledger(closes, f"{LIVE}/history")
    if LG: json.dump(LG, open(f"{DOCS}/ledger.json", "w"), ensure_ascii=False, default=float)
except Exception as e:
    print("ledger failed", e)
print("updated", today["date"], "candidates", len(cand), "can_enter", today["can_enter"], "us", us)

# ---------------- per-stock price history for charts (deployed, not committed) ----------------
last = np.sort(px.date.unique())[-130:]
h = px[px.date.isin(last)].sort_values(["stock_id", "date"])
for sid_, g_ in h.groupby("stock_id"):
    json.dump({"d": [d.strftime("%m-%d") for d in g_.date], "o": g_.open.round(2).tolist(), "h": g_.high.round(2).tolist(),
               "l": g_.low.round(2).tolist(), "c": g_.close.round(2).tolist(), "v": (g_.volume / 1000).round(0).tolist()},
              open(f"{DOCS}/px/{sid_}.json", "w"), separators=(",", ":"))
tx2 = taiex.tail(130)
json.dump({"d": [d.strftime("%m-%d") for d in pd.to_datetime(tx2.date)], "c": tx2.close.round(2).tolist()}, open(f"{DOCS}/px/TAIEX.json", "w"))

# ---------------- past model signals inside the chart window (replay + practice game) ----------------
try:
    win0 = last[0]; mkt_ok = (tx > ma60).to_dict()
    sig_out = {}
    for sid_, g_ in px[px.stock_id.str.fullmatch(r"[1-9]\d{3}")].groupby("stock_id"):
        g_ = g_[g_.date >= win0 - pd.Timedelta(days=60)].reset_index(drop=True)
        if len(g_) < 25: continue
        ok = ((g_.close >= 0.98 * g_.hi250) & (g_.val20 >= 2e7) & (g_.close >= 10) & (g_.close < g_.prevc * 1.095)).to_numpy()
        C_, L_, D_ = g_.close.to_numpy(), g_.low.to_numpy(), g_.date.to_list()
        i, out_ = 0, []
        while i < len(g_):
            if ok[i] and D_[i] >= win0:
                e = C_[i]; j = i + 1; ex = None
                while j < len(g_):
                    if L_[j] <= e * 0.9: ex = (j, round(e * 0.9, 2), "stop"); break
                    if j - i >= 20: ex = (j, float(C_[j]), "20d"); break
                    j += 1
                gr = int(bool(mkt_ok.get(D_[i], False)))
                if ex:
                    r = ex[1] / e - 1 - COST
                    out_.append([D_[i].strftime("%m-%d"), round(float(e), 2), D_[ex[0]].strftime("%m-%d"), round(float(ex[1]), 2), round(float(r), 4), ex[2], gr]); i = ex[0] + 1; continue
                out_.append([D_[i].strftime("%m-%d"), round(float(e), 2), None, None, round(float(C_[-1] / e - 1 - COST), 4), "open", gr]); break
            i += 1
        if out_: sig_out[sid_] = out_
    json.dump(sig_out, open(f"{DOCS}/signals.json", "w"), ensure_ascii=False, separators=(",", ":"))
    print("signals", len(sig_out))
except Exception as e:
    print("signals failed", e)
# ---------------- day-trade practice: replay real 1-minute sessions ----------------
try:
    import glob as _gl, random as _rd
    _fs = sorted(_gl.glob("data/tick/*.parquet")); _rd.seed(str(dt.date.today()))
    os.makedirs(f"{DOCS}/dt", exist_ok=True); _pool = []
    for _f in _rd.sample(_fs, min(60, len(_fs))):
        _x = pd.read_parquet(_f, columns=["ts", "o", "h", "l", "c", "v"]); _x["day"] = _x.ts.dt.date
        _days = sorted(_x.day.unique())
        for _k in _rd.sample(range(1, len(_days)), min(2, len(_days) - 1)):
            _g = _x[_x.day == _days[_k]]; _g = _g[(_g.ts.dt.hour * 60 + _g.ts.dt.minute) <= 13 * 60 + 30]
            if len(_g) < 200: continue
            _pc = float(_x[_x.day == _days[_k - 1]].c.iloc[-1])
            _pool.append({"id": os.path.basename(_f)[:4], "d": str(_days[_k]), "pc": round(_pc, 2),
                          "m": (_g.ts.dt.hour * 60 + _g.ts.dt.minute - 540).astype(int).tolist(),
                          **{k: [round(float(z), 2) for z in _g[k]] for k in ["o", "h", "l", "c"]}, "v": _g.v.round(0).astype(int).tolist()})
    _rd.shuffle(_pool); _n = 0
    for _i in range(0, len(_pool), 10):
        json.dump({"s": _pool[_i:_i + 10]}, open(f"{DOCS}/dt/{_n}.json", "w"), separators=(",", ":")); _n += 1
    json.dump({"chunks": _n, "n": len(_pool)}, open(f"{DOCS}/dt/index.json", "w"))
    print("dt sessions", len(_pool), _n)
except Exception as e:
    print("dt failed", e)
print("px files written")
