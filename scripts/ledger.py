# 「照著網站做」模擬帳本：100 萬起，每天依前一晚網站指令配置
#   綠燈：0050 49% + 推薦股（每個綠燈日買前10名一組 1.5%，抱20天、單檔-10%停損，最多20組=30%）
#   黃燈：只有 0050 49%；紅燈：全部現金。以收盤價估算，已扣手續費與稅。
import json, glob
import numpy as np, pandas as pd
FEE, TAX_S, TAX_E = 0.001425, 0.003, 0.001

def action(h):
    big = any(g.startswith("大型法人") for g in h.get("gate", []))
    etf = bool(h.get("mkt_up")) and not big
    if h.get("can_enter"): return "green", "買 0050（49%）＋推薦股（30%），其餘放現金", etf
    if etf: return "yellow", "只買 0050（49%），推薦股先不買", etf
    why = "大盤跌破 60 日均線（走勢轉弱）" if not h.get("mkt_up") else "大型法人偏空"
    return "red", "全部放現金，什麼都不買", etf, why

def build(closes, hist_dir, start_cash=1_000_000):
    H = {}
    for p in sorted(glob.glob(f"{hist_dir}/*.json")):
        h = json.load(open(p)); H[pd.Timestamp(h["date"])] = h
    if not H: return None
    closes = closes.ffill()
    d0 = min(H); idx = closes.index[closes.index >= d0]
    if len(idx) < 1: return None
    etf_px = closes.get("0050")
    val = 1.0; w_etf = 0.0; lots = []; series = [[d0.strftime("%Y-%m-%d"), 1.0, 1.0]]; log = []
    bh = 1.0 - (FEE)  # 一直抱 0050：第一天買進手續費
    cur_h = None
    for k in range(len(idx)):
        t = idx[k]
        if k > 0:
            r = 0.0
            if w_etf and etf_px is not None:
                r += w_etf * (etf_px.loc[t] / etf_px.loc[idx[k-1]] - 1)
            for L in lots:
                rs = []
                for sid, st in L["s"].items():
                    if not st["alive"] or sid not in closes: rs.append(0.0); continue
                    p0, p1 = closes[sid].loc[idx[k-1]], closes[sid].loc[t]
                    if np.isnan(p0) or np.isnan(p1): rs.append(0.0); continue
                    rr = p1 / p0 - 1
                    if p1 / st["entry"] - 1 <= -0.10: st["alive"] = False; val -= L["w"] / len(L["s"]) * (FEE + TAX_S)
                    rs.append(rr)
                r += L["w"] * float(np.mean(rs)) if rs else 0
                L["age"] += 1
            val *= 1 + r
            if etf_px is not None: bh *= etf_px.loc[t] / etf_px.loc[idx[k-1]]
            # 到期出場
            for L in [L for L in lots if L["age"] >= 20]:
                val -= L["w"] * (FEE + TAX_S); lots.remove(L)
            series.append([t.strftime("%Y-%m-%d"), round(val, 5), round(bh, 5)])
        # 今晚的指令（明天起生效）
        h = H.get(t)
        if h is None: continue
        a = action(h); light, text, etf = a[0], a[1], a[2]
        new_w = 0.49 if etf else 0.0
        if new_w != w_etf: val -= abs(new_w - w_etf) * (FEE + (TAX_E if new_w < w_etf else 0)); w_etf = new_w
        if light == "green" and len(lots) < 20:
            ps = [x for x in h["picks"][:10] if x["id"] in closes]
            if ps:
                lots.append(dict(w=0.015, age=0, s={x["id"]: dict(entry=x["close"], alive=True) for x in ps}))
                val -= 0.015 * FEE
        reason = a[3] if light == "red" else ("、".join(h.get("gate", [])) or "條件都過關")
        log.append(dict(date=h["date"], light=light, text=text, why=reason))
    for t in sorted(H):
        if t > idx[-1]:
            h = H[t]; a = action(h)
            log.append(dict(date=h["date"], light=a[0], text=a[1], why=a[3] if a[0] == "red" else ("、".join(h.get("gate", [])) or "條件都過關")))
    last = series[-1]
    return dict(start=d0.strftime("%Y-%m-%d"), cash=start_cash, model=last[1], etf=last[2],
                series=series, log=log[::-1], now=log[-1] if log else None,
                note="以收盤價估算，已扣手續費與稅；推薦股每個綠燈日買前 10 名一組（帳戶 1.5%），抱 20 天、單檔跌 10% 停損，最多 30%。")
