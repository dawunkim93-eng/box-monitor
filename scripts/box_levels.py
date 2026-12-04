"""주봉 박스 종목의 지지·저항 레벨 — 대시보드 상세 차트용.

ETF 분석 레포(scripts/levels.py)의 방식을 그대로 옮겼다.
주봉 swing pivot(좌우 3봉) → ATR 허용폭으로 군집 → 최근성 가중 점수.

출력: data/box_levels.json
  by_code[code] = {
    price, box:{lo,hi,exit}, weeks:[[yyyymmdd,o,h,l,c],...],  # 최근 78주
    supports:[{price,distance_pct,touches,score,last_date}],
    resistances:[...],
    refs:[{label,price,distance_pct}],
    method, available, reason
  }

★ 참고용이다. 지지·저항은 확률이 아니고 매수·매도 신호에도 쓰지 않는다.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PIT = Path("/home/lucky/backtest/data/pit")
LIVE = ROOT / "data" / "box_live.json"
OUT = ROOT / "data" / "box_levels.json"

PIVOT_K = 3
MIN_WEEKS = 60
TOP_LEVELS = 5
MAX_DISTANCE_PCT = 30.0
ATR_PERIOD = 14
ATR_TOL_MIN = 1.5
ATR_TOL_MAX = 3.0
CHART_WEEKS = 78
WEEKS_BOX = 6  # 주봉 6주 종가 밴드 (live와 동일)


def rnd(v, d=0):
    return None if v is None else round(float(v), d)


def pct(a, b):
    if not a or b is None:
        return None
    return (b / a - 1.0) * 100.0


def weekly(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()


def atr_pct(wk: pd.DataFrame) -> float | None:
    h = wk["High"].values.astype(float)
    l = wk["Low"].values.astype(float)
    c = wk["Close"].values.astype(float)
    n = len(c)
    if n < ATR_PERIOD + 2:
        return None
    tr = [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, n)]
    atr = sum(tr[-ATR_PERIOD:]) / ATR_PERIOD
    return atr / c[-1] * 100.0 if c[-1] else None


def find_pivots(wk: pd.DataFrame) -> list[dict]:
    h = wk["High"].values.astype(float)
    l = wk["Low"].values.astype(float)
    d = [x.strftime("%Y-%m-%d") for x in wk.index]
    n = len(h)
    out = []
    for i in range(PIVOT_K, n - PIVOT_K):
        win_h = h[i - PIVOT_K: i + PIVOT_K + 1]
        win_l = l[i - PIVOT_K: i + PIVOT_K + 1]
        others_h = np.delete(win_h, PIVOT_K)
        others_l = np.delete(win_l, PIVOT_K)
        if h[i] >= others_h.max() and h[i] >= win_h.max():
            out.append({"price": float(h[i]), "date": d[i], "index": i})
        elif l[i] <= others_l.min() and l[i] <= win_l.min():
            out.append({"price": float(l[i]), "date": d[i], "index": i})
    return out


def cluster(pivots: list[dict], n_bars: int, tol_pct: float) -> list[dict]:
    if not pivots:
        return []
    ordered = sorted(pivots, key=lambda p: p["price"])
    tol = tol_pct / 100.0
    cl: list[dict] = []
    for p in ordered:
        if not cl:
            cl.append({"sum": p["price"], "w": 1.0, "touches": 1, "last_date": p["date"], "last_index": p["index"]})
            continue
        cur = cl[-1]
        mean = cur["sum"] / cur["w"]
        if abs(p["price"] - mean) <= mean * tol:
            cur["sum"] += p["price"]
            cur["w"] += 1.0
            cur["touches"] += 1
            if p["index"] >= cur["last_index"]:
                cur["last_index"] = p["index"]
                cur["last_date"] = p["date"]
        else:
            cl.append({"sum": p["price"], "w": 1.0, "touches": 1, "last_date": p["date"], "last_index": p["index"]})
    out = []
    for c in cl:
        age = max(0, n_bars - 1 - c["last_index"])
        recency = 1.0 / (1.0 + age / 104.0)
        out.append({"price": c["sum"] / c["w"], "touches": c["touches"], "raw": c["touches"] * recency, "last_date": c["last_date"]})
    mx = max((c["raw"] for c in out), default=1.0) or 1.0
    for c in out:
        c["score"] = round(100.0 * c["raw"] / mx, 1)
    return out


def analyze(code: str, row: dict) -> dict:
    base = {"name": row.get("name"), "code": code}
    p = PIT / f"{code}.pkl"
    if not p.exists():
        return {**base, "available": False, "reason": "시세 이력 없음"}
    try:
        df = pd.read_pickle(p)
    except Exception as e:
        return {**base, "available": False, "reason": f"시세 읽기 실패: {e}"}
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[df["Volume"] > 0]
    if len(df) < 120:
        return {**base, "available": False, "reason": "일봉 이력 부족"}
    wk = weekly(df)
    if len(wk) < MIN_WEEKS:
        return {**base, "available": False, "reason": "주봉 이력 부족"}
    price = float(row.get("price") or wk["Close"].iloc[-1])
    atr = atr_pct(wk)
    tol_pct = max(ATR_TOL_MIN, min(ATR_TOL_MAX, (atr or ATR_TOL_MIN) * 0.75))

    clusters = cluster(find_pivots(wk), len(wk), tol_pct)
    sup, res = [], []
    for c in clusters:
        d = pct(price, c["price"])
        if d is None or abs(d) > MAX_DISTANCE_PCT:
            continue
        rec = {"price": rnd(c["price"]), "distance_pct": round(d, 1), "touches": c["touches"],
               "score": c["score"], "last_date": c["last_date"]}
        (sup if c["price"] < price else res).append(rec)
    sup.sort(key=lambda x: abs(x["distance_pct"]))
    res.sort(key=lambda x: abs(x["distance_pct"]))

    # 6주 종가 밴드 (완료 주 기준) — live와 같은 규칙
    closes = wk["Close"].values.astype(float)
    box_lo = float(np.min(closes[-WEEKS_BOX - 1:-1])) if len(closes) > WEEKS_BOX else float(np.min(closes[-WEEKS_BOX:]))
    box_hi = float(np.max(closes[-WEEKS_BOX - 1:-1])) if len(closes) > WEEKS_BOX else float(np.max(closes[-WEEKS_BOX:]))
    exit_line = float(row.get("exit_line") or box_lo * 1.02)

    tail = wk.iloc[-CHART_WEEKS:]
    weeks = [[d.strftime("%Y%m%d"), rnd(o), rnd(h), rnd(l), rnd(c)]
             for d, o, h, l, c in zip(tail.index, tail["Open"], tail["High"], tail["Low"], tail["Close"])]

    refs = []
    if row.get("vwap"):
        refs.append({"label": "250일 매물대", "price": rnd(row["vwap"]), "distance_pct": round(pct(price, row["vwap"]), 1)})
    refs.append({"label": "52주 고점", "price": rnd(float(wk["High"].iloc[-52:].max())),
                 "distance_pct": round(pct(price, float(wk["High"].iloc[-52:].max())), 1)})
    refs.append({"label": "52주 저점", "price": rnd(float(wk["Low"].iloc[-52:].min())),
                 "distance_pct": round(pct(price, float(wk["Low"].iloc[-52:].min())), 1)})

    return {
        **base, "available": True, "as_of": wk.index[-1].strftime("%Y-%m-%d"),
        "price": rnd(price), "atr_pct": round(atr, 2) if atr else None, "tolerance_pct": round(tol_pct, 2),
        "box": {"lo": rnd(box_lo), "hi": rnd(box_hi), "exit": rnd(exit_line),
                "pos_pct": round((price - box_lo) / max(box_hi - box_lo, 1e-9) * 100, 1)},
        "weeks": weeks,
        "supports": sup[:TOP_LEVELS], "resistances": res[:TOP_LEVELS],
        "refs": refs,
        "bline": rnd(row.get("bline")), "limit": rnd(row.get("limit")), "rungs_left": row.get("rungs_left"),
    }


def main() -> None:
    live = json.loads(LIVE.read_text(encoding="utf-8"))
    rows = live.get("rows") or []
    by_code = {}
    for r in rows:
        code = str(r.get("code"))
        rec = analyze(code, r)
        if rec.get("available"):
            rec["src"] = "box"
            rec["stop"] = rnd(r.get("exit_line") or (float(r.get("bline") or 0) * 1.02) or None)
        by_code[code] = rec
    # 저변동 후보도 같은 레벨을 쓴다 (박스선은 없음, 손절선은 1차 -3.5%)
    added = 0
    try:
        pick = json.loads((ROOT / "data" / "daily_pick.json").read_text(encoding="utf-8"))
    except Exception:
        pick = {}
    for r in (pick.get("today") or []):
        code = str(r.get("code") or "")
        if not code or code in by_code:
            continue
        lim = r.get("limit")
        rec = analyze(code, {"name": r.get("name"), "price": r.get("open") or lim, "limit": lim})
        if rec.get("available"):
            rec["src"] = "low"
            rec["box"] = None
            rec["stop"] = rnd(float(lim) * 0.965) if lim else None
            by_code[code] = rec
            added += 1
    out = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "box_live.json + pit 일봉 → 주봉",
        "method": "주봉 swing pivot(좌우3봉) + ATR 허용폭 군집 + 최근성 가중",
        "chart_weeks": CHART_WEEKS,
        "caveats": [
            "지지·저항은 관찰된 가격대이며 확률이나 예측값이 아니다.",
            "주봉 pivot 기준이라 일봉의 미세한 레벨은 반영하지 않는다.",
            "거래량은 쓰지 않았다. 터치 횟수와 최근성만 반영한다.",
            "매수·매도 신호 점수에는 반영하지 않는다.",
        ],
        "by_code": by_code,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    ok = sum(1 for v in by_code.values() if v.get("available"))
    print(f"[INFO] {len(by_code)}종목(주봉 {len(rows)} + 저변동 {added}) 중 {ok}종목 레벨 생성 → {OUT.relative_to(ROOT)} ({OUT.stat().st_size/1024:.0f}KB)")


if __name__ == "__main__":
    main()
