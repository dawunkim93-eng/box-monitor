"""저변동 모의매매 — 매일 후보 생성 + 결과 자동 채점

조건 (2년 검증 통과):
  A: 거래대금(20일) ≤ 37.5억 & 밴드위치(30일 종가밴드) ≥ 89.5%
  B: 거래대금(20일) ≤ 37.5억 & ATR ≤ 5.85%

거래 규칙:
  - 신호일 종가 = 지정가, 다음날 저가가 닿으면 체결
  - 3차 사다리: 지정가, -1.5%, -3.0% (6·6·9만원 = 슬롯 21만원)
  - 각 차수 +1.5% 터치 시 매도
  - 시간손절: 진입일 종가가 3차 가격 아래면 그날 종가 전량 청산
  - 최대 3거래일 보유 후 남은 물량 종가 청산

산출:
  data/paper_picks.json  — 누적 후보 (code, sig, limit, cond)
  data/daily_pick.json   — 오늘의 후보 + 성과 요약 + 최근 내역
"""
import json
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nasdaq_rule import shift_to_close  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PIT = Path("/home/lucky/backtest/data/pit")
UNIV = ROOT / "data" / "daily_universe.json"
PICKS = ROOT / "data" / "paper_picks.json"
OUT = ROOT / "data" / "daily_pick.json"

BUY_GAP, SELL_GAP, FEE = 0.015, 0.020, 0.00015
AMTS = [6, 6, 9]
SLOT = sum(AMTS) * 10_000
HOLD = 3
MIN_HIST = 60
MIN_AMT = 10.0      # 실전 최소 유동성(20일 평균 거래대금, 억원)
PREF_TAIL = "579K"  # 우선주(코드 끝자리) 제외
AUTO_STOP = 0.035    # 자동매도: 1차 매수가 -3.5% (3차 -3.0% 아래)
SURGE_MAX = 40.0    # 3일 수익률이 이보다 크면 제외 (급등 추격 방지)
SURGE_1D = 20.0     # 당일 상승률이 이보다 크면 제외 (상한가 추격 방지)
RSI_MAX = 70.0      # 일봉 RSI(14)가 이보다 높으면 과열로 보고 매수 제외
COOLDOWN = False    # 아침 매수에서는 급락 쿨다운 효과 없음 (2년 검증)
COND = ROOT / "data" / "low_cond.json"


def cond_score(amt, pos, atr):
    """조건 점수 (유동성·밴드위치·ATR 칸 → 기대값 백분위 0~100)."""
    try:
        c = json.loads(COND.read_text(encoding="utf-8"))
    except Exception:
        return None
    bands = c["bands"]
    def idx(v, bs):
        for i, (lo, hi) in enumerate(bs):
            if lo <= v < hi:
                return i
        return None
    ai, pi, ti = idx(amt, bands["amt"]), idx(pos, bands["pos"]), idx(atr, bands["atr"])
    if None in (ai, pi, ti):
        return None
    alo, ahi = bands["amt"][ai]
    plo, phi = bands["pos"][pi]
    tlo, thi = bands["atr"][ti]
    key = (f"{alo:.0f}~{ahi:.0f}억",
           f"{plo:.0f}~{min(phi, 100):.0f}%",
           f"{tlo:.1f}~{min(thi, 20):.0f}%")
    for row in c["cells"]:
        if (row["amt"], row["pos"], row["atr"]) == key:
            return row["score"]
    return None


SEAL = ROOT / "data" / "preclose_seal.json"
PRECLOSE = "--preclose" in sys.argv      # 15:05/15:18 장중 후보 생성
FINAL = "--final" in sys.argv            # 20:00 확정 종가 기준 최종 확정


def _live_quotes(codes, chunk=50):
    """네이버 polling API로 현재가 일괄 조회 (시가/고가/저가/거래량 포함)."""
    out = {}
    for i in range(0, len(codes), chunk):
        part = codes[i:i + chunk]
        url = ("https://polling.finance.naver.com/api/realtime/domestic/stock/"
               + ",".join(part))
        try:
            raw = urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
                timeout=8).read().decode("utf-8", "ignore")
            for x in json.loads(raw).get("datas", []):
                c = x.get("closePriceRaw")
                if not c:
                    continue
                out[x["itemCode"]] = (float(x.get("openPriceRaw") or c),
                                      float(x.get("highPriceRaw") or c),
                                      float(x.get("lowPriceRaw") or c),
                                      float(c),
                                      float(x.get("accumulatedTradingVolumeRaw") or 0))
        except Exception:
            continue
    return out


def _append_live(df, bar, day):
    """당일 미완성 봉을 붙인다 (장중 후보 산출용)."""
    if len(df) and int(df.index[-1].strftime("%Y%m%d")) == day:
        return df
    row = pd.DataFrame([bar], columns=["Open", "High", "Low", "Close", "Volume"],
                       index=[pd.Timestamp(str(day))])
    return pd.concat([df, row])



def naver_close(code, day=None):
    """확정 종가. 오늘(또는 당일 장 마감 후)은 실시간 API를 먼저 쓴다.

    일봉 API(siseJson)는 마감 직후 잠정값을 한동안 유지하는 경우가 있어
    장 마감 뒤에는 실시간(polling) API의 종가가 더 정확하다.
    """
    import re
    import urllib.request
    try:
        _today = int(pd.Timestamp.now().strftime("%Y%m%d"))
        if day is None or int(day) == _today:
            q = _live_quotes([code])
            if code in q and q[code][3] > 0:
                return float(q[code][3])
    except Exception:
        pass
    try:
        end = pd.Timestamp.now()
        st = (end - pd.Timedelta(days=20)).strftime("%Y%m%d")
        url = ("https://api.finance.naver.com/siseJson.naver?"
               f"symbol={code}&requestType=1&startTime={st}&endTime={end:%Y%m%d}&timeframe=day")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        raw = urllib.request.urlopen(req, timeout=8).read().decode("utf-8", "ignore")
        rows = re.findall(r'\["(\d{8})",\s*[\d.]+,\s*[\d.]+,\s*[\d.]+,\s*([\d.]+)', raw)
        if not rows:
            return None
        if day is not None:
            for d, c in rows:
                if int(d) == int(day):
                    return float(c)
        return float(rows[-1][1])
    except Exception:
        return None


def naver_ohlc(code, day=None):
    """네이버 일봉에서 (시가, 고가, 저가, 종가) — day 없으면 마지막 봉."""
    import re
    import urllib.request
    try:
        end = pd.Timestamp.now()
        st = (end - pd.Timedelta(days=20)).strftime("%Y%m%d")
        url = ("https://api.finance.naver.com/siseJson.naver?"
               f"symbol={code}&requestType=1&startTime={st}&endTime={end:%Y%m%d}&timeframe=day")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        raw = urllib.request.urlopen(req, timeout=8).read().decode("utf-8", "ignore")
        rows = re.findall(r'\["(\d{8})",\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)', raw)
        if not rows:
            return None
        pick = rows[-1]
        if day is not None:
            for rr in rows:
                if int(rr[0]) == int(day):
                    pick = rr
                    break
        _, o, h, l, c = pick
        return float(o), float(h), float(l), float(c)
    except Exception:
        return None


def market_cooldown(sig_date, thr=-3.0):
    """신호일 KOSPI 등락 ≤ thr%이면 다음 거래일 신규 진입 중단. (True, pct) 반환."""
    import re
    import urllib.request
    if not sig_date:
        return False, None
    end = pd.Timestamp.now()
    st = (end - pd.Timedelta(days=30)).strftime("%Y%m%d")
    url = ("https://api.finance.naver.com/siseJson.naver?symbol=KOSPI"
           f"&requestType=1&startTime={st}&endTime={end:%Y%m%d}&timeframe=day")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        raw = urllib.request.urlopen(req, timeout=10).read().decode("utf-8", "ignore")
        rows = re.findall(r'\["(\d{8})",\s*[\d.]+,\s*[\d.]+,\s*[\d.]+,\s*([\d.]+)', raw)
        days = [int(d) for d, _ in rows]
        cl = [float(c) for _, c in rows]
        i = days.index(int(sig_date))
        if i == 0:
            return False, None
        pct = (cl[i] / cl[i - 1] - 1) * 100
        return pct <= thr, round(pct, 2)
    except Exception:
        return False, None


def load(code):
    try:
        df = pd.read_pickle(PIT / f"{code}.pkl")
    except Exception:
        return None
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # 거래정지 기간에는 시가·고가·저가가 0으로 기록된다 → 실제 체결 봉만 남긴다
    df = df[(df["Volume"] > 0) & (df["High"] > 0) & (df["Close"] > 0)]
    return df if len(df) >= MIN_HIST else None


def features(df):
    c = df["Close"].values.astype(float)
    h = df["High"].values.astype(float)
    l = df["Low"].values.astype(float)
    v = df["Volume"].values.astype(float)
    n = len(c)
    tr = np.concatenate([[h[0] - l[0]],
                         np.maximum(h[1:] - l[1:],
                                    np.maximum(np.abs(h[1:] - c[:-1]),
                                               np.abs(l[1:] - c[:-1])))])
    atr = pd.Series(tr).ewm(alpha=1 / 14, min_periods=14).mean().values / np.maximum(c, 1e-9)
    cs = pd.Series(c)
    lo30 = cs.rolling(30).min().values
    hi30 = cs.rolling(30).max().values
    amt20 = pd.Series(c * v).rolling(20).mean().values / 1e8
    hi252 = pd.Series(c).rolling(252, min_periods=60).max().values
    i = n - 1
    if lo30[i] <= 0 or hi30[i] <= lo30[i]:
        return None
    # 52주 고점 대비 낙폭 (고점 부근일수록 0에 가깝다)
    depth = float((c[i] / hi252[i] - 1) * 100) if hi252[i] > 0 else None
    # 일봉 RSI(14) — 과열 판정
    rsi = None
    if n > 15:
        dd = np.diff(c)
        up = np.where(dd > 0, dd, 0.0); dn = np.where(dd < 0, -dd, 0.0)
        au = up[:14].mean(); ad = dn[:14].mean()
        for q in range(15, n):
            au = (au * 13 + up[q - 1]) / 14
            ad = (ad * 13 + dn[q - 1]) / 14
        rsi = 100.0 if ad <= 0 else 100 - 100 / (1 + au / ad)
    # 6주 주봉 종가 밴드 안 위치 (완료된 주 6개 기준)
    wpos = None
    try:
        wc = pd.Series(c, index=df.index).resample("W-FRI").last().dropna()
        if len(wc) >= 7:
            six = wc.values[-7:-1]
            # 폭이 2% 미만이면 의미 없는 값(거래정지·횡보) → 버린다
            if six.max() > six.min() and (six.max() - six.min()) / six.max() >= 0.02:
                wpos = float((c[i] - six.min()) / (six.max() - six.min()) * 100)
    except Exception:
        pass
    return dict(close=float(c[i]), open=float(df["Open"].values[i]),
                ret3=float((c[i] / c[i - 3] - 1) * 100) if i >= 3 else 0.0,
                ret1=float((c[i] / c[i - 1] - 1) * 100) if i > 0 else 0.0,
                prev_close=float(c[i - 1]) if i > 0 else float(c[i]),
                atr=float(atr[i] * 100), amt=float(amt20[i]),
                pos=float((c[i] - lo30[i]) / (hi30[i] - lo30[i]) * 100),
                depth=depth, wpos=wpos, rsi=rsi,
                lo30=float(lo30[i]), hi30=float(hi30[i]))


def _ndq():
    """오늘 아침 마감한 미국장 등락 → 매수 시점 판단"""
    from datetime import datetime
    today = int(datetime.now().strftime("%Y%m%d"))
    _sh, _d = shift_to_close(today)
    return dict(drop=(round(_d, 2) if _d is not None else None),
                shift=bool(_sh), thr=-2.0)


def evaluate(code, df, sig, limit):
    """다음 거래일 아침 매수 기준 결과 계산.

    시가 < 전일 종가 → 시가 체결 / 그 외 → 전일 종가 지정가(저가 닿으면 체결)
    """
    days = [int(x.strftime("%Y%m%d")) for x in df.index]
    if sig not in days:
        return None
    i = days.index(sig)
    e = i + 1
    if e >= len(df):
        return dict(status="매수 대기", net=0.0, days=0, entry=None,
                    exit=None, kind=None)
    o = df["Open"].values.astype(float)
    c = df["Close"].values.astype(float)
    h = df["High"].values.astype(float)
    l = df["Low"].values.astype(float)
    _shift, _ = shift_to_close(days[e])
    if _shift:                      # 나스닥 급락 다음날 → 그날 종가 매수
        px = float(c[e])
        _st = e + 1
    else:
        prev = float(limit)
        if float(o[e]) < prev:
            px = float(o[e])
        elif float(l[e]) <= prev:
            px = prev
        else:
            return dict(status="미체결", net=0.0, days=0, entry=None,
                        exit=None, kind="미체결")
        _st = e
    lv = [px * (1 - BUY_GAP) ** k for k in range(3)]
    tg = [x * (1 + SELL_GAP) for x in lv]
    stop_px = px * (1 - AUTO_STOP)
    # 지정가 체결(시가>전일종가)이면 당일 고가가 체결 전일 수 있으므로 종가로 판정
    limit_entry = (not _shift) and abs(px - float(o[e])) > 1e-9
    held = [True, False, False]
    net = 0.0
    exit_kind = None
    exit_day = None
    for dd in range(_st - e, _st - e + HOLD):
        j = e + dd
        if j >= len(df):
            break
        for k in range(1, 3):
            if not held[k] and float(l[j]) <= lv[k]:
                held[k] = True
        for k in range(3):
            if not held[k]:
                continue
            hit = (float(h[j]) >= tg[k]) if (dd > 0 or not limit_entry) else (float(c[j]) >= tg[k])
            if hit:
                held[k] = False
                net += AMTS[k] * 10_000 * (SELL_GAP - FEE)
                exit_day = int(df.index[j].strftime("%Y%m%d"))
        if any(held) and float(l[j]) <= stop_px:   # 장중 자동매도 (-3.5%)
            _fill = min(stop_px, float(o[j])) if float(o[j]) < stop_px else stop_px
            for k in range(3):
                if held[k]:
                    net += AMTS[k] * 10_000 * (_fill / lv[k] - 1 - FEE)
                    held[k] = False
            exit_kind = "자동 손절"
            exit_day = int(df.index[j].strftime("%Y%m%d"))
            break
        if any(held) and float(c[j]) < lv[2]:      # 종가가 3차 아래면 그날 청산
            for k in range(3):
                if held[k]:
                    net += AMTS[k] * 10_000 * (float(c[j]) / lv[k] - 1 - FEE)
                    held[k] = False
            exit_kind = "손절선 청산"
            exit_day = int(df.index[j].strftime("%Y%m%d"))
            break
        if not any(held):
            exit_kind = exit_kind or "전량익절"
            break
    if any(held):
        full = _st + HOLD - 1               # 만기 (매수 후 3거래일)
        if full <= len(df) - 1:
            for k in range(3):
                if held[k]:
                    net += AMTS[k] * 10_000 * (float(c[full]) / lv[k] - 1 - FEE)
            exit_kind = exit_kind or "만기 청산"
            exit_day = int(df.index[full].strftime("%Y%m%d"))
        else:
            j = len(df) - 1
            for k in range(3):
                if held[k]:
                    net += AMTS[k] * 10_000 * (float(c[j]) / lv[k] - 1 - FEE)
            return dict(status="보유중", net=net / SLOT * 100, days=j - e,
                        entry=int(df.index[e].strftime("%Y%m%d")),
                        exit=None, kind="보유중", px=px)
    return dict(status="청산완료", net=net / SLOT * 100,
                days=min(HOLD, len(df) - 1 - e),
                entry=int(df.index[e].strftime("%Y%m%d")),
                exit=exit_day, kind=exit_kind or "전량익절", px=px)


def _market_close_min():
    """당일 장 마감 시각(분). data/market_hours.json 로 특수일 반영."""
    now = pd.Timestamp.now()
    key = now.strftime("%Y%m%d")
    try:
        cfg = json.loads((ROOT / "data" / "market_hours.json").read_text(encoding="utf-8"))
        v = cfg.get(key) or {}
        hh, mm = (v.get("close") or "15:30").split(":")
        return int(hh) * 60 + int(mm)
    except Exception:
        return 15 * 60 + 30


def _intraday_cut():
    """장 마감 +10분 전이면 오늘 봉은 미완성 — 신호일에서 제외."""
    now = pd.Timestamp.now()
    return now.hour * 60 + now.minute < _market_close_min() + 10, int(now.strftime("%Y%m%d"))


def fix_limits(picks, market_date):
    """모든 후보의 매수가를 신호일 확정 종가로 재확인."""
    fixed = 0
    for p in picks:
        d = load(p["code"])
        if d is None:
            continue
        days = [int(x.strftime("%Y%m%d")) for x in d.index]
        if p["sig"] not in days:
            continue
        real = float(d["Close"].values[days.index(p["sig"])])
        # 최근 10일 이내 신호는 네이버 확정 종가로 재확인 (PIT 지연·정정 보정)
        _recent = int((pd.Timestamp.now() - pd.Timedelta(days=10)).strftime("%Y%m%d"))
        if p["sig"] >= _recent:
            real = naver_close(p["code"], p["sig"]) or real
        if abs(real - float(p["limit"])) > 0.5:
            p["limit"] = round(real)
            fixed += 1
    return fixed


def main():
    codes = json.loads(UNIV.read_text(encoding="utf-8"))["codes"]
    master = pd.read_pickle(PIT / "master.pkl")
    names = dict(zip(master["code"].astype(str), master["name"].astype(str)))

    # 시장 최신 '완료' 거래일 — 표본 종목의 최빈 마지막 날짜 (일부만 갱신된 경우 대비)
    from collections import Counter
    cut_intraday, today_int = _intraday_cut()
    if PRECLOSE:
        cut_intraday = False            # 장중 후보 생성: 오늘 봉을 신호일로 사용
    _samp = []
    for _c in codes[:60]:
        d0 = load(_c)
        if d0 is None or not len(d0):
            continue
        if cut_intraday and int(d0.index[-1].strftime("%Y%m%d")) == today_int:
            d0 = d0.iloc[:-1]
        if len(d0):
            _samp.append(int(d0.index[-1].strftime("%Y%m%d")))
    market_date = Counter(_samp).most_common(1)[0][0] if _samp else None

    picks = json.loads(PICKS.read_text(encoding="utf-8")) if PICKS.exists() else []
    MPICK = ROOT / "data" / "minute_picks.json"
    minute_res = json.loads(MPICK.read_text(encoding="utf-8")) if MPICK.exists() else {}
    # 같은 종목 중복 보유 정리 — 가장 이른 보유만 남김
    _by_code = {}
    for _p in picks:
        _by_code.setdefault(_p["code"], []).append(_p)
    _drop = set()
    for _c, _lst in _by_code.items():
        if len(_lst) < 2:
            continue
        _opens = []
        for x in _lst:
            _dx = load(x["code"])
            if _dx is None:
                continue
            _rx = evaluate(x["code"], _dx, x["sig"], float(x["limit"]))
            if _rx and _rx.get("status") == "보유중":
                _opens.append(x["sig"])
        if len(_opens) > 1:
            _keep = min(_opens)
            for _sg in _opens:
                if _sg != _keep:
                    _drop.add((_c, _sg))
    if _drop:
        picks = [p for p in picks if (p["code"], p["sig"]) not in _drop]
        print(f"[INFO] 중복 보유 정리 {len(_drop)}건")
    seen = {(p["code"], p["sig"]) for p in picks}
    today = None
    added = []
    scanned = []
    # 이미 보유 중(청산 전)인 종목은 신규 신호에서 제외
    open_codes = set()
    held_codes = set()
    for _p in [x for x in picks if not x.get("skip")]:
        _d = load(_p["code"])
        if _d is None:
            continue
        _r = evaluate(_p["code"], _d, _p["sig"], float(_p["limit"]))
        if _r and _r.get("status") == "보유중":
            open_codes.add(_p["code"])
            held_codes.add(_p["code"])
    _mkx = pd.read_csv(ROOT / "data" / "ks11.csv", parse_dates=["Date"]).set_index("Date")
    _calx = [int(d.strftime("%Y%m%d")) for d in _mkx.index]
    _recent = {_p["code"] for _p in picks
               if (not _p.get("skip")) and _p.get("sig")
               and len([d for d in _calx if d > _p["sig"]]) <= HOLD}
    open_codes |= _recent           # 최근 HOLD일 내 매수분도 재매수 금지
    if open_codes:
        print(f"[INFO] 보유중 매수 제외 {len(open_codes)}종목")

    market_date_str = (pd.Timestamp(str(market_date)).strftime("%Y-%m-%d")
                       if market_date else None)
    LIVE = _live_quotes(codes) if PRECLOSE else {}
    if PRECLOSE:
        print(f"[INFO] 장중 시세 {len(LIVE)}종목 수신")
    cand = []
    _fmap = {}
    halted = []
    surged = 0
    for code in codes:
        if code[-1] in PREF_TAIL:      # 우선주 제외
            continue
        _held = code in open_codes     # 보유중이면 표시만 하고 매수 안 함
        df = load(code)
        if df is None:
            continue
        if PRECLOSE and code in LIVE:
            df = _append_live(df, LIVE[code], today_int)
        if cut_intraday and int(df.index[-1].strftime("%Y%m%d")) == today_int:
            df = df.iloc[:-1]                  # 미완성 당일 봉 제외
        f = features(df)
        if not f:
            continue
        _fmap[code] = f
        sig = int(df.index[-1].strftime("%Y%m%d"))
        # 마지막 체결일이 너무 오래됐거나 최근 20일 가격이 얼어붙은 종목은 제외
        _last = df.index[-1]
        _gap_days = ((pd.Timestamp(market_date_str) - _last).days
                     if market_date_str else 0)
        _frozen = float((df["High"].tail(20) - df["Low"].tail(20)).max())
        if _gap_days > 7 or _frozen <= 0:
            halted.append((code, names.get(code, code), int(_gap_days), _frozen))
            continue
        scanned.append(sig)
        # PIT 종가가 확정 전 값일 수 있음 → 최신 거래일이면 네이버 확정가로 보정
        if sig == market_date:
            real = naver_close(code, sig)
            if real and abs(real - f["close"]) > 0.5:
                f["close"] = real
                lo, hi = min(f["lo30"], real), max(f["hi30"], real)
                f["pos"] = (real - lo) / max(hi - lo, 1e-9) * 100
        _s1d = f.get("ret1", 0.0) > SURGE_1D    # 당일 급등
        _s3d = f["ret3"] > SURGE_MAX           # 3일 급등
        cond = []
        if f["amt"] >= MIN_AMT and f["amt"] <= 37.51 and f["pos"] >= 89.47:
            cond.append("A")
        if f["amt"] >= MIN_AMT and f["amt"] <= 37.51 and f["atr"] <= 5.85:
            cond.append("B")
        if "A" not in cond or (code, sig) in seen:   # 모의는 A(밴드 상단)만 추적
            continue
        if _s1d or _s3d:
            surged += 1                            # 매수는 막고 표에는 남긴다
        cand.append(dict(code=code, name=names.get(code, code), sig=sig,
                         limit=round(f["close"]), cond="+".join(cond), held=_held,
                         recent=(code in _recent and code not in held_codes),
                         s1d=_s1d, s3d=_s3d,
                         amt=round(f["amt"], 1), pos=round(f["pos"], 1),
                         atr=round(f["atr"], 2),
                         depth=(round(f["depth"], 1) if f.get("depth") is not None else None),
                         wpos=(round(f["wpos"], 1) if f.get("wpos") is not None else None),
                         tier=1 if (f.get("depth") is not None and f["depth"] > -5) else 0,
                         rsi=(round(f["rsi"], 1) if f.get("rsi") is not None else None),
                         hot=bool(f.get("rsi") is not None and f["rsi"] > RSI_MAX),
                         open=round(f["open"]),
                         gap=round((f["open"] / max(f["prev_close"], 1e-9) - 1) * 100, 2),
                         score=cond_score(f["amt"], f["pos"], f["atr"])))

    today = Counter(scanned).most_common(1)[0][0] if scanned else market_date
    if surged:
        print(f"[INFO] 급등(3일 {SURGE_MAX:.0f}%↑) 제외 {surged}건")
    if halted:
        print(f"[INFO] 거래정지·정체 제외 {len(halted)}건: "
              + ", ".join(f"{n}({d}일)" for _, n, d, _ in halted[:6]))
    cool_on, cool_pct = (COOLDOWN and market_cooldown(today)) or (False, None)
    # 15:18에 확정된 날은 저녁 실행에서 신규 매수 추가 금지
    seal = {}
    if SEAL.exists():
        try:
            seal = json.loads(SEAL.read_text(encoding="utf-8"))
        except Exception:
            seal = {}
    if PRECLOSE and today:
        seal[str(today)] = "preclose"
        SEAL.write_text(json.dumps(seal, ensure_ascii=False), encoding="utf-8")
    _sealed = (not PRECLOSE) and (not FINAL) and today and seal.get(str(today)) == "preclose"
    _past = today != int(pd.Timestamp.now().strftime("%Y%m%d"))   # 지난 날짜 소급 등록 금지
    # 최신 거래일 신호만 등록 (거래정지·데이터 미갱신 종목의 옛 신호 배제)
    for rec in ([] if cool_on else cand):
        if rec["sig"] != today or (rec["code"], rec["sig"]) in seen:
            continue
        if _sealed or _past:   # 확정된 날 / 지난 날짜는 신규 등록 안 함
            continue
        _skip = ("급등 제외" if (rec.get("s1d") or rec.get("s3d"))
                 else ("과열 제외" if rec.get("hot") else None))
        rec["skip"] = _skip   # 기록은 하되 매수 대상에서는 제외
        picks.append(rec)
        if _skip is None:
            added.append(rec)
        seen.add((rec["code"], rec["sig"]))

    # ── 20:00 확정 종가 기준으로 오늘 후보의 매수/제외를 다시 판정
    if FINAL and today:
        _rej = 0
        for _p in picks:
            if _p.get("sig") != today:
                continue
            _f = _fmap.get(_p["code"])
            if not _f:
                continue
            _s = ("급등 제외" if ((_f.get("ret1") or 0) > SURGE_1D or (_f.get("ret3") or 0) > SURGE_MAX)
                  else ("과열 제외" if (_f.get("rsi") is not None and _f["rsi"] > RSI_MAX) else None))
            if _p.get("skip") != _s:
                _p["skip"] = _s
                _rej += 1
            _p["rsi"] = round(_f["rsi"], 1) if _f.get("rsi") is not None else None
        if _rej:
            print(f"[INFO] 확정 종가 기준 제외 재판정 {_rej}건")
    # 최근 30일 밖 신호는 정리
    cutoff = int((pd.Timestamp.now() - pd.Timedelta(days=30)).strftime("%Y%m%d"))
    picks = [p for p in picks if p["sig"] >= cutoff and p["code"][-1] not in PREF_TAIL]
    if cut_intraday:   # 장중 실행 시 당일(미완성) 후보 제거
        picks = [p for p in picks if p["sig"] != today_int]
    if cool_on:      # 쿨다운 날 신호는 원장에서 제외
        picks = [p for p in picks if p["sig"] != today]
    PICKS.write_text(json.dumps(picks, ensure_ascii=False, indent=1), encoding="utf-8")

    fixed = fix_limits(picks, market_date)
    if fixed:
        PICKS.write_text(json.dumps(picks, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[INFO] 지정가 보정 {fixed}건 (신호일 확정 종가)")

    rows = []
    for p in picks:
        df = load(p["code"])
        if df is None:
            continue
        if p.get("skip"):
            r = dict(status="제외", net=0.0, days=0, entry=None, exit=None,
                     kind=p.get("skip"))
        else:
            r = evaluate(p["code"], df, p["sig"], float(p["limit"]))
            if r is None:
                r = dict(status="대기", net=0.0, days=0, entry=None, exit=None)
        rows.append({**p, **r})

    trade_rows = [r for r in rows if r["status"] != "제외"]
    done = [r for r in rows if r["status"] == "청산완료"]
    fills = [r for r in trade_rows if r["status"] not in ("미체결", "대기")]
    holding = [r for r in rows if r["status"] == "보유중"]
    tot = sum(r["net"] for r in done)
    summary = dict(
        picks=len(trade_rows), entries=len(fills), filled=len(fills),
        done=len(done), holding=len(holding),
        fill_rate=round(len(fills) / max(len(trade_rows), 1) * 100, 1),
        win=round(sum(1 for r in done if r["net"] > 0) / max(len(done), 1) * 100, 1),
        skipped=len(rows) - len(trade_rows),
        avg=round(tot / max(len(done), 1), 3), tot=round(tot, 1),
        period=dict(start=min((r["sig"] for r in fills), default=None),
                    end=max((r["sig"] for r in fills), default=None)))

    # 오늘 후보
    keys = ("code", "name", "limit", "cond", "amt", "pos", "atr", "score", "open", "gap",
            "depth", "wpos", "tier", "rsi", "hot")
    # 원장에 남은 옛 종목(상폐·거래정지)까지 걸러낸다 — 유니버스에서 빠져 스캔되지 않는 경우가 있다
    def _stale_codes(cs):
        out = set()
        for _c in cs:
            try:
                _d = pd.read_pickle(PIT / f"{_c}.pkl")
                _d = _d[(_d["Volume"] > 0) & (_d["High"] > 0)]
                if len(_d) == 0:
                    out.add(_c)
                elif market_date_str and (pd.Timestamp(market_date_str) - _d.index[-1]).days > 7:
                    out.add(_c)
            except Exception:
                out.add(_c)
        return out
    _halted_all = ({c for c, _, _, _ in halted}
                   | _stale_codes({r["code"] for r in rows} | {p["code"] for p in picks}))
    # 거래정지·상폐 종목이 원장에 매수 가능 상태로 남지 않게 표시
    _n_stop = 0
    for _p in picks:
        if _p["code"] in _halted_all and not _p.get("skip"):
            _p["skip"] = "거래정지"
            _n_stop += 1
    if _n_stop:
        print(f"[INFO] 거래정지 후보 제외 표시 {_n_stop}건")
        # 앞선 write(608줄) 뒤에 표시했으므로 다시 저장해야 반영된다
        PICKS.write_text(json.dumps(picks, ensure_ascii=False, indent=1), encoding="utf-8")
    todays = [{k: r.get(k) for k in keys} for r in rows
              if r["sig"] == today and r["code"] not in _halted_all]
    for t in todays:                      # 원장에 없는 값은 즉석 계산
        _f = _fmap.get(t["code"]) or {}
        # 매 실행마다 새로 계산한 값으로 덮어쓴다 (원장에 남은 옛 값 방지)
        t["rsi"] = round(_f["rsi"], 1) if _f.get("rsi") is not None else None
        t["hot"] = bool(_f.get("rsi") is not None and _f["rsi"] > RSI_MAX)
        t["depth"] = round(_f["depth"], 1) if _f.get("depth") is not None else None
        t["wpos"] = round(_f["wpos"], 1) if _f.get("wpos") is not None else None
        t["tier"] = 1 if (_f.get("depth") is not None and _f["depth"] > -5) else 0
        if t.get("score") is None:
            t["score"] = cond_score(t["amt"], t["pos"], t["atr"])
        if t.get("open") is None:
            _d = load(t["code"])
            _f = features(_d) if _d is not None else None
            if _f:
                t["open"] = round(_f["open"])
                t["gap"] = round((_f["open"] / max(_f["prev_close"], 1e-9) - 1) * 100, 2)
    if not todays and cool_on:     # 쿨다운 날은 참고용으로만 표시
        todays = [{k: c.get(k) for k in keys} for c in cand if c["sig"] == today]
    todays.sort(key=lambda t: ("A" not in t["cond"], -t["amt"]))
    for t in todays:
        t["rungs"] = [round(t["limit"] * (1 - BUY_GAP) ** k)
                      for k in range(3)]
        t["stop"] = round(t["limit"] * (1 - BUY_GAP) ** 2)

    # 청산 유형 분포 + 일별 누적 곡선
    kinds = {}
    for r in done:
        k = r.get("kind") or "기타"
        kinds[k] = kinds.get(k, 0) + 1
    byday = {}
    for r in done:   # 완료(실현) 기준 누적
        d0 = r.get("exit") or r["sig"]
        e = byday.setdefault(d0, dict(n=0, net=0.0))
        e["n"] += 1
        e["net"] += r["net"]
    curve = []
    cum = 0.0
    for d0 in sorted(byday):
        cum += byday[d0]["net"]
        curve.append(dict(day=d0, n=byday[d0]["n"],
                          net=round(byday[d0]["net"], 2), cum=round(cum, 2)))
    summary["kinds"] = kinds
    summary["days"] = len(curve)
    summary["best"] = round(max([r["net"] for r in done], default=0), 2)
    summary["worst"] = round(min([r["net"] for r in done], default=0), 2)

    # 최근 3거래일 (신호가 없던 날도 빈 칸으로 표시)
    _mk0 = pd.read_csv(ROOT / "data" / "ks11.csv", parse_dates=["Date"]).set_index("Date")
    _cal = [int(d.strftime("%Y%m%d")) for d in _mk0.index
            if int(d.strftime("%Y%m%d")) <= (today or 0)]
    _base_sigs = list(_cal[-3:][::-1]) if _cal else []
    # 아직 보유중인 포지션이 있으면 그 신호일도 포함 (오래돼도 표시)
    _open_sigs = sorted({r["sig"] for r in rows if r.get("status") == "보유중"},
                        reverse=True)
    _sigs = sorted(set(_base_sigs) | set(_open_sigs) | ({today} if today else set()),
                   reverse=True)[:6]
    # 쿨다운 차단일 (사유 표기용)
    _mk = pd.read_csv(ROOT / "data" / "ks11.csv", parse_dates=["Date"]).set_index("Date")
    _md = [int(d.strftime("%Y%m%d")) for d in _mk.index]
    _mr = _mk["Close"].pct_change() * 100
    _blocked = set()          # 쿨다운 폐지 — 급락일 표시 없음
    days_out = []
    _cal_all = sorted(set(list(_cal) if _cal else []) | ({today} if today else set()))
    for _sg in _sigs:
        _later = [d for d in _cal_all if d > _sg]
        _dist = len(_later)
        items = []
        _extra = []
        if _sg == today:
            _open_map = {_p["code"]: _p for _p in picks
                         if _p.get("sig", 0) <= _sg}
            _extra = [dict(code=c["code"], name=c["name"],
                           sig=_open_map.get(c["code"], {}).get("sig", c["sig"]),
                           limit=_open_map.get(c["code"], {}).get("limit", c["limit"]),
                           cond=c.get("cond"), amt=c.get("amt"), pos=c.get("pos"),
                           atr=c.get("atr"), score=c.get("score"), held=True)
                      for c in cand if c["sig"] == _sg and c.get("held")]
        _seen_codes = {x["code"] for x in picks if x["sig"] == _sg}
        _extra = []          # 원장에 없는 조건 충족 종목도 표에 남긴다
        if _sg == today:
            _extra = [dict(code=c["code"], name=c["name"], sig=c["sig"],
                           limit=c["limit"], cond=c.get("cond"), amt=c.get("amt"),
                           pos=c.get("pos"), atr=c.get("atr"), score=c.get("score"),
                           open=c.get("open"), gap=c.get("gap"),
                           held=c.get("held"), recent=c.get("recent"),
                           s1d=c.get("s1d"), s3d=c.get("s3d"))
                      for c in cand
                      if c["sig"] == _sg and c["code"] not in _seen_codes]
        _halted = _halted_all
        for p in [x for x in picks if x["sig"] == _sg] + _extra:
            if p["code"] in _halted:      # 거래정지·정체 종목은 표에서 뺀다
                continue
            r = next((x for x in rows if x["code"] == p["code"] and x["sig"] == _sg), None)
            _mp = minute_res.get(f"{p['code']}:{_sg}")
            _mfill = _mstatus = _mkind = _mnet = None
            if _mp:
                _mfill = _mp.get("fill")
                _mstatus = _mp.get("status")
                _mkind = _mp.get("kind")
                _mnet = _mp.get("net")
            _rf = _fmap.get(p["code"]) if _sg == today else None
            d0 = load(p["code"])
            op = gp = None
            if d0 is not None:
                ds = [int(x.strftime("%Y%m%d")) for x in d0.index]
                if _sg in ds:
                    i0 = ds.index(_sg)
                    if i0 + 1 < len(d0):
                        op = float(d0["Open"].values[i0 + 1])
                        gp = round((op / float(p["limit"]) - 1) * 100, 2)
            _st = round(float(p["limit"]) * 0.970225)
            _cur = _hold = _under = None
            _entry = _sg                          # 신호일 종가 매수
            # 아침 매수: 신호일 다음 거래일에 사므로, 신호일 당일엔 항상 매수 예정
            _closed = _sg < int(pd.Timestamp.now().strftime("%Y%m%d"))
            if d0 is not None:
                ds2 = [int(x.strftime("%Y%m%d")) for x in d0.index]
                if _sg in ds2:
                    _hold = len(ds2) - 1 - ds2.index(_sg)
                    _cur = float(d0["Close"].values[-1])
            if PRECLOSE and p["code"] in LIVE:
                _cur = LIVE[p["code"]][3]        # 장중 현재가로 손절선 판정
            if _cur is None:
                _cur = naver_close(p["code"], int(pd.Timestamp.now().strftime("%Y%m%d")))
            if _cur:
                # 아직 보유 중인 포지션만 손절선 이탈로 본다
                _under = bool(_cur < _st and (r or {}).get("status") == "보유중")
            items.append(dict(code=p["code"], name=p["name"], limit=p["limit"],
                              stop=_st, cur=(round(_cur) if _cur else None),
                              under=_under, hold=_hold,
                              score=p.get("score"), cond=p.get("cond"),
                              amt=p.get("amt"), pos=p.get("pos"), atr=p.get("atr"),
                              rsi=((_rf.get("rsi") if _rf else None) or None),
                              depth=(round(_rf["depth"], 1) if (_rf and _rf.get("depth") is not None) else None),
                              wpos=(round(_rf["wpos"], 1) if (_rf and _rf.get("wpos") is not None) else None),
                              tier=(1 if (_rf and _rf.get("depth") is not None
                                          and _rf["depth"] > -5) else 0),
                              open=(round(op) if op else None), gap=gp,
                              held=bool(p.get("held")),
                              status=(("보유중" if p.get("held") else
                                       "최근 매수" if p.get("recent") else
                                       "급등 제외" if (p.get("s1d") or p.get("s3d")) else
                                       "과열 제외" if (_sg == today and ((_rf or {}).get("rsi") or 0) > RSI_MAX) else
                                       _mstatus or
                                       ("매수 예정" if (_hold is None or (_hold == 0 and not _closed))
                                        else (r or {}).get("status", "대기")))),
                              kind=(_mkind or (r or {}).get("kind")),
                              fill=(_mfill or (round((r or {}).get("px")) if (r or {}).get("px") else None)),
                              src=("분봉" if _mp else "일봉"),
                              net=round((_mnet if _mnet is not None else (r or {}).get("net", 0)), 2)))
        if _sg == today:      # 오늘 표는 신호 목록 — 보유중·최근 매수도 '매수 예정'으로 통일
            for _it in items:
                if _it["status"] not in ("급등 제외", "과열 제외", "제외"):
                    _r = _it.get("rsi")
                    _it["status"] = ("과열 제외" if (_r is not None and _r > RSI_MAX)
                                     else "매수 대기")
        items.sort(key=lambda x: (-(x["score"] or 0)))
        _why = ("기록 없음" if not items else "")
        days_out.append(dict(sig=_sg, dist=_dist, n=len(items), items=items, why=_why))

    # 오늘 청산된 종목 (표 음영용)
    _td = int(pd.Timestamp.now().strftime("%Y%m%d"))
    _ct = {}
    for r in done:
        if r.get("exit") != _td:
            continue
        e = _ct.setdefault(r["code"], dict(code=r["code"], name=r["name"], net=0.0,
                                           kinds=[], exit=r.get("exit")))
        e["net"] = round(e["net"] + r["net"], 2)
        if r.get("kind"):
            e["kinds"].append(r["kind"])
    closed_today = list(_ct.values())

    out = dict(updated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
               closed_today=closed_today,
               days=days_out,
               cooldown=dict(on=bool(cool_on), pct=cool_pct, thr=-3.0),
               nasdaq=_ndq(),
               curve=curve[-40:],
               sig_date=today, summary=summary,
               today=todays,
               recent=sorted(rows, key=lambda r: -r["sig"])[:12],
               ledger=[dict(code=r["code"], name=r["name"], sig=r["sig"],
                            status=r.get("status"), kind=r.get("kind"),
                            net=round(r.get("net", 0), 2), entry=r.get("entry"),
                            exit=r.get("exit"), days=r.get("days"),
                            px=(round(r["px"]) if r.get("px") else None))
                       for r in sorted(rows, key=lambda x: (-x["sig"], x["name"]))],
               rule=dict(gap=BUY_GAP * 100, sell=SELL_GAP * 100, amts=AMTS, slot=SLOT, hold=HOLD,
                         cond_a="거래대금 ≤ 37.5억 & 밴드위치 ≥ 89.5%",
                         cond_b="거래대금 ≤ 37.5억 & ATR ≤ 5.85%",
                         min_amt=MIN_AMT,
                         entry="전일 종가 지정가", stop="종가가 3차 가격(-3%) 아래면 그날 청산 (1~3일차 매일 적용)"))
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    if cool_on:
        print(f"[INFO] ⛔ 급락 쿨다운 — 신호일 KOSPI {cool_pct:+.2f}% · 신규 진입 중단")
    print(f"[INFO] 신호일 {today} · 오늘 후보 {len(todays)}건 · 신규 {len(added)}건 · "
          f"누적 {len(rows)}건(체결 {len(fills)}) · 완료 {len(done)}건 "
          f"승률 {summary['win']}% 평균 {summary['avg']:+.3f}% 합계 {summary['tot']:+.1f}%")
    for t in todays:
        print(f"   {t['name']:<12} {t['cond']} 지정가 {t['limit']:>8,.0f} "
              f"차수 {t['rungs']} 손절선 {t['stop']:>8,.0f} · 거래대금 {t['amt']}억")


if __name__ == "__main__":
    main()
