"""Python port of the Pine v6 indicator "HTF Sweep/Rejection + LTF BOS Bias".

Closed bars only. `run(chart, tf, frames, P)` returns a `Result` with everything the Streamlit page draws
(lines, labels, boxes, dots, A/V levels, table rows, entry events).

Supported chart timeframes: 15m, 30m, 2h, 4h, 1d, 1w, 1M (1M is an extension of the Pine script: monthly chart = Quarterly / Monthly).
Mapping rules copied from Pine (request.security, lookahead_on + [1]): a chart bar only sees the values of the
LAST COMPLETED higher-timeframe bar.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NAN = float("nan")
STEP = {"15m": pd.Timedelta(minutes=15), "30m": pd.Timedelta(minutes=30), "2h": pd.Timedelta(hours=2), "4h": pd.Timedelta(hours=4),
        "1d": pd.Timedelta(days=1), "1w": pd.Timedelta(days=7), "1M": pd.Timedelta(days=31)}
SUPPORTED = ["15m", "30m", "2h", "4h", "1d", "1w", "1M"]
SESSION_TFS = ("15m", "30m")          # timeframes that run the session sweep + CISD entry


def quarterly(monthly: pd.DataFrame) -> pd.DataFrame:
    """Quarterly candles built from CLOSED monthly candles (an unfinished quarter is dropped)."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    g = monthly.resample("QS")
    out = g.agg(agg).dropna(subset=["open"])
    cnt = g["close"].count().reindex(out.index)
    out = out[cnt >= 3]
    out.index = out.index.as_unit("ns")
    return out


def isn(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


@dataclass
class Params:
    left: int = 1
    right: int = 1
    scan_bars: int = 30
    show_labels: bool = True
    show_lines: bool = True
    show_bos: bool = True
    show_inv: bool = True
    show_wick: bool = True
    show_body: bool = True
    show_entry: bool = True
    show_sess: bool = True
    show_box: bool = True
    use_wd: bool = True            # bias for 30m entry: "Weekly / Daily" (True) or "Daily / H4"
    ny_clock: bool = False
    lon_only: bool = True
    max_cisd: int = 6
    req_body: bool = True
    sl_buf: float = 0.0
    show_sess_inv: bool = True     # 7H session 50% invalidation lines (from the 7H Session Profile script)
    htf_sources: tuple = ("H4", "H2")   # which closed HTF candles count as a sweep: "H4", "H2"
    show_entries: bool = False     # lite entry layer (entries.py): session / H4 sweep -> CISD, graded, SL/TP
    e_rr: float = 2.0
    e_sess: bool = False           # also use the 15m/30m session sweeps as triggers (default: H4 sweeps only)
    show_pd: bool = False          # premium/discount levels 0 / 0.5 / 1 of the latest swing legs (pdzone.py)
    pd_left: int = 10
    pd_keep: int = 2
    pd_h4_filter: bool = False     # H4 chart: a sweep only counts in premium (sell) / discount (buy) while levels exist
    pd_anchor: bool = True         # 0 / 1 on the lowest low / highest high of the leg (as TradingView draws them)
    pd_min_leg: float = None       # None = auto: 40 price points if price >= 100, else 0.5 % of price
    show_htf_sweep: bool = True    # reversal: a closed H4 / H2 candle sweeps the previous one -> 15m/30m CISD entry
    show_cont: bool = True         # continuation entries: break of a swing -> pullback sweep -> CISD (bias already confirmed)
    cont_mode: str = "break"       # "break": swing break -> pullback -> close above the last lower high (no sweep / CISD)
                                   # "cisd": swing break -> pullback sweep -> CISD
    cont_pivot: int = 2            # swing size (bars each side) used for the continuation entry
    cont_window: int = 48          # bars after the break in which the pullback sweep must happen
    check_validity: bool = True    # False = ignore the 7H 50% lines completely (every bias + sweep + CISD entry is valid)
    hide_invalid: bool = True      # remove the Sweep/CISD drawings of setups whose 7H 50% line was invalidated
    pd_filter: bool = False        # premium/discount filter: sells only above 50% of the range, buys only below
    pd_range: str = "1d"           # range = previous closed candle + current one, on "4h", "1d" or "1w"
    pd_fresh_bars: int = 6         # an entry at a low/high made within the last N chart bars counts as "new low/high" -> allowed
    pd_fresh_zone: float = 0.15    # ... or an entry inside the outer 15% of the range at that extreme
    pd_need_sweep: bool = False    # also require that the pullback peak swept the previous closed H4 high/low
    entry_mode: str = "market"     # "retest": limit at the midpoint of the signal candle; "market": enter at the signal close
    retest_bars: int = 4           # bars after the signal in which the limit order may fill (else "not filled")
    max_sl_adr: float = 0.0        # skip entries whose SL distance (entry -> SL) is > this x average daily range (0 = off)
    use_oc: bool = True            # "OC rejection" bias source (open-close level of two same-direction HTF candles)
    oc_age: int = 20               # an OC level stays active this many HTF candles (or until a candle closes through it)
    show_tp: bool = False
    rr: float = 2.0
    tz: str = "Asia/Kolkata"       # display timezone for the table date


@dataclass
class Result:
    T: pd.DatetimeIndex
    lines: list = field(default_factory=list)      # dict(x0,x1,y,color,dash,width)
    labels: list = field(default_factory=list)     # dict(x,y,text,color,bg,up(bool),size)
    boxes: list = field(default_factory=list)      # dict(start,end,high,low,name)
    dots: list = field(default_factory=list)       # dict(i,y,kind)  kind: wick_hi wick_lo body_hi body_lo
    levels: dict = field(default_factory=dict)     # {"A": array, "V": array} (nan outside window)
    table: list = field(default_factory=list)      # (key, value, colour-key)
    entries: list = field(default_factory=list)    # dict(i,time,kind,text)
    info: dict = field(default_factory=dict)
    stats: dict = None
    pd: dict = None


# ---------------------------------------------------------------------------- helpers
def ms(idx) -> np.ndarray:
    return ((pd.DatetimeIndex(idx) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy("int64")


_FADE = {"#f23645": "rgba(242,54,69,0.35)", "#089981": "rgba(8,153,129,0.35)", "#787b86": "rgba(120,123,134,0.35)"}


def _fade(col):
    return _FADE.get(col, col)


def to_ts(v) -> pd.Timestamp:
    return pd.Timestamp(int(v), unit="ms", tz="UTC")


def pivot_high(a: np.ndarray, L: int, R: int) -> np.ndarray:
    """ta.pivothigh: left side strictly lower, right side lower-or-equal; reported R bars late."""
    N = len(a)
    out = np.full(N, np.nan)
    for i in range(L + R, N):
        c = i - R
        if (a[c] > a[c - L:c]).all() and (a[c] >= a[c + 1:i + 1]).all():
            out[i] = a[c]
    return out


def pivot_low(a: np.ndarray, L: int, R: int) -> np.ndarray:
    N = len(a)
    out = np.full(N, np.nan)
    for i in range(L + R, N):
        c = i - R
        if (a[c] < a[c - L:c]).all() and (a[c] <= a[c + 1:i + 1]).all():
            out[i] = a[c]
    return out


def contain(t: np.ndarray, htf_open: np.ndarray) -> np.ndarray:
    """index of the HTF bar containing each timestamp (-1 before the first bar)."""
    return np.searchsorted(htf_open, t, side="right") - 1


def htf_signals(df: pd.DataFrame, L: int, R: int, use_oc: bool = True, oc_age: int = 20) -> dict:
    """Pine f_htf(), values per HTF bar *before* the [1] shift: sweeps, A/V rejections, A and V levels,
    plus the OC (open-close level) rejections and the price level that produced each signal."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    N = len(df)
    ph = pivot_high(np.maximum(o, c), L, R)
    pl = pivot_low(np.minimum(o, c), L, R)
    swH, swL, rejA, rejV, ocS, ocB = (np.zeros(N, bool) for _ in range(6))
    A, V = np.full(N, np.nan), np.full(N, np.nan)
    lvlBear, lvlBull = np.full(N, np.nan), np.full(N, np.nan)
    a = v = NAN
    aI = vI = -1
    marks: list = []                        # (k, text, dir, level, origin_k)
    bullOC: list = []                       # [level, created_index]: two bullish candles in a row -> level below price
    bearOC: list = []
    for k in range(N):
        if k > 0:
            swH[k] = h[k] > h[k - 1] and c[k] < h[k - 1]
            swL[k] = l[k] < l[k - 1] and c[k] > l[k - 1]
        rejA[k] = (not isn(a)) and h[k] >= a and max(o[k], c[k]) < a
        rejV[k] = (not isn(v)) and l[k] <= v and min(o[k], c[k]) > v
        if use_oc:
            bullOC[:] = [x for x in bullOC if k - x[1] <= oc_age and c[k] > x[0]]   # drop old / closed-through levels
            bearOC[:] = [x for x in bearOC if k - x[1] <= oc_age and c[k] < x[0]]
            tB = [x for x in bullOC if l[k] <= x[0] < c[k]]              # wick into the level, close back above
            tS = [x for x in bearOC if h[k] >= x[0] > c[k]]              # wick into the level, close back below
            touchB, touchS = [x[0] for x in tB], [x[0] for x in tS]
            ocB[k] = bool(touchB)
            ocS[k] = bool(touchS)
            for x in tS:
                marks.append((k, "Bear OC rej", -1, x[0], x[2]))
            for x in tB:
                marks.append((k, "Bull OC rej", 1, x[0], x[2]))
            bullOC[:] = [x for x in bullOC if x[0] not in touchB]        # a level is used once
            bearOC[:] = [x for x in bearOC if x[0] not in touchS]
        if swH[k]:
            marks.append((k, "High Sweep", -1, h[k - 1], k - 1))
        if swL[k]:
            marks.append((k, "Low Sweep", 1, l[k - 1], k - 1))
        if rejA[k]:
            marks.append((k, "A rej", -1, a, aI))
        if rejV[k]:
            marks.append((k, "V rej", 1, v, vI))
        # level that produced the signal (sweeps -> the swept extreme, rejections -> the A / V / OC level)
        if swH[k]:
            lvlBear[k] = h[k - 1]
        elif rejA[k]:
            lvlBear[k] = a
        elif ocS[k]:
            lvlBear[k] = max(touchS)
        if swL[k]:
            lvlBull[k] = l[k - 1]
        elif rejV[k]:
            lvlBull[k] = v
        elif ocB[k]:
            lvlBull[k] = max(touchB)
        if use_oc and k > 0:                # a new level is born when this candle and the previous one have the same colour
            if c[k] > o[k] and c[k - 1] > o[k - 1]:
                bullOC.append([c[k - 1], k, k - 1])
            if c[k] < o[k] and c[k - 1] < o[k - 1]:
                bearOC.append([c[k - 1], k, k - 1])
        if not isn(ph[k]):
            a, aI = ph[k], max(k - R, 0)
        if not isn(pl[k]):
            v, vI = pl[k], max(k - R, 0)
        A[k], V[k] = a, v
    return dict(swH=swH, swL=swL, rejA=rejA, rejV=rejV, ocS=ocS, ocB=ocB, lvlBear=lvlBear, lvlBull=lvlBull,
                high=h, low=l, time=ms(df.index).astype(float), A=A, V=V, marks=marks)


def map_prev(t: np.ndarray, htf_open: np.ndarray, arr: np.ndarray, fill=np.nan):
    """value of the last COMPLETED HTF bar for every timestamp in t."""
    k = contain(t, htf_open) - 1
    out = np.empty(len(t), dtype=arr.dtype if arr.dtype != bool else object)
    ok = k >= 0
    out[ok] = arr[k[ok]]
    out[~ok] = fill
    return out


def mapped_sig(t: np.ndarray, frame: pd.DataFrame, L: int, R: int, use_oc: bool = True, oc_age: int = 20) -> dict:
    s = htf_signals(frame, L, R, use_oc, oc_age)
    ho = ms(frame.index)
    m = {k: map_prev(t, ho, v, fill=(False if v.dtype == bool else np.nan)) for k, v in s.items() if k != "marks"}
    for k in ("swH", "swL", "rejA", "rejV", "ocS", "ocB"):
        m[k] = np.array([bool(x) for x in m[k]])
    k = contain(t, ho)
    m["newH"] = np.concatenate([[False], k[1:] != k[:-1]])
    return m


# ---------------------------------------------------------------------------- bias engine (f_engine)
def run_engine(df: pd.DataFrame, tf_step: pd.Timedelta, sig: dict, P: Params) -> dict:
    """Stateful BOS/bias machine, one step per bar of `df` (the 'BOS timeframe')."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t = ms(df.index)
    tc = t + int(tf_step / pd.Timedelta(milliseconds=1))
    N = len(df)
    L, R = P.left, P.right
    ePh = pivot_high(np.maximum(o, c), L, R)
    ePl = pivot_low(np.minimum(o, c), L, R)

    aLvl = vLvl = NAN
    aBar = vBar = None
    sLvl = sInv = sFrom = sInvT = sTime = NAN
    bLvl = bInv = bFrom = bInvT = bTime = NAN
    sDead = bDead = False
    d, state, src, srcTime = 0, 0, "None", NAN
    srcLvl = NAN
    useLvl = useInv = confT = lvlT = invT = NAN
    hT = lT = pHiT = pLoT = NAN
    hh = ll = NAN

    out = {k: [] for k in ("dir", "state", "src", "srcTime", "useLvl", "useInv", "confT", "lvlT", "invT", "srcLvl")}
    for n in range(N):
        newH = bool(sig["newH"][n])
        inW = n > N - 1 - P.scan_bars
        bearS = bool(sig["swH"][n] or sig["rejA"][n] or sig["ocS"][n])
        bullS = bool(sig["swL"][n] or sig["rejV"][n] or sig["ocB"][n])
        bearT = " + ".join(x for x, f in (("High sweep", sig["swH"][n]), ("A rejection", sig["rejA"][n]),
                                          ("OC rejection", sig["ocS"][n])) if f)
        bullT = " + ".join(x for x, f in (("Low sweep", sig["swL"][n]), ("V rejection", sig["rejV"][n]),
                                          ("OC rejection", sig["ocB"][n])) if f)
        eTime = sig["time"][n]
        if newH or isn(hh):
            pHiT, pLoT = hT, lT
            hh, ll, hT, lT = h[n], l[n], float(t[n]), float(t[n])
        else:
            if h[n] > hh:
                hh, hT = h[n], float(t[n])
            if l[n] < ll:
                ll, lT = l[n], float(t[n])

        cl = c[n]
        # 1. opposite BOS (flip)
        if not isn(sInv) and cl > sInv:
            sDead = True
        if not isn(bInv) and cl < bInv:
            bDead = True
        if state == 2 and ((d == -1 and cl > useInv) or (d == 1 and cl < useInv)):
            flip = -d
            leg = min(o[n], cl) if flip == 1 else max(o[n], cl)
            legT = float(t[n])
            i = 1
            while i < 499 and n - i >= 0 and t[n - i] >= invT:
                x = min(o[n - i], c[n - i]) if flip == 1 else max(o[n - i], c[n - i])
                if (x <= leg) if flip == 1 else (x >= leg):
                    leg, legT = x, float(t[n - i])
                i += 1
            d, src, srcTime = flip, "Opposite BOS (flip)", float(t[n])
            useLvl, useInv, lvlT, invT, confT = useInv, leg, invT, legT, float(tc[n])
            srcLvl = useLvl                      # the level that was broken

        # 2. new HTF signal (candle giving both directions ignored)
        fresh = False
        if inW and newH and bearS != bullS:
            newDir = -1 if bearS else 1
            if not (state == 2 and d == newDir):
                d, state = newDir, 1
                src = bearT if bearS else bullT
                srcTime = eTime
                srcLvl = float(sig["lvlBear"][n] if bearS else sig["lvlBull"][n])
                useLvl = useInv = NAN
                fresh = True

        # 3. LTF BOS by candle close
        dn = (not isn(vLvl)) and cl < vLvl
        up = (not isn(aLvl)) and cl > aLvl
        if dn:
            legTop, legTopT = max(o[n], cl), float(t[n])
            for i in range(0, max(min(n - vBar, 499) - 1, 0) + 1):
                if n - i < 0:
                    break
                if max(o[n - i], c[n - i]) >= legTop:
                    legTop, legTopT = max(o[n - i], c[n - i]), float(t[n - i])
            sLvl, sInv, sInvT = vLvl, legTop, legTopT
            sFrom = float(t[max(n - min(n - vBar, 499), 0)])
            sTime, sDead, vLvl = float(t[n]), False, NAN
        if up:
            legBot, legBotT = min(o[n], cl), float(t[n])
            for i in range(0, max(min(n - aBar, 499) - 1, 0) + 1):
                if n - i < 0:
                    break
                if min(o[n - i], c[n - i]) <= legBot:
                    legBot, legBotT = min(o[n - i], c[n - i]), float(t[n - i])
            bLvl, bInv, bInvT = aLvl, legBot, legBotT
            bFrom = float(t[max(n - min(n - aBar, 499), 0)])
            bTime, bDead, aLvl = float(t[n]), False, NAN

        # 4. confirm
        if state == 1:
            okBear = d == -1 and not sDead and (dn or (fresh and not isn(sTime) and not isn(pHiT) and sTime >= pHiT))
            okBull = d == 1 and not bDead and (up or (fresh and not isn(bTime) and not isn(pLoT) and bTime >= pLoT))
            if okBear or okBull:
                state = 2
                useLvl = sLvl if okBear else bLvl
                useInv = sInv if okBear else bInv
                confT = float(tc[n]) if (dn if okBear else up) else float(t[n])
                lvlT = sFrom if okBear else bFrom
                invT = sInvT if okBear else bInvT

        # 5. store newly confirmed LTF pivots
        if not isn(ePh[n]):
            aLvl, aBar = ePh[n], n - R
        if not isn(ePl[n]):
            vLvl, vBar = ePl[n], n - R

        for k, v in zip(out, (d, state, src, srcTime, useLvl, useInv, confT, lvlT, invT, srcLvl)):
            out[k].append(v)
    return {k: (np.array(v, dtype=object) if k == "src" else np.array(v, dtype=float)) for k, v in out.items()}


def map_engine(t_chart: np.ndarray, run_df: pd.DataFrame, eng: dict) -> dict:
    """Chart bar sees the engine output of the last COMPLETED run bar (f_h4()/f_wd() use [1])."""
    k = contain(t_chart, ms(run_df.index)) - 1
    ok = k >= 0
    m = {}
    for key, arr in eng.items():
        if key == "src":
            col = np.full(len(t_chart), "None", dtype=object)
        else:
            col = np.full(len(t_chart), 0.0 if key in ("dir", "state") else np.nan)
        col[ok] = arr[k[ok]]
        m[key] = col
    return m


# ---------------------------------------------------------------------------- sessions
def _lvl_name(src: str) -> str:
    """What the 'HTF level' card value is, for the (first) source in the label."""
    if "Opposite BOS" in src:
        return "broken level"
    first = src.split(" + ")[0]
    return {"High sweep": "swept high", "Low sweep": "swept low", "A rejection": "A level", "V rejection": "V level",
            "OC rejection": "OC level"}.get(first, "level")


def _sess(s: str) -> tuple[int, int]:
    a, b = s.split("-")
    return int(a[:2]) * 60 + int(a[2:]), int(b[:2]) * 60 + int(b[2:])


def _in(m: np.ndarray, s: int, e: int) -> np.ndarray:
    return (m >= s) & (m < e) if s < e else (m >= s) | (m < e)


# ---------------------------------------------------------------------------- main
def run(chart: pd.DataFrame, tf: str, frames: dict, P: Params) -> Result:
    """chart: closed bars of timeframe `tf`; frames: closed '4h', '1d', '1w' DataFrames."""
    if tf not in SUPPORTED:
        raise ValueError(f"unsupported timeframe {tf}; use one of {SUPPORTED}")
    T = chart.index
    R = Result(T=T)
    N = len(chart)
    o, h, l, c = (chart[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t = ms(T)
    step_c = STEP[tf]
    L, Rr = P.left, P.right
    inWin = np.arange(N) > N - 1 - P.scan_bars

    # chart-level HTF signal frame (marks, A/V lines) and BOS-engine configuration
    htf_name = {"15m": "1w" if P.use_wd else "1d", "30m": "1w" if P.use_wd else "1d", "2h": "1d", "4h": "1d", "1d": "1w", "1w": "1M", "1M": "3M"}[tf]
    htf_df = frames[htf_name]
    S = mapped_sig(t, htf_df, L, Rr, P.use_oc, P.oc_age)

    if tf in ("4h", "1d", "1w", "1M"):           # engine runs on the chart bars
        run_df, tf_df, direct = chart, frames[{"4h": "1d", "1d": "1w", "1w": "1M", "1M": "3M"}[tf]], True
        run_step = step_c
    else:                                        # 2h / 30m: engine on a bigger bar, then [1]-mapped
        run_name, tf_name = ("1d", "1w") if (tf in SESSION_TFS and P.use_wd) else ("4h", "1d")
        run_df, tf_df, direct = frames[run_name], frames[tf_name], False
        run_step = STEP[run_name]
    tr = ms(run_df.index)
    ES = mapped_sig(tr, tf_df, L, Rr, P.use_oc, P.oc_age)
    eng = run_engine(run_df, run_step, ES, P)
    E = eng if direct else map_engine(t, run_df, eng)
    dr, stt, src, srcT, uL, uI, cT, lT_, iT = (E[k] for k in ("dir", "state", "src", "srcTime", "useLvl",
                                                              "useInv", "confT", "lvlT", "invT"))
    srcL = E["srcLvl"]

    # HTF candle high/low times (for signal labels)
    newHtf = S["newH"]
    hh = ll = NAN
    hiT = loT = pHiT = pLoT = NAN

    htf_lbl: list = []                           # [dict(dir, ...)]
    bias_lines: list = []
    bias_lbls: list = []
    hist: list = []                 # faded BOS / invalid drawings of earlier confirmations
    sweep_lbls: list = []
    sweep_lines: list = []
    htf_lines: list = []
    c_tags: dict = {}                            # 4h chart: bar index -> ["C1", "C2", "C3"] around each drawn sweep
    pdc = None                                   # per-bar premium/discount leg (only for the H4 sweep filter)
    if tf == "4h" and P.pd_h4_filter:
        import pdzone as PZ
        pdc = PZ.legs_on_bars(o, h, l, c, left=P.pd_left, min_leg=P.pd_min_leg, keep=P.pd_keep, anchor=P.pd_anchor)[1]
    lastMark = NAN
    drawn = NAN
    inv_line = inv_text = None

    # sessions
    tzs = "America/New_York" if P.ny_clock else "Asia/Kolkata"
    loc = T.tz_convert(tzs)
    mins = (loc.hour * 60 + loc.minute).to_numpy()
    sa, sl_, sn = ("1900-0200", "0200-0900", "0900-1600") if P.ny_clock else ("0430-1130", "1130-1830", "1830-0130")
    inA, inL, inN = (_in(mins, *_sess(s)) for s in (sa, sl_, sn))
    refH_a, refL_a = np.full(N, np.nan), np.full(N, np.nan)
    sid_a = np.where(inA, 1, np.where(inL, 2, np.where(inN, 3, 0)))
    aH = aL = lH = lL = nH = nL = NAN
    box = None
    # 7H session 50% invalidation (port of the 7H Session Profile script)
    sh = sl_x = so = sc = NAN
    s_start, s_name = None, ""
    inv_lvl, inv_dir, inv_alive, inv_name = NAN, 0, False, ""
    inv_lines, inv_lbls = [], []
    cur_inv = None
    today_start = 0
    cp = P.cont_pivot
    cpH, cpL = pivot_high(h, cp, cp), pivot_low(l, cp, cp)
    c_hi = c_lo = NAN
    cst = {sg: dict(broke=False, brk=None, minor=NAN, minor_i=None, armed=False, sw=None, ext=NAN, lvl=NAN)
           for sg in (1, -1)}
    sess_hit = set()
    harm = {1: {}, -1: {}}
    htf_arms: dict = {}
    if tf in SESSION_TFS and P.show_htf_sweep:
        lim = int(step_c / pd.Timedelta(milliseconds=1)) * 1.01
        for nm, key in (("H4", "4h"), ("H2", "2h")):
            fdf = frames.get(key)
            if nm not in P.htf_sources or fdf is None or len(fdf) < 3:
                continue
            fo, fh, fl, fc = (fdf[k].to_numpy(float) for k in ("open", "high", "low", "close"))
            ftc = ms(fdf.index) + int(STEP[key] / pd.Timedelta(milliseconds=1))
            for k in range(1, len(fdf)):
                crh, crl, bull_bar = fh[k - 1], fl[k - 1], fc[k] > fo[k]
                sH = fh[k] > crh and ((fc[k] < crh) if bull_bar else (fo[k] < crh))   # Pine CRT sweep rule
                sL = fl[k] < crl and ((fo[k] > crl) if bull_bar else (fc[k] > crl))
                if k + 1 < len(fdf):                                      # same rule as the 4h chart: the next candle (C3)
                    sH = sH and fh[k + 1] < fh[k]                         # must not take the sweeper's extreme
                    sL = sL and fl[k + 1] > fl[k]
                if not (sH or sL):
                    continue
                n0 = int(np.searchsorted(t, ftc[k], side="left"))        # first chart bar after the candle closed
                if n0 >= N or t[n0] - ftc[k] >= lim:
                    continue
                if sL:
                    htf_arms.setdefault(n0, []).append((1, nm, float(fl[k]), float(crl), fdf.index[k - 1]))
                if sH:
                    htf_arms.setdefault(n0, []).append((-1, nm, float(fh[k]), float(crh), fdf.index[k - 1]))
    cbs = {sg: dict(broke=False, brk=None, peak=NAN, peak_i=None, pb=False, pb_low=NAN, lh=NAN, lh_i=None)
           for sg in (1, -1)}
    sw_lbl_S = sw_lbl_B = None
    sess_entries = []
    boxOk = P.show_box and tf in SESSION_TFS
    bullRun = bearRun = NAN
    armS = armB = False
    cisdS = extS = cisdB = extB = NAN
    swS = swB = None
    profS = profB = ""
    lastProf = "none yet"

    def X(i):                                    # bar index -> timestamp (extrapolates)
        return T[i] if i < N else T[-1] + step_c * (i - N + 1)

    for n in range(N):
        # --- HTF candle extremes
        if newHtf[n] or isn(hh):
            pHiT, pLoT = hiT, loT
            hh, ll, hiT, loT = h[n], l[n], float(t[n]), float(t[n])
        else:
            if h[n] > hh:
                hh, hiT = h[n], float(t[n])
            if l[n] < ll:
                ll, loT = l[n], float(t[n])

        # --- BOS / invalidation drawings
        if n > 0 and stt[n - 1] == 2 and inv_line is not None:
            inv_line["x1"] = T[n]
            inv_text["x"] = T[n]
        newConf = (not isn(cT[n])) and cT[n] != (0 if isn(drawn) else drawn)
        if newConf and stt[n] == 2:
            drawn = cT[n]
            bear = dr[n] == -1
            hist.append(([dict(x, color=_fade(x["color"])) for x in bias_lines],
                         [dict(x, color=_fade(x["color"]), bg=(_fade(x["bg"]) if x.get("bg") else x.get("bg"))) for x in bias_lbls]))
            del hist[:-4]                               # keep the last 4 earlier confirmations
            bias_lines, bias_lbls = [], []
            htf_lbl[:] = [x for x in htf_lbl if x["dir"] != (1 if bear else -1)]
            if P.show_bos:
                bias_lines.append(dict(x0=to_ts(lT_[n]), x1=T[n], y=float(uL[n]), color="#f23645" if bear else "#089981",
                                       dash="solid", width=2))
            inv_line = inv_text = None
            if P.show_inv:
                inv_line = dict(x0=to_ts(iT[n]), x1=T[n], y=float(uI[n]), color="#787b86", dash="dash", width=2)
                inv_text = dict(x=T[n], y=float(uI[n]), text="invalid lvl", color="#787b86", bg=None, up=None,
                                size=9, left=True)
                bias_lines.append(inv_line)
                bias_lbls.append(inv_text)
            if P.show_labels:
                bias_lbls.append(dict(x=T[n], y=l[n] if bear else h[n], text="Bear BOS" if bear else "Bull BOS",
                                      color="#ffffff", bg="#f23645" if bear else "#089981", up=bear, size=9))

        # --- H2 / H4 chart: candle sweep in the bias direction. Coloured when the BOS was already confirmed,
        #     grey ("pre-BOS") when the bias is known but the BOS had not confirmed yet.
        confOk = (not isn(cT[n])) and stt[n] == 2 and t[n - 1] >= cT[n] if n >= 1 else False
        if tf in ("2h", "4h") and P.show_htf_sweep and n >= 2 and dr[n] != 0:
            nm = "H4" if tf == "4h" else "H2"
            lvl = None
            if dr[n] == -1 and h[n - 1] > h[n - 2] and c[n - 1] < h[n - 2] and h[n] < h[n - 1]:
                lvl, col = float(h[n - 2]), "#f23645"
            if dr[n] == 1 and l[n - 1] < l[n - 2] and c[n - 1] > l[n - 2] and l[n] > l[n - 1]:
                lvl, col = float(l[n - 2]), "#089981"
            if lvl is not None:
                txt = f"{nm} sweep" if confOk else f"{nm} sweep · pre-BOS"
                col = col if confOk else "#787b86"
                wrong = False
                if pdc is not None and not np.isnan(pdc["lo"][n - 2]):       # levels exist -> trend has stopped
                    mid = (pdc["lo"][n - 2] + pdc["hi"][n - 2]) / 2          # leg known BEFORE the sweep candle
                    wrong = (lvl <= mid) if dr[n] == -1 else (lvl >= mid)
                    if wrong:
                        txt, col = f"{nm} sweep · in {'discount' if dr[n] == -1 else 'premium'} (skipped)", "#787b86"
                if tf == "4h" and confOk and not wrong:                      # C1 swept candle, C2 sweeper, C3 entry candle
                    for k_, nm_c in ((n - 2, "C1"), (n - 1, "C2"), (n, "C3")):
                        c_tags.setdefault(k_, []).append(nm_c)
                sweep_lines.append(dict(x0=T[n - 2], x1=T[n], y=lvl, color=col, dash="solid" if confOk and not wrong else "dot", width=2))
                sweep_lbls.append(dict(x=T[n], y=lvl, text=txt, color=col, bg=None, up=None, size=10, left=True))

        # --- sessions
        newA = inA[n] and not (n > 0 and inA[n - 1])
        newL = inL[n] and not (n > 0 and inL[n - 1])
        newN = inN[n] and not (n > 0 and inN[n - 1])
        if inA[n]:
            aH = h[n] if newA else max(aH, h[n])
            aL = l[n] if newA else min(aL, l[n])
        if inL[n]:
            lH = h[n] if newL else max(lH, h[n])
            lL = l[n] if newL else min(lL, l[n])
        if inN[n]:
            nH = h[n] if newN else max(nH, h[n])
            nL = l[n] if newN else min(nL, l[n])

        def mx(a, b):
            return NAN if isn(a) or isn(b) else max(a, b)

        def mn(a, b):
            return NAN if isn(a) or isn(b) else min(a, b)
        refH = nH if inA[n] else aH if inL[n] else ((lH if P.lon_only else mx(aH, lH)) if inN[n] else lH)
        refL = nL if inA[n] else aL if inL[n] else ((lL if P.lon_only else mn(aL, lL)) if inN[n] else lL)
        refH_a[n], refL_a[n] = refH, refL

        # --- bias direction flags
        allowS, allowB = stt[n] == 2 and dr[n] == -1, stt[n] == 2 and dr[n] == 1

        # --- H4 / H2 candle sweep lines in the bias direction: coloured after the BOS confirmed, grey before it
        if tf in SESSION_TFS and P.show_htf_sweep and dr[n] != 0:
            for dd, nm, ext, slvl, x0 in htf_arms.get(n, []):
                if dd != dr[n]:
                    continue
                sw_open = x0.value // 10 ** 6 + int(STEP["4h" if nm == "H4" else "2h"] / pd.Timedelta(milliseconds=1))   # sweeper candle open
                ok = stt[n] == 2 and (not isn(cT[n])) and sw_open >= cT[n]     # same gate as the 4h chart: sweep AFTER the BOS
                col = ("#089981" if dd == 1 else "#f23645") if ok else "#787b86"
                sweep_lines.append(dict(x0=x0, x1=T[n], y=slvl, color=col, dash="solid" if ok else "dot", width=2))
                sweep_lbls.append(dict(x=T[n], y=slvl, text=f"{nm} sweep" if ok else f"{nm} sweep · pre-BOS", color=col,
                                       bg=None, up=None, size=10, left=True))

    # --- source marks (sweep / A-V rejection / OC rejection): drawn ONLY on the timeframe whose candles produced them.
    #     Daily chart -> daily signals, weekly chart -> weekly signals, monthly chart -> monthly signals.
    #     Lower charts (15m / 30m / 2h / 4h) show just the BOS, the invalid level and the H4 / H2 sweep lines.
    if P.show_labels and tf in ("1d", "1w", "1M"):
        hs = htf_signals(chart, L, Rr, P.use_oc, P.oc_age)
        close_ms = np.r_[t[1:], t[-1] + int(step_c / pd.Timedelta(milliseconds=1))]
        now_ms = pd.Timestamp.now(tz="UTC").value // 10 ** 6
        closed = [m for m in hs["marks"] if close_ms[m[0]] <= now_ms]        # the running candle does not count
        for k, txt, d, lvl, org in closed[-5:]:                              # only the 5 newest marks
            col = "#089981" if d == 1 else "#f23645"
            x1 = to_ts(float(close_ms[k]))
            htf_lines.append(dict(x0=to_ts(float(t[org])), x1=x1, y=float(lvl), color=col, dash="solid", width=2))
            htf_lbl.append(dict(dir=d, x=x1, y=float(lvl), text=txt, color=col, bg=None, up=None, size=10, left=True))

    # --- entry layer (15m / 30m): one "last" and one "today" entry are drawn, the dashboard cards carry the details
    R.stats = None
    ent_rows = []
    if P.show_entries and tf in SESSION_TFS:
        import entries as EN
        ents, skips = EN.find(chart, step_c, dr, stt, cT, refH_a, refL_a, sid_a, frames.get("4h"), rr=P.e_rr, sess_trig=P.e_sess)
        R.entries = ents
        R.stats = EN.daily_stats(ents, T)
        R.stats["breakdown"] = EN.breakdown(ents)
        gate = []                                           # does the bias gate help at all?
        for m, lab in (("with", "WITH bias (the real rule)"), ("any", "bias ignored (both directions)"),
                       ("against", "AGAINST bias")):
            es_m = ents if m == "with" else EN.find(chart, step_c, dr, stt, cT, refH_a, refL_a, sid_a, frames.get("4h"),
                                                    rr=P.e_rr, mode=m, sess_trig=P.e_sess)[0]
            gate.append(EN._row(lab, es_m))
        R.stats["gate"] = gate
        dk = EN.day_keys(T)
        today_k = int(dk[-1])
        today_e = [e for e in ents if e["day"] == today_k]
        prior_e = [e for e in ents if e["day"] < today_k]
        shown = ([prior_e[-1]] if prior_e else []) + ([today_e[-1]] if today_e else [])
        for e in shown:
            buy = e["dir"] == 1
            col = "#089981" if buy else "#f23645"
            x0 = T[e["i"]]
            x1 = T[e["exit_i"]] if e["exit_i"] is not None else T[min(e["i"] + 12, N - 1)]
            htf_lines.append(dict(x0=x0, x1=x1, y=e["sl"], color="#f23645", dash="dot", width=1))
            htf_lines.append(dict(x0=x0, x1=x1, y=e["tp"], color="#089981", dash="dot", width=1))
            htf_lbl.append(dict(dir=e["dir"], x=x0, y=l[e["i"]] if buy else h[e["i"]], text=f"{'BUY' if buy else 'SELL'} {e['grade']}",
                                color="#ffffff", bg=col, up=buy, size=10))
            htf_lbl.append(dict(dir=e["dir"], x=x1, y=e["sl"], text="SL" + (" hit" if e["outcome"] == "SL" else ""), color="#f23645",
                                bg=None, up=None, size=9, left=True))
            htf_lbl.append(dict(dir=e["dir"], x=x1, y=e["tp"], text="TP" + (" hit" if e["outcome"] == "TP" else ""), color="#089981",
                                bg=None, up=None, size=9, left=True))
        for sk in [s_ for s_ in skips if dk[s_["i"]] == today_k][-3:]:           # greyed setups of today
            htf_lbl.append(dict(dir=sk["dir"], x=T[sk["i"]], y=sk["y"], text=f"skipped: {sk['reason']}", color="#787b86",
                                bg=None, up=None, size=9, left=True))

        def _fmt(e):
            if e is None:
                return None
            buy = e["dir"] == 1
            tm = e["time"].tz_convert(P.tz).strftime("%d %b %H:%M")
            out = {"TP": "TP hit", "SL": "SL hit", "OPEN": "running"}[e["outcome"]]
            fp = lambda v: f"{v:,.2f}" if abs(v) >= 1000 else f"{v:.3f}" if abs(v) >= 10 else f"{v:.5f}"
            return [(f"{'BUY' if buy else 'SELL'} {e['grade']}  ·  {e['kind']}  ·  {tm}", "bull" if buy else "bear"),
                    (f"entry {fp(e['entry'])}  SL {fp(e['sl'])}  TP {fp(e['tp'])}", "dim"),
                    (out, "bull" if e["outcome"] == "TP" else "bear" if e["outcome"] == "SL" else "act")]
        ent_rows = [("Last entry", _fmt(prior_e[-1] if prior_e else None) or "-", "dim"),
                    ("Today", _fmt(today_e[-1]) if today_e else "no entry yet", "dim")]

    # --- premium / discount levels (port of "Discount/Premium OTE Levels"): legs found on the 4h bars
    if P.show_pd and tf in ("15m", "30m", "4h"):
        import pdzone as PZ
        pdf = chart if tf == "4h" else frames.get("4h")
        if pdf is not None and len(pdf) > P.pd_left + 5:
            legs_v, cur_pd = PZ.legs_on_bars(pdf["open"].to_numpy(float), pdf["high"].to_numpy(float), pdf["low"].to_numpy(float),
                                              pdf["close"].to_numpy(float), left=P.pd_left, min_leg=P.pd_min_leg, keep=P.pd_keep,
                                              anchor=P.pd_anchor)
            fpd = lambda v: f"{v:,.2f}" if abs(v) >= 1000 else f"{v:.3f}" if abs(v) >= 10 else f"{v:.5f}"
            for gi, g in enumerate(legs_v):
                latest = gi == len(legs_v) - 1
                x0 = pdf.index[g["s"]]
                x1 = T[-1] if latest else pdf.index[min(g["e"], len(pdf) - 1)]
                size = g["high"] - g["low"]
                for lv, nm_, dash in ((0.0, "0", "solid"), (0.5, "0.5", "dash"), (1.0, "1", "solid")):
                    y = g["low"] + size * lv
                    htf_lines.append(dict(x0=x0, x1=x1, y=y, color="#b2b5be", dash=dash, width=1))
                    htf_lbl.append(dict(dir=0, x=x1, y=y, text=f"{nm_} ({fpd(y)})", color="#b2b5be", bg=None, up=None, size=9, left=True))
            if legs_v:
                g = legs_v[-1]
                zone = PZ.zone_of(float(c[-1]), g["low"], g["high"])
                ent_rows.append(("Premium / discount", [(f"1  {fpd(g['high'])}   0.5  {fpd((g['high'] + g['low']) / 2)}   0  {fpd(g['low'])}", "dim"),
                                                        (("UP leg" if g["bull"] else "DOWN leg") + " · " + zone,
                                                         "bull" if zone.startswith("DISCOUNT") else "bear" if zone.startswith("PREMIUM") else "dim")], "dim"))
            R.pd = dict(legs=legs_v)

    # --- C1 / C2 / C3 tags on the 4h chart: C1 = candle whose high/low is swept, C2 = the sweeping candle,
    #     C3 = the next candle (the entry candle on 15m / 30m).  Follows the sweep, not the clock.
    if P.show_entries and tf == "4h":
        for k_, names in c_tags.items():
            if k_ >= N - 120:
                htf_lbl.append(dict(dir=0, x=T[k_], y=l[k_], text="/".join(sorted(set(names))), color="#787b86", bg=None,
                                    up=True, size=9))

    hl = [x for hh_ in hist for x in hh_[0]]
    hb = [x for hh_ in hist for x in hh_[1]]
    R.lines = hl + htf_lines + sweep_lines + bias_lines
    R.labels = hb + htf_lbl + bias_lbls + sweep_lbls

    # --- dots (pivot is shown only if the bar that confirms it is inside the scan window)
    for kind, arr, show in (("wick_hi", pivot_high(h, L, Rr), P.show_wick), ("wick_lo", pivot_low(l, L, Rr), P.show_wick),
                            ("body_hi", pivot_high(np.maximum(o, c), L, Rr), P.show_body),
                            ("body_lo", pivot_low(np.minimum(o, c), L, Rr), P.show_body)):
        if not show:
            continue
        for n in np.where(~np.isnan(arr))[0]:
            if inWin[n]:
                R.dots.append(dict(i=int(n) - Rr, y=float(arr[n]), kind=kind))

    # --- HTF A/V levels
    if P.show_lines:
        R.levels = {"A": np.where(inWin, S["A"], np.nan), "V": np.where(inWin, S["V"], np.nan)}

    # --- table
    last = N - 1
    d_, s_ = int(dr[last]), int(stt[last])
    side = "BEARISH" if d_ == -1 else "BULLISH" if d_ == 1 else "NONE"
    status = " (waiting BOS)" if s_ == 1 else " (confirmed)" if s_ == 2 else ""
    pair = {"15m": "W / D1 (15m entry)" if P.use_wd else "D1 / H4 (15m entry)",
            "30m": "W / D1 (30m entry)" if P.use_wd else "D1 / H4 (30m entry)", "2h": "D1 / H4 (H2 entry)",
            "4h": "D1 / H4", "1d": "W / D1", "1w": "M / W", "1M": "Q / M"}[tf]
    fmtp = lambda v: "-" if isn(v) else (f"{v:,.2f}" if abs(v) >= 1000 else f"{v:.3f}" if abs(v) >= 10 else f"{v:.5f}")
    R.table = [
        ("HTF source", str(src[last]), "dim"),
        ("HTF date", "-" if isn(srcT[last]) else to_ts(srcT[last]).tz_convert(P.tz).strftime("%Y-%m-%d"), "dim"),
        ("HTF level", "-" if isn(srcL[last]) else f"{fmtp(float(srcL[last]))} ({_lvl_name(str(src[last]))})", "dim"),
        ("LTF BOS level", fmtp(uL[last]), "dim"),
        ("Invalidation", fmtp(uI[last]), "dim"),
        ("Bias", side + status, "bull" if d_ == 1 else "bear" if d_ == -1 else "dim"),
        ("HTF / LTF", pair, "dim"),
    ]
    R.table += ent_rows
    R.info = dict(dir=d_, state=s_, n=N)
    return R
