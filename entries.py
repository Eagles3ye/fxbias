"""Entry layer (lite build).

Reversal entries in the CONFIRMED bias direction:
  * SESSION trigger : price runs beyond the reference session range (previous session) and a 30m/15m candle closes
                      back inside within `run_bars` candles.  1 candle = clean sweep (grade A), more = run & reclaim (B).
  * H4 trigger      : a closed H4 candle takes the previous H4 extreme and closes back inside (Pine CRT rule) and
                      passes the expansion filter (little wick on the side the move goes to).
  Both then need a CISD on the chart timeframe inside `max_cisd` candles.  SL = extreme of the sweep, TP = rr x risk.
  Both triggers inside `merge` candles of each other = ONE entry, grade A+.  One entry per session block and direction.
Setups that did not become entries are returned as `skips` (shown grey).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NAN = float("nan")


def _isn(x) -> bool:
    return x != x


def day_keys(T: pd.DatetimeIndex) -> np.ndarray:
    """trading day = New York 17:00 rollover (same grid the forex candles are built on)."""
    ny = T.tz_convert("America/New_York") - pd.Timedelta(hours=17)
    return np.array([d.toordinal() for d in ny.date])


def h4_events(frame: pd.DataFrame, t: np.ndarray, step_ms: int, h4_ms: int, exp_wick: float) -> dict:
    """{chart bar index: [event, ...]} for closed H4 candles that swept the previous H4 candle."""
    out: dict = {}
    if frame is None or len(frame) < 3:
        return out
    fo, fh, fl, fc = (frame[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    fopen = ((frame.index - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy("int64")
    fclose = fopen + h4_ms
    lim = step_ms * 1.01
    for k in range(1, len(frame)):
        crh, crl, bull_bar = fh[k - 1], fl[k - 1], fc[k] > fo[k]
        sH = fh[k] > crh and ((fc[k] < crh) if bull_bar else (fo[k] < crh))
        sL = fl[k] < crl and ((fo[k] > crl) if bull_bar else (fc[k] > crl))
        if not (sH or sL):
            continue
        n0 = int(np.searchsorted(t, fclose[k], side="left"))
        if n0 >= len(t) or t[n0] - fclose[k] >= lim:
            continue
        rng = fh[k] - fl[k]
        for d, ext, lvl in ((-1, fh[k], crh), (1, fl[k], crl)):
            if (d == -1 and not sH) or (d == 1 and not sL):
                continue
            wick = ((min(fo[k], fc[k]) - fl[k]) if d == -1 else (fh[k] - max(fo[k], fc[k]))) / rng if rng > 0 else 1.0
            out.setdefault(n0, []).append(dict(dir=d, ext=float(ext), lvl=float(lvl), open_ms=int(fopen[k]),
                                               exp_ok=bool(wick <= exp_wick),
                                               c3_end=int(fclose[k] + h4_ms)))      # C1 = swept candle, C2 = sweeper, C3 = entry candle
    return out


def find(chart: pd.DataFrame, step: pd.Timedelta, dr, stt, cT, refH, refL, sid, h4_frame, *,
         rr=2.0, run_bars=4, poke=0.02, exp_wick=0.35, merge=16, max_cisd=8, req_body=True, sl_buf=0.0, mode="with", sess_trig=False):
    """Returns (entries, skips). Arrays are per chart bar. sid: session id per bar (0 none, 1 Asia, 2 London, 3 NY)."""
    T = chart.index
    o, h, l, c = (chart[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    N = len(chart)
    t = ((T - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy("int64")
    step_ms = int(step / pd.Timedelta(milliseconds=1))
    scale = max(int(round(pd.Timedelta(minutes=30) / step)), 1)          # 30m = 1, 15m = 2
    run_bars, merge, max_cisd = run_bars * scale, merge * scale, max_cisd * scale
    days = day_keys(T)
    h4ev = h4_events(h4_frame, t, step_ms, int(pd.Timedelta(hours=4) / pd.Timedelta(milliseconds=1)), exp_wick)

    entries, skips = [], []
    bullRun = bearRun = NAN
    run = {-1: None, 1: None}            # open run beyond the reference: dict(start, ext)
    dead = {-1: False, 1: False}         # accepted beyond the reference (a break) until price returns
    arms: list = []
    trig_log: list = []                  # (n, dir, kind)
    used = set()                         # (day, sid, dir): one entry per block

    def add_arm(n, d, kind, ext, grade, end=None, lim=None):
        if any(a["dir"] == d and a["kind"] == kind for a in arms):       # a setup of this kind is already waiting for its CISD
            trig_log.append((n, d, kind))
            return
        if d == -1:
            cisd = o[n] if c[n] > o[n] else (l[n] if _isn(bullRun) else bullRun)
        else:
            cisd = o[n] if c[n] < o[n] else (h[n] if _isn(bearRun) else bearRun)
        arms.append(dict(dir=d, sw=n, ext=ext, cisd=cisd, kind=kind, grade=grade, end=end, lim=lim))
        trig_log.append((n, d, kind))

    for n in range(N):
        if n > 0:
            if c[n] > o[n] and (c[n - 1] <= o[n - 1] or _isn(bullRun)):
                bullRun = o[n]
            if c[n] < o[n] and (c[n - 1] >= o[n - 1] or _isn(bearRun)):
                bearRun = o[n]
        elif c[n] > o[n]:
            bullRun = o[n]
        elif c[n] < o[n]:
            bearRun = o[n]
        if n > 0 and sid[n] != sid[n - 1]:
            run, dead = {-1: None, 1: None}, {-1: False, 1: False}
        if mode == "with":                      # normal: in the confirmed bias direction
            allow = {-1: stt[n] == 2 and dr[n] == -1, 1: stt[n] == 2 and dr[n] == 1}
            gate_t = cT[n]
        elif mode == "against":                 # diagnostic: only AGAINST the confirmed bias
            allow = {-1: stt[n] == 2 and dr[n] == 1, 1: stt[n] == 2 and dr[n] == -1}
            gate_t = cT[n]
        else:                                   # diagnostic "any": ignore the bias completely
            allow = {-1: True, 1: True}
            gate_t = -1

        # ---- session range sweep (run and reclaim) -- OFF by default: entries follow the H4 sweep only
        for d, ref, other in (((-1, refH[n], refL[n]), (1, refL[n], refH[n])) if sess_trig else ()):
            if _isn(ref):
                continue
            beyond = h[n] > ref if d == -1 else l[n] < ref
            inside_close = c[n] < ref if d == -1 else c[n] > ref
            if beyond:
                if run[d] is None and not dead[d]:
                    run[d] = dict(start=n, ext=h[n] if d == -1 else l[n])
                elif run[d] is not None:
                    run[d]["ext"] = max(run[d]["ext"], h[n]) if d == -1 else min(run[d]["ext"], l[n])
            if run[d] is not None:
                nb = n - run[d]["start"] + 1
                if inside_close:                                           # reclaimed -> sweep
                    r0 = run[d]
                    run[d] = None
                    depth = abs(r0["ext"] - ref)
                    span = abs(ref - other) if not _isn(other) else 0.0
                    if allow[d] and t[r0["start"]] >= gate_t and depth >= poke * span:
                        add_arm(n, d, "SESS", r0["ext"], "A" if nb == 1 else "B")
                    elif not allow[d]:
                        pass
                elif nb >= run_bars:                                      # stayed beyond: acceptance, not a sweep
                    run[d] = None
                    dead[d] = True
                    if allow[d]:
                        skips.append(dict(i=n, dir=d, reason="break (no reclaim)", y=float(ref)))
            if dead[d] and not beyond:
                dead[d] = False

        # ---- H4 candle sweep
        for ev in h4ev.get(n, []):
            d = ev["dir"]
            if not allow[d] or ev["open_ms"] < gate_t:
                continue
            if not ev["exp_ok"]:
                skips.append(dict(i=n, dir=d, reason="H4 sweep, no expansion", y=ev["lvl"]))
                continue
            add_arm(n, d, "H4", ev["ext"], "A", end=ev["c3_end"], lim=ev["ext"])     # the H4 entry must happen inside C3

        # ---- arms: extend the extreme, expire, look for CISD
        solid = (not req_body) or (h[n] > l[n] and abs(c[n] - o[n]) / (h[n] - l[n]) >= 0.4)
        keep = []
        for a in arms:
            d = a["dir"]
            if a.get("lim") is not None and ((h[n] > a["lim"]) if d == -1 else (l[n] < a["lim"])):
                if allow[d]:                                              # C3 took out the C2 extreme first: the sweep failed
                    skips.append(dict(i=n, dir=d, reason="C3 took the C2 extreme", y=float(a["lim"])))
                continue
            if n > a["sw"] or a["kind"] == "H4":
                a["ext"] = max(a["ext"], h[n]) if d == -1 else min(a["ext"], l[n])
            late = n - a["sw"] > max_cisd
            c3_over = a.get("end") is not None and t[n] >= a["end"]          # the C3 candle (4h after the sweeper) is over
            if late or c3_over or not allow[d]:
                if (late or c3_over) and allow[d]:
                    skips.append(dict(i=n, dir=d, reason="no CISD in C3" if a["kind"] == "H4" else "no CISD in time",
                                      y=float(a["cisd"])))
                continue
            hit = n > a["sw"] and solid and ((c[n] < a["cisd"] and c[n] < o[n]) if d == -1 else (c[n] > a["cisd"] and c[n] > o[n]))
            if not hit:
                keep.append(a)
                continue
            key = (days[n], int(sid[n]), d) if sess_trig else (a["sw"], d)
            if key in used:
                continue
            kinds = {a["kind"]} | {k for (tn, td, k) in trig_log if td == d and n - tn <= merge}
            grade = "A+" if len(kinds) > 1 else a["grade"]
            sl = a["ext"] + sl_buf if d == -1 else a["ext"] - sl_buf
            risk = (sl - c[n]) if d == -1 else (c[n] - sl)
            if risk <= 0:
                continue
            tp = c[n] - rr * risk if d == -1 else c[n] + rr * risk
            used.add(key)
            entries.append(dict(i=n, time=T[n], dir=d, grade=grade, kind="+".join(sorted(kinds)), entry=float(c[n]),
                                sl=float(sl), tp=float(tp), sw=a["sw"], cisd=float(a["cisd"]), day=int(days[n]),
                                sid=int(sid[n])))
        arms = [a for a in keep if ((days[n], int(sid[n]), a["dir"]) if sess_trig else (a["sw"], a["dir"])) not in used]

    # ---- outcomes (SL checked first when both are inside one candle = conservative) and best excursion in R
    for e in entries:
        e["outcome"], e["exit_i"] = "OPEN", None
        risk = abs(e["entry"] - e["sl"])
        e["risk"], e["risk_pct"], mfe, stopped = risk, risk / e["entry"] * 100.0, 0.0, False
        for j in range(e["i"] + 1, N):
            sl_hit = h[j] >= e["sl"] if e["dir"] == -1 else l[j] <= e["sl"]
            tp_hit = l[j] <= e["tp"] if e["dir"] == -1 else h[j] >= e["tp"]
            if sl_hit:
                if e["outcome"] == "OPEN":
                    e["outcome"], e["exit_i"] = "SL", j
                break
            fav = (e["entry"] - l[j]) if e["dir"] == -1 else (h[j] - e["entry"])
            mfe = max(mfe, fav / risk)
            if tp_hit and e["outcome"] == "OPEN":
                e["outcome"], e["exit_i"] = "TP", j
        e["mfe"] = mfe
    return entries, skips


def daily_stats(entries: list, T: pd.DatetimeIndex) -> dict:
    """per trading day: entries / TP / SL / open, plus totals."""
    rows = {}
    for e in entries:
        r = rows.setdefault(e["day"], dict(day=pd.Timestamp.fromordinal(e["day"]).strftime("%a %d %b"), n=0, TP=0, SL=0, OPEN=0))
        r["n"] += 1
        r[e["outcome"]] += 1
    days = [rows[k] for k in sorted(rows)]
    tot = dict(days_with_entries=len(days), n=sum(r["n"] for r in days), TP=sum(r["TP"] for r in days),
               SL=sum(r["SL"] for r in days), OPEN=sum(r["OPEN"] for r in days))
    closed = tot["TP"] + tot["SL"]
    tot["win_rate"] = (tot["TP"] / closed * 100.0) if closed else NAN
    tot["days_total"] = int(len(set(day_keys(T))))
    return dict(days=days, total=tot)


RRS = (1.0, 1.5, 2.0, 3.0)
SESS_NAME = {1: "Asia", 2: "London", 3: "New York", 0: "Off-session"}


def _row(label, es):
    n = len(es)
    row = dict(group=label, n=n)
    for r in RRS:
        hit = sum(1 for x in es if x["mfe"] >= r) / n if n else NAN
        row[f"win@{r:g}R"] = "-" if n == 0 else f"{hit * 100:.0f}%"
        row[f"avgR@{r:g}"] = "-" if n == 0 else f"{hit * r - (1 - hit):+.2f}"
    return row


def breakdown(entries: list) -> dict:
    """Where do the SLs come from?  Win rate at several targets, per grade / trigger / session / SL size."""
    out = {"all": [_row("all entries", entries)]}
    out["grade"] = [_row(g, [e for e in entries if e["grade"] == g]) for g in ("A+", "A", "B")]
    out["trigger"] = [_row(k, [e for e in entries if e["kind"] == k]) for k in sorted({e["kind"] for e in entries})]
    out["session"] = [_row(SESS_NAME[s], [e for e in entries if e["sid"] == s]) for s in sorted({e["sid"] for e in entries})]
    if len(entries) >= 6:
        rp = sorted(e["risk_pct"] for e in entries)
        q1, q2 = rp[len(rp) // 3], rp[2 * len(rp) // 3]
        out["sl_size"] = [_row(f"small SL (<= {q1:.2f}%)", [e for e in entries if e["risk_pct"] <= q1]),
                          _row(f"medium SL (<= {q2:.2f}%)", [e for e in entries if q1 < e["risk_pct"] <= q2]),
                          _row(f"large SL (> {q2:.2f}%)", [e for e in entries if e["risk_pct"] > q2])]
    out["side"] = [_row("BUY", [e for e in entries if e["dir"] == 1]), _row("SELL", [e for e in entries if e["dir"] == -1])]
    return out
