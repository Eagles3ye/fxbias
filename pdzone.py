"""Premium / discount levels (0, 0.5, 1) of the latest swing legs.

Port of the TradingView indicator "Discount/Premium OTE Levels" by outofoptions
(Mozilla Public License 2.0, https://mozilla.org/MPL/2.0/).  Only the leg logic and the three levels
0 (leg low), 0.5 (equilibrium) and 1 (leg high) are kept; labels, colours and the other fib levels are dropped.
This file is a derivative work and stays under the MPL 2.0.

Logic (one step per closed bar, exactly the order of the Pine script):
  1. price breaks the high of the latest leg  -> that leg is deleted and rebuilt from older swings
  2. price breaks the low  of the latest leg  -> same
  3. ta.pivotlow / ta.pivothigh (left, 1) confirm a swing -> pair it with the most recent opposite swing that is
     at least `min_leg` away -> new leg (only if it starts after the previous leg)
Only the last `keep` legs are displayed.  Everything is causal: bar i only knows swings confirmed up to bar i.
"""
from __future__ import annotations

import numpy as np

NAN = float("nan")


def auto_min_leg(price: float) -> float:
    """The indicator's default is 40 PRICE POINTS (fine for gold / crypto, impossible for forex).
    Same 40 for prices >= 100, otherwise 0.5 % of the price."""
    return 40.0 if price >= 100 else price * 0.005


def legs_on_bars(o, h, l, c, left=10, min_leg=None, keep=2, anchor=True):
    """Returns (visible_legs_at_last_bar, per_bar_current_leg).

    leg = dict(s=start bar index, e=end bar index, bull=bool, low=float, high=float)
    per_bar arrays (len N): cur_lo, cur_hi, cur_s (start index), cur_bull  -> the latest displayed leg known at each bar.
    """
    from bias_engine import pivot_high, pivot_low           # same ta.pivot* port as the bias engine

    h, l = np.asarray(h, float), np.asarray(l, float)
    N = len(h)
    if min_leg is None:
        min_leg = auto_min_leg(float(np.nanmedian(np.asarray(c, float))))
    RB = 1                                                    # rightBars in the indicator
    pl, ph = pivot_low(l, left, RB), pivot_high(h, left, RB)
    legs: list = []                                           # every leg ever created and not popped
    highs: list = []                                          # (price, bar index of the confirming bar)
    lows: list = []
    cur_lo, cur_hi, cur_s = np.full(N, NAN), np.full(N, NAN), np.full(N, NAN)
    cur_bull = np.zeros(N, dtype=int)

    def anch(g):
        """Display only (the leg bookkeeping below is untouched): 0 / 1 sit on the lowest low / highest high between the
        two swings of the leg, which is where TradingView draws them and where a trader draws them by hand."""
        if not anchor:
            return g
        a, b = sorted((max(int(g["s"]), 0), min(int(g["e"]), N - 1)))
        if b < a:
            return g
        il, ih = a + int(np.argmin(l[a:b + 1])), a + int(np.argmax(h[a:b + 1]))
        if l[il] >= g["low"] and h[ih] <= g["high"]:
            return g
        out = dict(g)
        out["low"], out["high"] = min(g["low"], float(l[il])), max(g["high"], float(h[ih]))
        out["s"], out["e"] = min(il, ih), max(il, ih)
        return out

    def new_leg(s, e, bull, lo, hi):
        return dict(s=s, e=e, bull=bull, low=lo, high=hi, shown=True)

    def process(swing, bull, i):
        src, op_src = (highs, lows) if bull else (lows, highs)
        src.append((swing, i))
        op = None
        j = len(op_src) - 1
        while j > 0:                                          # index 0 is never looked at (same as the Pine loop)
            if abs(swing - op_src[j][0]) >= min_leg:
                op = op_src[j]
                break
            j -= 1
        if op is None:
            return None
        s = op[1] - RB
        if legs and not (s > legs[-1]["s"]):
            return None
        e = i - RB
        return new_leg(s, e, True, op[0], swing) if bull else new_leg(s, e, False, swing, op[0])

    for i in range(N):
        # 1) break of the latest leg's high
        while legs:
            if h[i] > legs[-1]["high"]:
                while highs:
                    p = highs.pop()
                    if p[0] > h[i]:
                        highs.append(p)
                        break
                legs.pop()
                hi = highs[-1] if highs else None
                lo = None
                if hi is not None:
                    j = len(lows) - 1
                    while j > 0:
                        if hi[1] > lows[j][1]:
                            break
                        if abs(hi[0] - lows[j][0]) >= min_leg:
                            lo = lows[j]
                        j -= 1
                    if lo is not None:
                        legs.append(new_leg(lo[1] - RB, hi[1] - RB, False, lo[0], hi[0]))
            else:
                break
        # 2) break of the latest leg's low
        while legs:
            if l[i] < legs[-1]["low"]:
                while lows:
                    p = lows.pop()
                    if p[0] < l[i]:
                        lows.append(p)
                        break
                legs.pop()
                lo = lows[-1] if lows else None
                hi = None
                if lo is not None:
                    j = len(highs) - 1
                    while j > 0:
                        if lo[1] > highs[j][1]:
                            break
                        if abs(lo[0] - highs[j][0]) >= min_leg:
                            hi = highs[j]
                        j -= 1
                    if hi is not None:
                        legs.append(new_leg(hi[1] - RB, lo[1] - RB, True, lo[0], hi[0]))
            else:
                break
        # 3) new swings (low first, then high, as in the script)
        for arr, bull in ((pl, False), (ph, True)):
            if not np.isnan(arr[i]):
                t = process(float(arr[i]), bull, i)
                if t is not None:
                    legs.append(t)
                    if len(legs) > keep:
                        legs[-(keep + 1)]["shown"] = False    # the indicator only deletes the drawing of that leg
        vis = [g for g in legs if g["shown"]]
        if vis:
            g = anch(vis[-1])
            cur_lo[i], cur_hi[i], cur_s[i], cur_bull[i] = g["low"], g["high"], g["s"], 1 if g["bull"] else -1
    return [anch(g) for g in legs if g["shown"]][-keep:], dict(lo=cur_lo, hi=cur_hi, s=cur_s, bull=cur_bull)


def zone_of(price: float, lo: float, hi: float) -> str:
    if not (lo == lo and hi == hi) or hi <= lo:
        return "-"
    pos = (price - lo) / (hi - lo)
    if pos > 1:
        return "above the range"
    if pos < 0:
        return "below the range"
    return f"{'PREMIUM' if pos > 0.5 else 'DISCOUNT'}  ({pos * 100:.0f}% of the range)"
