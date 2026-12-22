"""Estrategia TRAMPAS: sesgo de la semana anterior + ORB de 5 min + zonas de traders atrapados.

Zona de compradores atrapados: el precio rompe un máximo con volumen, vuelve a cerrar debajo y se aleja.
Cuando regresa por primera vez y se rechaza -> SHORT. Vendedores atrapados: espejo -> LONG.
Todo usa solo velas CERRADAS a la hora de la vela evaluada (sirve igual en vivo y en backtest).
"""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

import indicators as ind
from engine import pivots

M5, M15, WEEK = 300_000, 900_000, 7 * 86_400_000

DEFAULTS = {
    "week_filter": True, "orb_filter": True, "orb_tz": "UTC", "orb_start": "00:00",
    "orb_entry": True, "orb_hours": 6.0, "orb_vol": 1.3,
    "trap_entry": True, "confirm": True, "pivot": 5, "reclaim_bars": 3, "trap_vol": 1.3,
    "departure_atr": 1.0, "max_zone_atr": 2.0, "sl_buf_atr": 0.2,
    "min_risk_pct": 0.35, "max_risk_pct": 3.0, "max_fee_r": 0.30,
    "tp1_r": 1.5, "tp2_r": 3.0, "cooldown": 10,
}


def params(cfg):
    return {**DEFAULTS, **(getattr(cfg, "trap", None) or {})}


def week_bias(week, price):
    """week = [t,o,h,l,c,...] de la semana anterior ya cerrada."""
    _, o, h, l, c = week[:5]
    pos = (c - l) / (h - l) if h > l else 0.5
    if c > o and pos >= 0.5:
        return "ALCISTA"
    if c < o and pos <= 0.5:
        return "BAJISTA"
    return "ALCISTA" if price > (h + l) / 2 else "BAJISTA"  # semana indecisa: manda el punto medio


def day_start(now_ms, P):
    tz = timezone.utc if P["orb_tz"] == "UTC" else ZoneInfo(P["orb_tz"])
    now = datetime.fromtimestamp(now_ms / 1000, tz)
    hh, mm = (int(x) for x in P["orb_start"].split(":"))
    start = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if start > now:
        start -= timedelta(days=1)
    return int(start.timestamp() * 1000)


def find_zones(m15, P):
    """Zonas vivas. side = dirección de la ENTRADA; near = primer precio que se toca; far = extremo de la trampa."""
    if len(m15) < 60:
        return []
    h, l, c, v = m15[:, 2], m15[:, 3], m15[:, 4], m15[:, 5]
    atr, vsma = ind.atr(h, l, c, 14), ind.sma(v, 20)
    n, N, zones = len(c), int(P["pivot"]), []
    for side, sg, ext, opp in (("SHORT", 1, h, l), ("LONG", -1, l, h)):
        H, C, Lo = sg * ext, sg * c, sg * opp  # con sg=-1 los mínimos se tratan como máximos
        for i in pivots(ext, N, sg == 1):
            level = H[i]
            after = np.nonzero(H[i + 1:] > level)[0]
            if not len(after):
                continue
            j = i + 1 + int(after[0])           # primera vela que rompe el nivel
            if j <= i + N or j < 20:
                continue
            back = np.nonzero(C[j:j + int(P["reclaim_bars"]) + 1] < level)[0]
            if not len(back):
                continue                        # ruptura real, nadie atrapado
            k = j + int(back[0])
            far = H[j:k + 1].max()
            A = atr[k]
            if not np.isfinite(A) or far - level > P["max_zone_atr"] * A:
                continue
            if not (v[j:k + 1] >= vsma[j - 1] * P["trap_vol"]).any():
                continue                        # sin volumen no hay mucha gente dentro
            gone = np.nonzero(Lo[k:] <= level - P["departure_atr"] * A)[0]
            if not len(gone):
                continue
            d = k + int(gone[0])
            if (C[k + 1:] > far).any():
                continue                        # zona invalidada
            if (H[d + 1:n - 2] >= level).any():
                continue                        # ya fue retesteada (se ignoran las 2 últimas velas)
            zones.append({"side": side, "near": float(sg * level), "far": float(sg * far),
                          "atr": float(A), "id": f"{side}:{int(m15[j, 0])}"})
    return zones


def evaluate(a, ctx, cfg, mem, busy=False):
    """a: velas cerradas del TF de entrada. ctx: {'week': filas 1w, 'm5': filas 5m, 'm15': filas 15m}."""
    P = params(cfg)
    if len(a) < 60 or not ctx:
        return None
    t, o, h, l, c, v = (a[:, i] for i in range(6))
    now = t[-1] + cfg.bar_ms
    price = float(c[-1])
    wk = ctx["week"][ctx["week"][:, 0] + WEEK <= now]
    m15 = ctx["m15"][ctx["m15"][:, 0] + M15 <= now][-1000:]
    if not len(wk) or len(m15) < 60:
        return None
    bias = week_bias(wk[-1], price)

    start = day_start(now, P)
    orb = ctx["m5"][(ctx["m5"][:, 0] == start) & (ctx["m5"][:, 0] + M5 <= now)]
    hi = lo = None
    orb_dir = "N/D"
    if len(orb):
        hi, lo = float(orb[0, 2]), float(orb[0, 3])
        closes = c[t >= start + M5]
        out = closes[(closes > hi) | (closes < lo)]
        orb_dir = ("ALCISTA" if out[-1] > hi else "BAJISTA") if len(out) else "DENTRO"

    key = (float(m15[-1, 0]), len(m15))
    if ctx.get("zkey") != key:
        ctx["zkey"], ctx["zones"] = key, find_zones(m15, P)
    used = mem.get("used", [])
    A3 = float(ind.atr(h, l, c, 14)[-1])
    avg = float(v[-21:-1].mean())
    rvol = float(v[-1] / avg) if avg > 0 else 0.0

    cands = {"LONG": [], "SHORT": []}
    if P["trap_entry"]:
        for z in ctx["zones"]:
            if z["id"] in used:
                continue
            sg = 1 if z["side"] == "SHORT" else -1
            touched = (h[-1] >= z["near"]) if sg == 1 else (l[-1] <= z["near"])
            held = sg * (price - z["far"]) < 0
            reject = (not P["confirm"]) or (sg * (price - o[-1]) < 0
                                            and sg * (price - (z["near"] + z["far"]) / 2) <= 0)
            if touched and held and reject:
                name = "compradores" if sg == 1 else "vendedores"
                cands[z["side"]].append((f"Retest de {name} atrapados {z['near']:.6g}-{z['far']:.6g}",
                                         z["far"] + sg * P["sl_buf_atr"] * z["atr"], z["id"], 90))
    if P["orb_entry"] and hi is not None and now - start <= P["orb_hours"] * 3_600_000 \
            and t[-1] >= start + M5 and rvol >= P["orb_vol"]:
        mid = (hi + lo) / 2
        for side, crossed, body in (("LONG", c[-2] <= hi < c[-1], c[-1] > o[-1]),
                                    ("SHORT", c[-2] >= lo > c[-1], c[-1] < o[-1])):
            oid = f"ORB:{side}:{start}"
            if crossed and body and oid not in used:
                cands[side].append((f"Ruptura ORB 5m ({lo:.6g}-{hi:.6g})", mid, oid, 80))

    cooling = t[-1] - mem.get("last_sig", -1e18) < P["cooldown"] * cfg.bar_ms
    out = {"side": None, "t": float(t[-1]), "close": price, "entry": price, "atr": A3, "rvol": rvol,
           "week": bias, "orb": orb_dir, "zones": ctx["zones"], "block_long": [], "block_short": [],
           "long_trig": None, "short_trig": None}
    for side, want in (("LONG", "ALCISTA"), ("SHORT", "BAJISTA")):
        block = out["block_" + side.lower()]
        if not cands[side]:
            block.append("sin disparador")
            continue
        name, sl, sid, score = cands[side][0]
        out[side.lower() + "_trig"] = name
        sg = 1 if side == "LONG" else -1
        risk = max(sg * (price - sl), price * P["min_risk_pct"] / 100)
        fee_r = 2 * cfg.fee_pct / (risk / price * 100)
        if P["week_filter"] and bias != want:
            block.append("semana anterior")
        if P["orb_filter"] and orb_dir != want:
            block.append("ORB")
        if risk / price * 100 > P["max_risk_pct"]:
            block.append("SL demasiado lejos")
        if P["max_fee_r"] > 0 and fee_r > P["max_fee_r"]:
            block.append("comisiones")
        if cooling:
            block.append("enfriamiento")
        if busy:
            block.append("operación abierta")
        if not block and not out["side"]:
            out.update(side=side, trigger=name, setup_id=sid, score=score, risk=float(risk),
                       sl=float(price - sg * risk), tp1=float(price + sg * risk * P["tp1_r"]),
                       tp2=float(price + sg * risk * P["tp2_r"]), risk_pct=float(risk / price * 100),
                       fee_r=float(fee_r), tp1_r=P["tp1_r"], tp2_r=P["tp2_r"])
    return out


def commit(mem, r):
    mem["last_sig"] = r["t"]
    mem["used"] = (mem.get("used", []) + [r["setup_id"]])[-200:]


def format_signal(sym, tf, r, link=None):
    lines = [f"{'🟢 ▲ LONG' if r['side'] == 'LONG' else '🔴 ▼ SHORT'} · {sym} · {tf}", r["trigger"],
             f"Entrada {r['entry']:.6g} · SL {r['sl']:.6g} ({r['risk_pct']:.2f}% · comisiones ≈ {r['fee_r']:.2f}R)",
             f"TP1 {r['tp1']:.6g} ({r['tp1_r']:g}R) · TP2 {r['tp2']:.6g} ({r['tp2_r']:g}R)",
             f"Semana anterior {r['week']} · ORB {r['orb']} · Vol {r['rvol']:.1f}x"]
    return "\n".join(lines + ([link] if link else []))


def why_text(sym, r):
    zones = sorted(r["zones"], key=lambda z: abs(z["near"] - r["close"]))[:4]
    txt = [f"{sym} · semana anterior {r['week']} · ORB {r['orb']} · precio {r['close']:.6g}"]
    for s in ("long", "short"):
        txt.append(f"{s.upper()}: {r[s + '_trig'] or '-'} · bloquea: {', '.join(r['block_' + s]) or 'nada'}")
    txt += [f"Zona {z['side']}: {z['near']:.6g}-{z['far']:.6g}" for z in zones] or ["Sin zonas atrapadas activas."]
    return "\n".join(txt)
