"""Prueba offline: python test_trampas.py"""
import os, tempfile
import numpy as np
import backtest, config, trampas
from signals import SignalTracker
from smoke_test import synth

def resample(a, ms):
    k = (a[:, 0] // ms).astype(np.int64)
    return np.array([[u * ms, g[0, 1], g[:, 2].max(), g[:, 3].min(), g[-1, 4], g[:, 5].sum()]
                     for u in np.unique(k) for g in [a[k == u]]])

cfg = config.load(); cfg.timeframe = "3m"
total = tracker_n = 0
for off in (False, True):
    cfg.trap = {"week_filter": False, "orb_filter": False} if off else {}
    tr = SignalTracker(cfg, os.path.join(tempfile.mkdtemp(), "s.json"))
    for seed in range(1, 4):
        a = synth(n=12000, seed=seed, bar=60_000)          # 1m -> 3m/5m/15m
        b3 = resample(a, 180_000)
        hist = synth(n=4000, seed=seed + 50, bar=180_000)
        wk = np.array([[b3[0, 0] - 2 * trampas.WEEK, 90, 110, 85, 105, 1]])
        ctx = {"week": wk, "m5": resample(a, 300_000), "m15": resample(a, 900_000)}
        backtest.simulate(cfg, f"S{seed}", b3, ctx, tr)
    print("sin filtros" if off else "con filtros", "->", tr.short())
    total += tr.st["signals"]
# trampa construida a mano: máximo en 101, ruptura con volumen, fallo y caída
m = np.array([[i * 900_000, 100, 100.3, 99.7, 100, 100] for i in range(80)], float)
m[40, 2] = 101
m[55] = [55 * 900_000, 100, 101.3, 99.9, 100.2, 400]
m[57:60, 3] = 98
z = trampas.find_zones(m, trampas.DEFAULTS)
assert any(x["side"] == "SHORT" and x["near"] == 101 and x["far"] == 101.3 for x in z), z
m[:, 1:5] = 200 - m[:, [1, 3, 2, 4]]
assert any(x["side"] == "LONG" and x["near"] == 99 for x in trampas.find_zones(m, trampas.DEFAULTS))
assert total > 0
print("OK")
