"""Backtest de TRAMPAS con datos de Binance Futures.  Uso: python backtest.py BTCUSDT ETHUSDT SOLUSDT --dias 60"""
import argparse
import asyncio
import os
import tempfile

import aiohttp
import numpy as np

import config
import trampas
from signals import SignalTracker

URL = "https://fapi.binance.com/fapi/v1/klines"


async def download(s, sym, tf, start):
    rows = []
    while True:
        async with s.get(URL, params={"symbol": sym, "interval": tf, "startTime": int(start), "limit": 1500}) as r:
            r.raise_for_status()
            part = await r.json()
        rows += [[float(x) for x in k[:6]] for k in part]
        if len(part) < 1500:
            return np.array(rows[:-1])  # la última vela puede estar sin cerrar
        start = part[-1][0] + 1
        await asyncio.sleep(0.3)


def simulate(cfg, sym, bars, ctx, tracker, first=600):
    mem = {}
    for end in range(first, len(bars) + 1):
        a = bars[max(0, end - 700):end]
        tracker.update(sym, a[-1])
        r = trampas.evaluate(a, ctx, cfg, mem, busy=tracker.is_open(sym))
        if r and r["side"]:
            trampas.commit(mem, r)
            tracker.add(sym, r)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbols", nargs="+")
    ap.add_argument("--dias", type=int, default=60)
    args = ap.parse_args()
    cfg = config.load()
    path = os.path.join(tempfile.mkdtemp(), "bt.json")
    tracker = SignalTracker(cfg, path)
    tracker.save = lambda: None
    async with aiohttp.ClientSession() as s:
        import time
        now = time.time() * 1000
        t0 = now - args.dias * 86_400_000
        for sym in args.symbols:
            sym = sym.upper()
            ctx = {"week": await download(s, sym, "1w", t0 - 3 * trampas.WEEK),
                   "m5": await download(s, sym, "5m", t0 - 2 * 86_400_000),
                   "m15": await download(s, sym, "15m", t0 - 11 * 86_400_000)}
            bars = await download(s, sym, cfg.timeframe, t0)
            before = tracker.st["r_net"], tracker.st["closed"]
            simulate(cfg, sym, bars, ctx, tracker)
            print(f"{sym}: {tracker.st['closed'] - before[1]} operaciones, {tracker.st['r_net'] - before[0]:+.1f}R neto")
    print(tracker.stats_text())


if __name__ == "__main__":
    asyncio.run(main())
