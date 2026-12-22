"""Descarga y mantiene las velas 1w / 5m / 15m que necesita la estrategia TRAMPAS."""
import asyncio
import logging
import time

import numpy as np

from trampas import M15, WEEK, day_start, params

log = logging.getLogger("contexto")


class Contexto:
    def __init__(self, cfg, feed):
        self.cfg, self.feed, self.data = cfg, feed, {}

    async def _get(self, sym, n, tf):
        await asyncio.sleep(0.2)  # ritmo suave para no pasar el límite de la API
        return await self.feed.history(sym, n, tf)

    async def refresh(self, sym):
        now = time.time() * 1000
        d = dict(self.data.get(sym) or {})
        if "week" not in d or not len(d["week"]) or now >= d["week"][-1, 0] + 2 * WEEK:
            d["week"] = await self._get(sym, 4, "1w")
        start = day_start(now, params(self.cfg))
        if "m5" not in d or not (d["m5"][:, 0] == start).any():
            d["m5"] = await self._get(sym, 300, "5m")
        old = d.get("m15")
        if old is None or not len(old) or now - old[-1, 0] > 20 * M15:
            d["m15"] = await self._get(sym, 999, "15m")
        elif now >= old[-1, 0] + 2 * M15:
            new = await self._get(sym, 30, "15m")
            d["m15"] = np.vstack((old, new[new[:, 0] > old[-1, 0]]))[-1000:]
        self.data[sym] = d

    async def run(self, syms):
        sem = asyncio.Semaphore(3)

        async def one(s):
            async with sem:
                try:
                    await self.refresh(s)
                except Exception as e:  # noqa
                    log.warning("contexto %s: %s", s, e)

        while True:
            t0 = time.time()
            await asyncio.gather(*[one(s) for s in list(syms)])
            log.info("Contexto listo: %d/%d monedas (%.0f s)", len(self.data), len(syms), time.time() - t0)
            await asyncio.sleep(max(5, 300 - time.time() % 300 + 5))
