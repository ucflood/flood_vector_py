"""Daily river levels from the DMH (Dirección de Meteorología e Hidrología, Paraguay) for the dates of your satellite images.

Source: https://www.meteorologia.gov.py/nivel-rio/  ("VER MÁS" of each station). Every station has one paginated table
"Niveles Observados" (FECHA, NIVEL DEL DÍA in metres), newest first, 15 rows per page, one row per day since 1904 for Asunción
(~44 900 rows). There is no download button or API, so this script walks the pages: it estimates which page holds a date,
reads it, corrects the estimate from the dates it finds there, and keeps everything it reads in a local cache (date -> level),
so re-runs and neighbouring dates cost no extra requests.

Not tested against the live site (the page layout was read as rendered text, not as raw HTML): tests/test_dmh_nivel_rio.py
uses simulated pages. The parser looks for "dd-mm-yyyy ... 4.25m" after removing tags, so it tolerates markup changes
but not a different date or unit format. If the first real run reports 0 rows, open one page in the browser, view the
source and adapt `parse_page`.

Usage
  # levels (and 1-day trend, flag above a threshold) for a list of dates; the CSV needs a column `fecha` (YYYY-MM-DD)
  python pipeline/dmh_nivel_rio.py --dates data/events/fechas_ndwi_sentinel2.csv --out data/external/niveles_asuncion_fechas.csv
  # the whole daily series from a date (useful to join with ANY Sentinel-1 pass): ~290 pages from 2014-10-01, ~5 minutes
  python pipeline/dmh_nivel_rio.py --series-from 2014-10-01 --series-out data/external/nivel_asuncion_diario.csv

Be polite with the server: the default pause between requests is 1 s; do not lower it much. The levels are the gauge readings
published by the DMH (credited to the Armada and the ANNP for the Paraguay river); the page does not state the gauge datum.
"""
import argparse
import csv
import datetime as dt
import html as htmllib
import math
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://www.meteorologia.gov.py/nivel-rio/vermas_convencional.php"
PER_PAGE = 15
USER_AGENT = "flood-vector-py research script (public DMH data)"

# code= of each conventional station (from indexconvencional.php)
STATIONS = {
    "asuncion": "2000086218", "villeta": "2000086211", "alberdi": "2000086254", "pilar": "2000086255",
    "humaita": "2000086252", "ita_enramada": "2000086219", "puerto_antequera": "2000086184", "rosario": "2000086183",
    "concepcion": "2000086134", "vallemi": "2000086088", "fuerte_olimpo": "2000086010", "bahia_negra": "2000086033",
    "isla_margarita": "2000086009", "puerto_ladario": "2000082001", "puerto_murtinho": "2000082002", "caceres": "2000082003",
    "salto_del_guaira": "2000086210", "ciudad_del_este": "2000086248", "encarnacion": "2000086297", "ayolas": "2000086261",
    "villa_florida": "2000086262",
}

_TAG = re.compile(r"<[^>]+>")
_ROW = re.compile(r"(?<!\d)(\d{2})-(\d{2})-(\d{4})(?!\d)[\s|:;,]*(-?\d{1,3}(?:[.,]\d{1,3})?)\s*m(?![A-Za-zÀ-ÿ])")
_TOTAL = re.compile(r"total\s+de\s+(\d[\d.,]*)\s+registros", re.I)


def parse_page(text):
    """(rows, total): rows = [(date, level_m)] in page order, total = number of records announced by the page (or None)."""
    text = htmllib.unescape(_TAG.sub(" ", text)).replace("\xa0", " ")
    rows, seen = [], set()
    for d, m, y, v in _ROW.findall(text):
        try:
            day = dt.date(int(y), int(m), int(d))
        except ValueError:
            continue
        if day not in seen:
            seen.add(day)
            rows.append((day, float(v.replace(",", "."))))
    tot = _TOTAL.search(text)
    return rows, (int(re.sub(r"\D", "", tot.group(1))) if tot else None)


def http_get(url, tries=4, timeout=30):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise
            last = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
        time.sleep(2 ** i)
    raise RuntimeError(f"no response from {url}: {last}")


class DMHSeries:
    """Daily levels of one station, read on demand from the paginated table and cached by date."""

    def __init__(self, station="asuncion", delay=1.0, cache=None, getter=http_get, log=print, sleep=time.sleep):
        self.code = STATIONS.get(station, station)
        self.delay, self.getter, self.log, self.sleep = delay, getter, log, sleep
        self.cache = Path(cache) if cache else None
        self.series = {}           # date -> level (m) or None (the page shows no record that day)
        self.known = {}            # page -> newest date on it (valid for this run only: pages shift every day)
        self.oldest_on = {}        # page -> oldest date on it (same)
        self.newest = self.npages = None
        self.requests = 0
        self._load()

    # ---- cache -----------------------------------------------------------------------------------------------------
    def _load(self):
        if self.cache and self.cache.exists():
            with open(self.cache, newline="") as f:
                for r in csv.DictReader(f):
                    self.series[dt.date.fromisoformat(r["fecha"])] = float(r["nivel_m"]) if r["nivel_m"] != "" else None

    def save(self):
        if not self.cache:
            return
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["fecha", "nivel_m"])
            for d in sorted(self.series):
                w.writerow([d.isoformat(), "" if self.series[d] is None else f"{self.series[d]:.2f}"])

    # ---- pages -----------------------------------------------------------------------------------------------------
    def page(self, n):
        if self.requests:
            self.sleep(self.delay)
        self.requests += 1
        rows, total = parse_page(self.getter(f"{BASE}?code={self.code}&page={n}"))
        if total:
            self.npages = math.ceil(total / PER_PAGE)
        if not rows:
            return rows
        first, last = max(d for d, _ in rows), min(d for d, _ in rows)
        self.known[n], self.oldest_on[n] = first, last
        for d, v in rows:
            self.series[d] = v
        if len(rows) >= PER_PAGE:                       # a full page: days inside its span without a row are real gaps
            d = last
            while d <= first:
                self.series.setdefault(d, None)
                d += dt.timedelta(days=1)
        elif n != self.npages:
            self.log(f"WARNING: page {n} has only {len(rows)} rows; did the layout change?")
        if self.requests % 25 == 0:
            self.save()
        return rows

    def head(self):
        if self.newest is None:
            rows = self.page(1)
            if not rows:
                raise RuntimeError("page 1 has no 'dd-mm-yyyy ... 4.25m' rows: the layout is not what this parser expects "
                                   "(see the docstring)")
            self.newest = max(d for d, _ in rows)
            self.npages = self.npages or 1
        return self.newest

    def _estimate(self, target):
        p = min(self.known, key=lambda k: abs((self.known[k] - target).days))
        return p + (self.known[p] - target).days // PER_PAGE

    def locate(self, target):
        """Page number whose date span contains `target` (None if it is newer than the newest record or older than the oldest)."""
        self.head()
        if target > self.newest:
            return None
        lo, hi = 1, self.npages
        est = min(max(self._estimate(target), lo), hi)
        for _ in range(40):
            rows = self.page(est)
            if not rows:
                hi = est - 1
            else:
                first, last = max(d for d, _ in rows), min(d for d, _ in rows)
                if last <= target <= first:
                    return est
                if target > first:
                    hi = est - 1
                    est -= max(1, (target - first).days // PER_PAGE)
                else:
                    lo = est + 1
                    est += max(1, (last - target).days // PER_PAGE)
            if lo > hi:
                return None
            est = min(max(est, lo), hi)
        return None

    # ---- public ----------------------------------------------------------------------------------------------------
    def level(self, day):
        if day not in self.series:
            self.locate(day)
        return self.series.get(day)

    def levels(self, days):
        """{date: level or None} for every date in `days` (ascending order keeps page reuse high)."""
        return {d: self.level(d) for d in sorted(set(days))}

    def fetch_range(self, d0, d1):
        """Read every page from the one holding d1 (newest) back to d0, so the daily series d0..d1 is in memory."""
        self.head()
        d1 = min(d1, self.newest)
        n = self.locate(d1) or 1
        while n <= self.npages:
            if n not in self.oldest_on and not self.page(n):
                break
            if self.oldest_on[n] <= d0:
                break
            n += 1
        return {d: v for d, v in self.series.items() if d0 <= d <= d1}


# ---- table of levels around image dates ----------------------------------------------------------------------------
def read_dates(path):
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        col = "fecha" if "fecha" in rd.fieldnames else rd.fieldnames[0]
        return [(dt.date.fromisoformat(r[col].strip()), {k: v for k, v in r.items() if k != col}) for r in rd if r[col].strip()]


def trend(prev, nxt, tol=0.04):
    if prev is None or nxt is None:
        return ""
    d = nxt - prev
    return "sube" if d > tol else "baja" if d < -tol else "estable"


def neighbour(ser, day, step, max_days=3):
    """(level, days away) of the nearest day with a record on one side of `day` (up to max_days); (None, None) if none."""
    for k in range(1, max_days + 1):
        v = ser.level(day + dt.timedelta(days=step * k))
        if v is not None:
            return v, k
    return None, None


def build_table(dates, ser, umbral=3.20, tol=0.04, max_gap=3):
    """One row per requested date: level, nearest level before / after (a missing day in the DMH table is skipped, up to
    max_gap days), change over 2 days (scaled when the neighbours are further away), trend and threshold flag."""
    days = {d for d, _ in dates}
    ser.levels(days | {d - dt.timedelta(days=1) for d in days} | {d + dt.timedelta(days=1) for d in days})
    out = []
    for d, extra in dates:
        lv = ser.series.get(d)
        prev, kp = neighbour(ser, d, -1, max_gap)
        nxt, kn = neighbour(ser, d, +1, max_gap)
        dif = None if prev is None or nxt is None else (nxt - prev) * 2.0 / (kp + kn)      # m per 2 days
        out.append(dict(fecha=d.isoformat(), nivel_m="" if lv is None else f"{lv:.2f}",
                        nivel_dia_anterior_m="" if prev is None else f"{prev:.2f}",
                        nivel_dia_siguiente_m="" if nxt is None else f"{nxt:.2f}",
                        dias_anterior="" if kp is None else kp, dias_siguiente="" if kn is None else kn,
                        dif_centrada_m="" if dif is None else f"{dif:+.2f}",
                        tendencia=trend(0.0, dif, tol) if dif is not None else "",
                        sobre_umbral="" if lv is None else int(lv >= umbral), **extra))
    return out


def write_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None, getter=http_get, sleep=time.sleep):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--station", default="asuncion", help=f"one of {', '.join(STATIONS)} or a raw DMH code (default asuncion)")
    p.add_argument("--dates", help="CSV with a column `fecha` (YYYY-MM-DD); other columns (e.g. nota) are copied to the output")
    p.add_argument("--date", action="append", default=[], help="a single date YYYY-MM-DD (repeatable)")
    p.add_argument("--out", default="data/external/niveles_fechas.csv")
    p.add_argument("--umbral", type=float, default=3.20, help="level (m) for the `sobre_umbral` flag (default 3.20: backwater limit)")
    p.add_argument("--tol", type=float, default=0.04, help="change in 2 days (m) above which the trend is 'sube' / 'baja'")
    p.add_argument("--series-from", help="also write the full daily series from this date (YYYY-MM-DD)")
    p.add_argument("--series-to", help="end of the daily series (default: newest record)")
    p.add_argument("--series-out", default="data/external/nivel_diario.csv")
    p.add_argument("--cache", help="date->level cache (default data/external/dmh_cache_<station>.csv)")
    p.add_argument("--delay", type=float, default=1.0, help="seconds between requests (be polite)")
    a = p.parse_args(argv)
    if not (a.dates or a.date or a.series_from):
        p.error("give --dates, --date or --series-from")
    cache = a.cache or f"data/external/dmh_cache_{a.station}.csv"
    ser = DMHSeries(a.station, delay=a.delay, cache=cache, getter=getter, sleep=sleep)
    try:
        if a.dates or a.date:
            dates = read_dates(a.dates) if a.dates else []
            dates += [(dt.date.fromisoformat(s), {}) for s in a.date]
            rows = build_table(dates, ser, a.umbral, a.tol)
            write_csv(a.out, rows)
            ok = sum(r["nivel_m"] != "" for r in rows)
            print(f"{ok}/{len(rows)} fechas con nivel -> {a.out} ({ser.requests} páginas pedidas)")
            if ok < len(rows):
                print("sin dato:", ", ".join(r["fecha"] for r in rows if r["nivel_m"] == ""))
        if a.series_from:
            d0 = dt.date.fromisoformat(a.series_from)
            d1 = dt.date.fromisoformat(a.series_to) if a.series_to else dt.date.max
            rng = ser.fetch_range(d0, d1)
            write_csv(a.series_out, [dict(fecha=d.isoformat(), nivel_m="" if v is None else f"{v:.2f}") for d, v in sorted(rng.items())])
            print(f"serie diaria {min(rng)} a {max(rng)}: {len(rng)} días, {sum(v is None for v in rng.values())} sin dato -> {a.series_out}")
    finally:
        ser.save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
