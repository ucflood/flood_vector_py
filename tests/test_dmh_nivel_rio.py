"""DMH river-level fetcher (pipeline/dmh_nivel_rio.py) against a simulated paginated site: no network is used."""
import csv
import datetime as dt
import importlib.util
import math
import pathlib
import random
import urllib.error

import pytest

PIPE = pathlib.Path(__file__).resolve().parents[1] / "pipeline"
spec = importlib.util.spec_from_file_location("dmh", PIPE / "dmh_nivel_rio.py")
dmh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dmh)

START, END = dt.date(1904, 1, 1), dt.date(2026, 12, 2)
GAPS = {dt.date(1950, 3, 3), dt.date(2018, 5, 20), dt.date(2019, 1, 21), dt.date(2016, 9, 30), dt.date(1990, 1, 1)}


def level(d):
    return round(2.0 + 3.0 * math.sin((d - START).days / 57.0), 2)


class FakeSite:
    """Newest-first table, 15 rows per page, one row a day except GAPS; counts requests."""

    def __init__(self, style="table", end=END):
        days = [START + dt.timedelta(days=i) for i in range((end - START).days + 1)]
        self.records = [d for d in reversed(days) if d not in GAPS]
        self.style, self.urls = style, []

    def __call__(self, url):
        self.urls.append(url)
        n = int(url.rsplit("page=", 1)[1])
        chunk = self.records[(n - 1) * 15:n * 15]
        head = f"<p>Mostrando registros del {(n - 1) * 15 + 1} al {(n - 1) * 15 + len(chunk)} de un total de {len(self.records)} registros</p>"
        if self.style == "table":
            body = "".join(f"<tr><td>{d:%d-%m-%Y}</td><td>{level(d):.2f}m</td></tr>" for d in chunk)
            return f"<html><table><thead><tr><th>FECHA</th><th>NIVEL DEL DÍA</th></tr></thead><tbody>{body}</tbody></table>{head}</html>"
        return head + "\n" + "\n".join(f"| {d:%d-%m-%Y} | {level(d):.2f}m |".replace(".", ",") for d in chunk)


def series(site, tmp_path, name="c.csv", **kw):
    return dmh.DMHSeries("asuncion", delay=0, cache=tmp_path / name, getter=site, log=lambda *a: None, sleep=lambda s: None, **kw)


def test_parse_page_variants():
    rows, total = dmh.parse_page("<td>02-12-2026</td><td>4.25m</td><td>01-12-2026</td><td>-0.38&nbsp;m</td>"
                                 "Mostrando registros del 1 al 15 de un total de 44866 registros")
    assert rows == [(dt.date(2026, 12, 2), 4.25), (dt.date(2026, 12, 1), -0.38)] and total == 44866
    rows, _ = dmh.parse_page("02-12-2026 | 4,25m\n31-02-2026 | 1.00m\n01-12-2026 | 3.96 m")
    assert [r[1] for r in rows] == [4.25, 3.96]                       # comma decimals, impossible dates dropped
    assert dmh.parse_page("sin datos")[0] == []


@pytest.mark.parametrize("style", ["table", "text"])
def test_levels_for_random_dates_cost_few_requests(tmp_path, style):
    site = FakeSite(style)
    ser = series(site, tmp_path)
    rng = random.Random(1)
    days = [START + dt.timedelta(days=rng.randrange(0, (END - START).days)) for _ in range(12)]
    got = ser.levels(days)
    for d in days:
        assert got[d] == (None if d in GAPS else level(d)), d
    assert len(site.urls) <= 12 * 7                                      # each lookup converges in a handful of pages


def test_gaps_and_future_dates(tmp_path):
    site = FakeSite()
    ser = series(site, tmp_path)
    assert ser.level(dt.date(2018, 5, 20)) is None and dt.date(2018, 5, 20) in ser.series
    assert ser.level(END + dt.timedelta(days=5)) is None
    assert ser.level(dt.date(1850, 1, 1)) is None                       # older than the series: no crash
    assert ser.level(END) == level(END)


def test_dates_in_one_page_share_a_request_and_cache_avoids_the_site(tmp_path):
    site = FakeSite()
    ser = series(site, tmp_path)
    days = [dt.date(2019, 5, 14) + dt.timedelta(days=i) for i in range(10)]
    ser.levels(days)
    n1 = len(site.urls)
    assert n1 <= 6
    ser.save()
    site2 = FakeSite()
    ser2 = series(site2, tmp_path)
    assert ser2.levels(days) == {d: level(d) for d in days} and site2.urls == []     # fully answered from the cache


def test_cache_survives_new_records_shifting_the_pages(tmp_path):
    ser = series(FakeSite(), tmp_path)
    ser.level(dt.date(2019, 5, 14))
    ser.save()
    later = FakeSite(end=END + dt.timedelta(days=40))                   # 40 new days: every page number moved
    ser2 = series(later, tmp_path)
    assert ser2.level(dt.date(2019, 5, 14)) == level(dt.date(2019, 5, 14))
    assert ser2.level(dt.date(2016, 1, 20)) == level(dt.date(2016, 1, 20))


def test_range_fetch_matches_the_site(tmp_path):
    site = FakeSite()
    ser = series(site, tmp_path)
    d0, d1 = dt.date(2014, 10, 1), dt.date(2015, 3, 31)
    rng = ser.fetch_range(d0, d1)
    assert set(rng) == {d0 + dt.timedelta(days=i) for i in range((d1 - d0).days + 1)}
    assert all(v == level(d) for d, v in rng.items())
    assert len(site.urls) <= (d1 - d0).days // 15 + 10
    full = series(FakeSite(), tmp_path, "d.csv").fetch_range(dt.date(2026, 11, 1), dt.date(2030, 1, 1))
    assert max(full) == END                                             # a future end date is clipped to the newest record


def test_http_get_retries_server_errors(monkeypatch):
    calls = {"n": 0}

    class R:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b"ok"

    def fake_urlopen(req, timeout=0):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.URLError("boom")
        return R()

    monkeypatch.setattr(dmh.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(dmh.time, "sleep", lambda s: None)
    assert dmh.http_get("http://x") == "ok" and calls["n"] == 3
    monkeypatch.setattr(dmh.urllib.request, "urlopen", lambda req, timeout=0: (_ for _ in ()).throw(
        urllib.error.HTTPError("http://x", 404, "nf", {}, None)))
    with pytest.raises(urllib.error.HTTPError):
        dmh.http_get("http://x")


def test_layout_change_is_reported(tmp_path):
    ser = series(lambda url: "<html>nada</html>", tmp_path)
    with pytest.raises(RuntimeError, match="layout"):
        ser.level(dt.date(2019, 5, 14))


def test_cli_dates_table(tmp_path):
    site = FakeSite()
    src = tmp_path / "fechas.csv"
    src.write_text("fecha,nota,resaltada\n2019-05-14,pico,1\n2019-05-20,,0\n2019-01-21,hueco,0\n2030-01-01,futuro,0\n", encoding="utf-8")
    out = tmp_path / "o.csv"
    assert dmh.main(["--dates", str(src), "--out", str(out), "--cache", str(tmp_path / "c.csv"), "--delay", "0"],
                    getter=site, sleep=lambda s: None) == 0
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert [r["fecha"] for r in rows] == ["2019-05-14", "2019-05-20", "2019-01-21", "2030-01-01"]
    r0 = rows[0]
    d = dt.date(2019, 5, 14)
    assert float(r0["nivel_m"]) == level(d) and r0["nota"] == "pico" and r0["resaltada"] == "1"
    diff = level(d + dt.timedelta(days=1)) - level(d - dt.timedelta(days=1))
    assert float(r0["dif_centrada_m"]) == pytest.approx(diff, abs=0.011)
    assert r0["tendencia"] == ("sube" if diff > 0.04 else "baja" if diff < -0.04 else "estable")
    assert r0["sobre_umbral"] == str(int(level(d) >= 3.20))
    assert rows[2]["nivel_m"] == "" and rows[2]["sobre_umbral"] == ""   # gap day: left empty, not invented
    assert rows[3]["nivel_m"] == ""                                      # future date


def test_missing_neighbour_day_is_skipped_not_left_empty(tmp_path):
    site = FakeSite()
    out = tmp_path / "o.csv"
    assert dmh.main(["--date", "2019-01-22", "--date", "2016-10-01", "--out", str(out), "--cache", str(tmp_path / "c.csv"),
                     "--delay", "0"], getter=site, sleep=lambda s: None) == 0
    r = {x["fecha"]: x for x in csv.DictReader(open(out, encoding="utf-8"))}
    a = r["2019-01-22"]                                                  # 2019-01-21 has no record: uses 2019-01-20
    assert a["dias_anterior"] == "2" and a["dias_siguiente"] == "1"
    assert float(a["nivel_dia_anterior_m"]) == level(dt.date(2019, 1, 20))
    expected = (level(dt.date(2019, 1, 23)) - level(dt.date(2019, 1, 20))) * 2 / 3
    assert float(a["dif_centrada_m"]) == pytest.approx(expected, abs=0.011) and a["tendencia"] != ""
    b = r["2016-10-01"]                                                  # 2016-09-30 is a gap too
    assert b["dias_anterior"] == "2"


def test_cli_series_and_station_codes(tmp_path):
    out = tmp_path / "s.csv"
    assert dmh.main(["--series-from", "2026-10-01", "--series-out", str(out), "--cache", str(tmp_path / "c.csv"), "--delay", "0"],
                    getter=FakeSite(), sleep=lambda s: None) == 0
    rows = list(csv.DictReader(open(out)))
    assert rows[0]["fecha"] == "2026-10-01" and rows[-1]["fecha"] == "2026-12-02" and len(rows) == 63
    assert dmh.STATIONS["asuncion"] == "2000086218"
    with pytest.raises(SystemExit):
        dmh.main([])


def test_shipped_date_list_is_valid():
    path = pathlib.Path(__file__).resolve().parents[1] / "data" / "events" / "fechas_ndwi_sentinel2.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    days = [dt.date.fromisoformat(r["fecha"]) for r in rows]
    assert len(days) == len(set(days)) == 116 and days == sorted(days)
    assert min(days) >= dt.date(2015, 6, 23)                              # Sentinel-2A launched mid-2015
