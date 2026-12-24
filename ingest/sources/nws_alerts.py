"""Example source: active NWS alerts for one state, from api.weather.gov."""

import requests


def fetch(ctx):
    area = ctx.options.get("area", "VT")
    resp = requests.get(
        "https://api.weather.gov/alerts/active",
        params={"area": area},
        # NWS asks every client to identify itself.
        headers={"User-Agent": "Benchmark-Bombogenesis data-ingest (github.com/Benchmark-Bombogenesis/data-ingest)",
                 "Accept": "application/geo+json"},
        timeout=30,
    )
    resp.raise_for_status()
    ctx.save_json("latest.json", resp.json())
