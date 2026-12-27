"""Generate the deterministic demonstration dataset used by the dashboard.

The data are synthetic. Each day gets one short document assembled from template
sentences, and each topic sentence is included with a probability that is a known
function of the day. ``topic_probabilities`` returns those probabilities, so the
research study in ``experiments/`` can compare forecasts with the true process.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parents[1] / "data" / "sample_text.csv"
START = pd.Timestamp("2024-01-01")
DAYS = 730
SEED = 42

# Every template below contains its topic word exactly once, so a topic's daily
# count is 1 when its sentence is included and 0 otherwise.
TOPICS = ("traffic", "climate", "outage", "sales", "health", "parks")
OUTAGE_STARTS = (80, 255, 430, 610)
GENERAL_EXTRA = 0.35  # chance of a general sentence on a day that already has one
GENERAL_TEMPLATES = (
    "Community parks received positive feedback from residents.",
    "Public transport upgrades improved the commuter experience.",
    "The city opened a new health and education support centre.",
)


def inclusion_probabilities(day_number: int) -> dict[str, float]:
    """Chance that each of the four specific topic sentences appears on a day."""
    traffic_rate = 0.8 + 0.0015 * day_number + 0.5 * np.sin(day_number / 14)
    climate_rate = 0.3 + 0.0012 * day_number + 0.28 * np.sin(day_number / 28)
    outage_spike = any(
        start_day <= day_number <= start_day + 9
        for start_day in OUTAGE_STARTS
    )
    outage_rate = 0.22 + (1.25 if outage_spike else 0.0)
    sales_rate = 0.4 + 0.48 * ((day_number % 30) > 22)
    return {
        "traffic": min(0.95, max(0.08, traffic_rate / 2.1)),
        "climate": min(0.9, max(0.05, climate_rate / 1.8)),
        "outage": min(0.9, outage_rate / 1.6),
        "sales": min(0.9, sales_rate / 1.4),
    }


def topic_probabilities(days: int = DAYS, start: pd.Timestamp = START) -> pd.DataFrame:
    """True daily probability that each topic word appears, one row per day.

    A general sentence is added when no topic sentence was drawn, and otherwise
    with probability 0.35; it is one of three templates chosen uniformly, so
    "health" and "parks" each appear with a third of that probability.
    """
    rows = []
    for day_number in range(days):
        p = inclusion_probabilities(day_number)
        none = float(np.prod([1.0 - value for value in p.values()]))
        general = none + (1.0 - none) * GENERAL_EXTRA
        rows.append({**p, "health": general / 3, "parks": general / 3})
    index = pd.date_range(start, periods=days, freq="D", name="date")
    return pd.DataFrame(rows, index=index, columns=list(TOPICS))


def generate_sample_data(days: int = DAYS, seed: int = SEED) -> pd.DataFrame:
    """Create realistic dated text with topic trends, cycles, and incident spikes."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, str]] = []

    traffic_templates = [
        "Traffic congestion increased near the city centre.",
        "Road repairs caused traffic delays during the morning commute.",
        "New traffic signals improved vehicle flow downtown.",
        "Residents reported delayed buses and heavy traffic.",
    ]
    climate_templates = [
        "Climate adaptation projects expanded across the county.",
        "Heavy rainfall renewed discussion about climate resilience.",
        "The climate programme supported tree planting and clean energy.",
    ]
    outage_templates = [
        "A brief network outage affected online services.",
        "Engineers restored service after the reported outage.",
        "Customers reported slow connections but no major outage.",
    ]
    sales_templates = [
        "Retail sales improved after the weekend promotion.",
        "Monthly sales were supported by stronger customer demand.",
        "The sales team introduced a new product campaign.",
    ]
    general_templates = list(GENERAL_TEMPLATES)

    for day_number in range(days):
        date = START + pd.Timedelta(days=day_number)
        texts: list[str] = []
        p = inclusion_probabilities(day_number)

        if rng.random() < p["traffic"]:
            texts.append(str(rng.choice(traffic_templates)))
        if rng.random() < p["climate"]:
            texts.append(str(rng.choice(climate_templates)))
        if rng.random() < p["outage"]:
            texts.append(str(rng.choice(outage_templates)))
        if rng.random() < p["sales"]:
            texts.append(str(rng.choice(sales_templates)))
        if not texts or rng.random() < GENERAL_EXTRA:
            texts.append(str(rng.choice(general_templates)))

        rows.append({"date": date.date().isoformat(), "text": " ".join(texts)})

    return pd.DataFrame(rows)


if __name__ == "__main__":
    frame = generate_sample_data()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(frame)} records to {OUTPUT}")
