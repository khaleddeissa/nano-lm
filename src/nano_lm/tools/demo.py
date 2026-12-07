"""Demo tools with fake-but-deterministic data. They show the *mechanics* of tool calling
without needing the internet; the same functions generate the synthetic training data."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from datetime import date

from .knowledge import KB_ITEMS
from .registry import ToolRegistry

CITIES_TRAIN = ["Paris", "Tokyo", "Cairo", "London", "New York", "Berlin", "Madrid", "Rome", "Sydney", "Toronto",
                "Dubai", "Mumbai", "Seoul", "Lagos", "Mexico City"]
CITIES_EVAL = ["Istanbul", "Nairobi", "Lima", "Oslo", "Athens"]   # never seen in training: tests copying new names
CITIES = CITIES_TRAIN + CITIES_EVAL
_CONDITIONS = ["sunny", "partly cloudy", "cloudy", "light rain", "rainy", "windy", "clear"]

# 1 USD = X units (fixed demo rates)
RATES = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79, "JPY": 150.0, "EGP": 48.0, "CAD": 1.36, "AUD": 1.52, "INR": 83.0}


def get_weather(city: str) -> dict:
    """Get the current weather for a city (demo data).

    Args:
        city: City name, e.g. "Paris".
    """
    h = int(hashlib.md5(city.strip().lower().encode()).hexdigest(), 16)
    return {"city": city, "temperature_c": (h % 36) - 2, "condition": _CONDITIONS[(h >> 8) % len(_CONDITIONS)],
            "humidity": 30 + (h >> 16) % 61}


_STOP = set("the is of a an what which in on are does do how who to for and by as it its at from with this that tell me name many "
            "was were be been can you please about".split())


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


_DOCS = [(item, set(_words(item.question + " " + item.sentence))) for item in KB_ITEMS]
_DF = Counter(w for _, ws in _DOCS for w in ws)


def web_search(query: str) -> list[dict]:
    """Search a small built-in knowledge base and return the best 3 snippets (demo).

    Args:
        query: What to search for.
    """
    q = set(_words(query))
    n = len(_DOCS)
    ranked = sorted(_DOCS, key=lambda d: -sum(math.log(1 + n / _DF[w]) for w in q & d[1]))
    return [{"title": it.question, "snippet": it.sentence} for it, _ in ranked[:3]]


def convert_currency(amount: float, from_currency: str, to_currency: str) -> dict:
    """Convert money between currencies using fixed demo rates.

    Args:
        amount: Amount of money.
        from_currency: ISO code such as USD.
        to_currency: ISO code such as EUR.
    """
    a, b = from_currency.upper(), to_currency.upper()
    if a not in RATES or b not in RATES:
        raise ValueError(f"unsupported currency: {a if a not in RATES else b}")
    return {"amount": round(amount / RATES[a] * RATES[b], 2), "currency": b}


def calculate_bmi(weight_kg: float, height_m: float) -> dict:
    """Compute body-mass index.

    Args:
        weight_kg: Weight in kilograms.
        height_m: Height in meters.
    """
    bmi = round(weight_kg / (height_m ** 2), 1)
    cat = "underweight" if bmi < 18.5 else "normal" if bmi < 25 else "overweight" if bmi < 30 else "obese"
    return {"bmi": bmi, "category": cat}


def calculate_tip(bill_amount: float, tip_percent: float) -> dict:
    """Compute a tip and the total bill.

    Args:
        bill_amount: Bill before tip.
        tip_percent: Tip percentage, e.g. 15.
    """
    tip = round(bill_amount * tip_percent / 100, 2)
    return {"tip": tip, "total": round(bill_amount + tip, 2)}


def days_between_dates(start_date: str, end_date: str) -> dict:
    """Count the days between two dates.

    Args:
        start_date: Start date, YYYY-MM-DD.
        end_date: End date, YYYY-MM-DD.
    """
    return {"days": (date.fromisoformat(end_date) - date.fromisoformat(start_date)).days}


def set_timer(minutes: int, label: str = "timer") -> dict:
    """Start a countdown timer.

    Args:
        minutes: Duration in minutes.
        label: Name of the timer.
    """
    return {"status": "started", "label": label, "minutes": minutes}


def create_reminder(text: str, when: str) -> dict:
    """Create a reminder.

    Args:
        text: What to be reminded about.
        when: When to remind, e.g. "tomorrow at 9am".
    """
    return {"status": "created", "text": text, "when": when}


DEMO_FUNCTIONS = [get_weather, web_search, convert_currency, calculate_bmi, calculate_tip,
                  days_between_dates, set_timer, create_reminder]


def demo_registry(include_builtin: bool = True) -> ToolRegistry:
    from .builtin import builtin_registry
    reg = builtin_registry() if include_builtin else ToolRegistry()
    for fn in DEMO_FUNCTIONS:
        reg.register(fn)
    return reg
