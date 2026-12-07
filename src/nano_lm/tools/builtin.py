"""Real, safe, dependency-free tools: calculator, unit converter, clock."""
from __future__ import annotations

import ast
import operator as op
from datetime import datetime
from zoneinfo import ZoneInfo

from .registry import ToolRegistry

_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.Pow: op.pow}
_UN = {ast.UAdd: op.pos, ast.USub: op.neg}


def _eval(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(b) > 100:
            raise ValueError("exponent too large")
        return _BIN[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
        return _UN[type(node.op)](_eval(node.operand))
    raise ValueError("only numbers and + - * / // % ** ( ) are allowed")


def calculator(expression: str) -> float | int:
    """Evaluate an arithmetic expression exactly.

    Args:
        expression: Arithmetic such as "(12 + 8) * 3 / 4".
    """
    expr = expression.replace("×", "*").replace("÷", "/").replace("^", "**").replace(",", "")
    result = _eval(ast.parse(expr.strip(), mode="eval"))
    if isinstance(result, float):
        result = round(result, 10)
        if result.is_integer() and abs(result) < 1e15:
            result = int(result)
    return result


# unit -> (dimension, factor to the dimension's base unit)
_UNITS = {
    "mm": ("length", 0.001), "cm": ("length", 0.01), "m": ("length", 1.0), "km": ("length", 1000.0),
    "inch": ("length", 0.0254), "foot": ("length", 0.3048), "yard": ("length", 0.9144), "mile": ("length", 1609.344),
    "g": ("mass", 0.001), "kg": ("mass", 1.0), "ounce": ("mass", 0.028349523125), "pound": ("mass", 0.45359237),
    "ml": ("volume", 0.001), "l": ("volume", 1.0), "cup": ("volume", 0.2365882365), "gallon": ("volume", 3.785411784),
}
_ALIASES = {
    "millimeter": "mm", "millimeters": "mm", "centimeter": "cm", "centimeters": "cm", "meter": "m",
    "meters": "m", "metre": "m", "metres": "m", "kilometer": "km", "kilometers": "km", "kilometre": "km",
    "kilometres": "km", "inches": "inch", "in": "inch", "feet": "foot", "ft": "foot", "yards": "yard",
    "miles": "mile", "grams": "g", "gram": "g", "kilogram": "kg", "kilograms": "kg", "ounces": "ounce",
    "oz": "ounce", "pounds": "pound", "lb": "pound", "lbs": "pound", "milliliter": "ml", "milliliters": "ml",
    "liter": "l", "liters": "l", "litre": "l", "litres": "l", "cups": "cup", "gallons": "gallon",
    "celsius": "c", "fahrenheit": "f", "kelvin": "k", "°c": "c", "°f": "f",
}


def _canon(unit: str) -> str:
    u = unit.strip().lower()
    return _ALIASES.get(u, u)


def unit_converter(value: float, from_unit: str, to_unit: str) -> float:
    """Convert a value between units of length, mass, volume or temperature.

    Args:
        value: The number to convert.
        from_unit: Unit to convert from, e.g. "miles", "kg", "celsius".
        to_unit: Unit to convert to, e.g. "kilometers", "pounds", "fahrenheit".
    """
    a, b = _canon(from_unit), _canon(to_unit)
    if a in ("c", "f", "k") and b in ("c", "f", "k"):
        celsius = {"c": value, "f": (value - 32) * 5 / 9, "k": value - 273.15}[a]
        return round({"c": celsius, "f": celsius * 9 / 5 + 32, "k": celsius + 273.15}[b], 2)
    if a not in _UNITS or b not in _UNITS:
        raise ValueError(f"unsupported unit: {from_unit if a not in _UNITS else to_unit}")
    if _UNITS[a][0] != _UNITS[b][0]:
        raise ValueError(f"cannot convert {_UNITS[a][0]} to {_UNITS[b][0]}")
    return round(value * _UNITS[a][1] / _UNITS[b][1], 4)


def get_current_time(timezone: str = "UTC") -> dict:
    """Get the current date and time in an IANA timezone.

    Args:
        timezone: IANA timezone name such as "Asia/Tokyo" or "America/New_York".
    """
    now = datetime.now(ZoneInfo(timezone))
    return {"timezone": timezone, "datetime": now.strftime("%Y-%m-%d %H:%M:%S"), "weekday": now.strftime("%A")}


def builtin_registry() -> ToolRegistry:
    reg = ToolRegistry()
    for fn in (calculator, unit_converter, get_current_time):
        reg.register(fn)
    return reg
