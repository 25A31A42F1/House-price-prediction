"""Utility helpers for formatting Indian Rupees (INR)."""


def format_inr(amount: float) -> str:
    """Format a numeric value as Indian Rupees (₹) using standard Cr/L grouping."""
    try:
        value = float(amount)
    except (TypeError, ValueError):
        return "N/A"
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1e7:
        return f"{sign}₹{value / 1e7:.2f} Cr ({sign}₹{value:,.0f})"
    if value >= 1e5:
        return f"{sign}₹{value / 1e5:.2f} L ({sign}₹{value:,.0f})"
    return f"{sign}₹{value:,.0f}"
