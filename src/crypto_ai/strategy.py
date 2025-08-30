from __future__ import annotations

def simple_action_from_signal(signal: str):
    """
    Map model signal to human-friendly action. Placeholder only.
    """
    if signal == "BUY":
        return "OPEN_LONG"
    if signal == "SELL":
        return "OPEN_SHORT"
    return "HOLD"
