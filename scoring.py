"""Educational CIBIL-style score estimator (300-900). NOT the official CIBIL formula."""

WEIGHTS = {"Payment history": 0.35, "Credit utilisation": 0.30, "Credit age": 0.15,
           "Credit mix": 0.10, "New enquiries": 0.10}


def _clamp(x):
    return max(0.0, min(100.0, x))


def _parts(d):
    mix = 40 + 30 * (d["secured_loans"] > 0) + 30 * (d["unsecured_accounts"] > 0)
    if d["secured_loans"] + d["unsecured_accounts"] == 0:
        mix = 20
    return {
        "Payment history": _clamp(d["on_time"] - 8 * d["late_payments"] - (100 - d["on_time"])),
        "Credit utilisation": _clamp(100 - max(0, d["utilisation"] - 10) * 1.25),
        "Credit age": _clamp(20 + d["credit_age"] * 10),
        "Credit mix": float(mix),
        "New enquiries": _clamp(100 - d["enquiries"] * 18),
    }


def _score(parts):
    return round(300 + 6 * sum(parts[k] * w for k, w in WEIGHTS.items()))


def rating(score):
    for floor, name in ((790, "Excellent"), (750, "Very good"), (700, "Good"), (650, "Fair")):
        if score >= floor:
            return name
    return "Needs work"


def analyse(d):
    parts = _parts(d)
    score = _score(parts)
    actions = [
        ("Pay every EMI and card bill on time (set up auto-pay)", {"on_time": 100, "late_payments": 0}),
        ("Keep card usage below 30% of your limit", {"utilisation": min(d["utilisation"], 30)}),
        ("Avoid new loan or card applications for 6 months", {"enquiries": 0}),
        ("Keep your oldest card open (effect after 2 more years)", {"credit_age": d["credit_age"] + 2}),
    ]
    tips = []
    for text, change in actions:
        gain = _score(_parts({**d, **change})) - score
        if gain > 0:
            tips.append({"text": text, "gain": gain})
    tips.sort(key=lambda t: -t["gain"])
    return {"score": score, "rating": rating(score), "tips": tips,
            "parts": [{"name": k, "value": round(v), "weight": round(WEIGHTS[k] * 100)} for k, v in parts.items()]}
