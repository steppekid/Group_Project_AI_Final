"""BishkekAir health advisor - a rule-based expert system (classical AI).

Three parts, as in a textbook expert system:
  1. KNOWLEDGE BASE  - IF-THEN rules written as data (RULES below). Based on the US EPA / AirNow
                        AQI activity guidance for PM2.5 (who is sensitive, which exertion to reduce
                        at which AQI category).
  2. WORKING MEMORY  - facts about the situation, extracted from the ML forecast and the user's
                        profile (extract_facts).
  3. INFERENCE ENGINE - forward chaining: repeatedly fire every rule whose conditions match the
                        facts, add its conclusions as new facts, until nothing new can be derived
                        (ForwardChainer). Every piece of advice keeps the chain of rules that
                        produced it, so the user can see WHY it was given (explanation facility).

Used by the dashboard:  advise(forecast_dataframe, profile) -> list of advice dicts.
Run `python -m src.advisor` to print the knowledge base and a worked example.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.aqi import CATEGORIES, category_index

CAT_SHORT = ["Good", "Moderate", "USG", "Unhealthy", "Very Unhealthy", "Hazardous"]
RISK = ["low", "moderate", "high", "very high", "severe"]
INTENSITY = {"run": "high", "walk": "moderate", "outdoor_kids": "moderate", "commute": "light", "none": "none"}


# ======================================================================= 1. knowledge base
@dataclass
class Rule:
    id: str
    conditions: list            # list of (fact, operator, value)
    then: dict = field(default_factory=dict)   # new facts to assert
    advice: dict | None = None  # advice to give: title, text, severity
    source: str = ""            # where the knowledge comes from

    def matches(self, wm: dict) -> bool:
        return all(_test(wm.get(f), op, v) for f, op, v in self.conditions)

    def text(self) -> str:
        cond = " AND ".join(f"{_name(f)} {op} {_val(f, v)}" for f, op, v in self.conditions)
        if self.advice:
            concl = f'ADVISE "{self.advice["title"]}"'
        else:
            concl = " AND ".join(f"{_name(f)} = {_val(f, v)}" for f, v in self.then.items())
        return f"{self.id}: IF {cond} THEN {concl}"


def _test(x, op, v):
    if x is None:
        return False
    if op == "in":
        return x in v
    ops = {"==": lambda: x == v, "!=": lambda: x != v, ">=": lambda: x >= v,
           "<=": lambda: x <= v, ">": lambda: x > v, "<": lambda: x < v}
    return ops[op]()


def _name(f):
    return {"max_cat_24h": "worst category (next 24 h)", "now_cat": "category now",
            "risk": "risk level", "unhealthy_hours": "unhealthy hours (24 h)",
            "best_cat": "best-window category"}.get(f, f)


def _val(f, v):
    if isinstance(v, str) and v in ("max_cat_24h", "now_cat", "best_cat", "risk"):
        return _name(v)
    if f in ("max_cat_24h", "now_cat", "best_cat") and isinstance(v, int):
        return CAT_SHORT[v]
    if f == "risk" and isinstance(v, int):
        return RISK[v]
    if isinstance(v, (list, tuple)):
        return "{" + ", ".join(str(x) for x in v) + "}"
    return str(v)


EPA = "US EPA / AirNow AQI guidance for PM2.5"
RULES: list[Rule] = [
    # ---- derive the risk level (EPA: who is affected at which category) ----
    Rule("R1", [("max_cat_24h", "==", 0)], {"risk": 0}, source=EPA),
    Rule("R2", [("max_cat_24h", "==", 1), ("sensitive", "==", False)], {"risk": 0}, source=EPA),
    Rule("R3", [("max_cat_24h", "==", 1), ("sensitive", "==", True)], {"risk": 1}, source=EPA),
    Rule("R4", [("max_cat_24h", "==", 2), ("sensitive", "==", False)], {"risk": 1}, source=EPA),
    Rule("R5", [("max_cat_24h", "==", 2), ("sensitive", "==", True)], {"risk": 2}, source=EPA),
    Rule("R6", [("max_cat_24h", "==", 3), ("sensitive", "==", False)], {"risk": 2}, source=EPA),
    Rule("R7", [("max_cat_24h", "==", 3), ("sensitive", "==", True)], {"risk": 3}, source=EPA),
    Rule("R8", [("max_cat_24h", "==", 4), ("sensitive", "==", False)], {"risk": 3}, source=EPA),
    Rule("R9", [("max_cat_24h", ">=", 4), ("sensitive", "==", True)], {"risk": 4}, source=EPA),
    Rule("R10", [("max_cat_24h", "==", 5)], {"risk": 4}, source=EPA),
    # ---- derive helper facts ----
    Rule("R11", [("best_cat", "<", "max_cat_24h")], {"has_clean_window": True}),
    Rule("R12", [("now_cat", "<=", 1), ("max_cat_24h", ">=", 3)], {"worsening": True}),
    Rule("R13", [("risk", ">=", 2), ("intensity", "!=", "none")], {"exposure_concern": True}),

    # ---- advice rules ----
    Rule("A1", [("risk", "==", 0)],
         advice={"title": "Normal activity is fine",
                 "text": "Air quality is acceptable for you. No need to change your plans.", "severity": 0},
         source=EPA),
    Rule("A2", [("risk", "==", 1), ("intensity", "in", ["high", "moderate"])],
         advice={"title": "Take it easier outdoors",
                 "text": "Make long or intense outdoor activity shorter and take more breaks. "
                         "Watch for coughing or shortness of breath.", "severity": 2}, source=EPA),
    Rule("A3", [("risk", "==", 2), ("intensity", "in", ["high", "moderate"])],
         advice={"title": "Reduce outdoor exertion",
                 "text": "Avoid long or heavy exertion outside. Move your activity to the cleanest time "
                         "window or indoors.", "severity": 3}, source=EPA),
    Rule("A4", [("risk", ">=", 3), ("intensity", "in", ["high", "moderate"])],
         advice={"title": "Avoid outdoor activity",
                 "text": "Do your exercise or play indoors today. Keep any time outside as short as possible.",
                 "severity": 4}, source=EPA),
    Rule("A5", [("risk", ">=", 2), ("intensity", "==", "light")],
         advice={"title": "Limit time outside while commuting",
                 "text": "Choose public transport or a car with recirculated air over walking along busy roads, "
                         "and avoid waiting outdoors during the peak hours.", "severity": 2}),
    Rule("A6", [("risk", ">=", 1), ("has_clean_window", "==", True), ("intensity", "!=", "none")],
         advice={"title": "Best time to go out", "text": "The cleanest air in the next 24 hours is expected "
                 "around {best_window} ({best_cat_name}). Plan outdoor activity then.", "severity": 1}),
    Rule("A7", [("asthma", "==", True), ("risk", ">=", 1)],
         advice={"title": "Asthma: keep your reliever inhaler with you",
                 "text": "Follow your asthma action plan. If symptoms get worse, reduce activity and contact "
                         "your doctor.", "severity": 3}, source=EPA),
    Rule("A8", [("heart", "==", True), ("risk", ">=", 2)],
         advice={"title": "Heart condition: watch for symptoms",
                 "text": "Chest pain, palpitations, shortness of breath or unusual tiredness can be linked to "
                         "air pollution. Contact a doctor if they appear.", "severity": 3}, source=EPA),
    Rule("A9", [("pregnant", "==", True), ("risk", ">=", 2)],
         advice={"title": "Pregnancy: limit exposure",
                 "text": "Pregnant people are more sensitive to fine particles. Keep outdoor time short during "
                         "the unhealthy hours.", "severity": 3}, source=EPA),
    Rule("A10", [("activity", "==", "outdoor_kids"), ("max_cat_24h", ">=", 2)],
         advice={"title": "Children playing outside",
                 "text": "Children breathe more air for their size. Keep outdoor play short and schedule it "
                         "around {best_window}.", "severity": 3}, source=EPA),
    Rule("A11", [("exposure_concern", "==", True), ("risk", ">=", 3)],
         advice={"title": "If you must go out, wear a mask",
                 "text": "A well-fitted N95 / KN95 respirator lowers the amount of fine particles you breathe. "
                         "Cloth or surgical masks give little protection.", "severity": 2}, source=EPA),
    Rule("A12", [("unhealthy_hours", ">=", 4)],
         advice={"title": "Keep indoor air clean",
                 "text": "Keep windows closed during the {worst_window} peak. Air out your home around "
                         "{best_window}. Use an air purifier if you have one.", "severity": 2}),
    Rule("A14", [("risk", "==", 1), ("intensity", "in", ["light", "none"])],
         advice={"title": "Fine for short trips",
                 "text": "Short time outside is fine. Sensitive people should avoid long waits next to busy "
                         "roads.", "severity": 1}, source=EPA),
    Rule("A15", [("risk", ">=", 2), ("intensity", "==", "none")],
         advice={"title": "Staying in is a good choice",
                 "text": "Indoor air is usually cleaner on smoggy days if windows stay closed during the "
                         "{worst_window} peak.", "severity": 1}),
    Rule("A13", [("worsening", "==", True)],
         advice={"title": "Air will get worse later",
                 "text": "It is {now_cat_name} now, but {max_cat_name} is expected around {worst_window}. "
                         "Do outdoor errands early.", "severity": 2}),
]


# ======================================================================= 2. working memory
def _window(df: pd.DataFrame, width=2, worst=False) -> pd.Series:
    """Cleanest (or dirtiest) block of `width` hours, daytime 07-21 for the cleanest one."""
    s = df.set_index("time")["pm25"]
    roll = s.rolling(width, min_periods=width).mean().dropna()
    if not worst:
        day = roll[(roll.index.hour >= 7 + width - 1) & (roll.index.hour <= 21)]
        roll = day if len(day) else roll
    t_end = roll.idxmax() if worst else roll.idxmin()
    t_start = t_end - pd.Timedelta(hours=width - 1)
    return pd.Series({"start": t_start, "end": t_end + pd.Timedelta(hours=1), "pm25": roll.loc[t_end]})


def extract_facts(forecast: pd.DataFrame, profile: dict) -> dict:
    nxt = forecast[forecast.horizon <= 24]
    conditions = set(profile.get("conditions", []))
    age = profile.get("age_group", "adult")
    activity = profile.get("activity", "walk")
    best, worst = _window(nxt), _window(nxt, width=3, worst=True)
    max_cat = int(max(category_index(v) for v in nxt.pm25))
    now_cat = category_index(float(nxt.iloc[0].pm25))
    best_cat = category_index(float(best.pm25))
    fmt = lambda w: f"{w.start:%a %H:%M}–{w.end:%H:%M}"
    return {
        # profile facts
        "age_group": age, "activity": activity, "intensity": INTENSITY.get(activity, "moderate"),
        "asthma": "asthma" in conditions, "heart": "heart" in conditions, "pregnant": "pregnant" in conditions,
        # EPA sensitive groups: children, older adults, people with heart or lung disease, pregnant people
        "sensitive": age in ("child", "senior") or bool(conditions),
        # forecast facts
        "now_cat": now_cat, "max_cat_24h": max_cat, "best_cat": best_cat,
        "unhealthy_hours": int((nxt.pm25 >= 55.5).sum()),
        "best_window": fmt(best), "worst_window": fmt(worst),
        "best_cat_name": CATEGORIES[best_cat], "now_cat_name": CATEGORIES[now_cat],
        "max_cat_name": CATEGORIES[max_cat],
    }


# ======================================================================= 3. inference engine
class ForwardChainer:
    def __init__(self, rules: list[Rule]):
        self.rules = rules

    def run(self, facts: dict):
        wm = dict(facts)
        fired, derived_by, advice, trace = set(), {}, [], []
        changed = True
        while changed:                      # repeat until no rule adds anything new
            changed = False
            for rule in self.rules:
                if rule.id in fired:
                    continue
                # a value that names another fact (e.g. R11) is compared with that fact's value
                conds = [(f, op, wm.get(v, v) if isinstance(v, str) and v in wm else v)
                         for f, op, v in rule.conditions]
                if not all(_test(wm.get(f), op, v) for f, op, v in conds):
                    continue
                fired.add(rule.id)
                changed = True
                trace.append(rule.id)
                # which earlier rules produced the facts this rule used -> explanation chain
                chain = sorted({derived_by[f] for f, _, _ in rule.conditions if f in derived_by},
                               key=lambda r: trace.index(r)) + [rule.id]
                for f, v in rule.then.items():
                    wm[f] = v
                    derived_by[f] = rule.id
                if rule.advice:
                    a = rule.advice
                    advice.append({
                        "title": a["title"],
                        "advice": a["text"].format(**wm),
                        "severity": a["severity"],
                        "rule": " → ".join(chain) + "   |   " + rule.text(),
                        "rule_ids": chain,
                    })
        return wm, advice, trace


ENGINE = ForwardChainer(RULES)


def advise(forecast: pd.DataFrame, profile: dict) -> list[dict]:
    """Main entry point for the dashboard."""
    facts = extract_facts(forecast, profile)
    wm, advice, _ = ENGINE.run(facts)
    for a in advice:
        a["risk"] = RISK[wm.get("risk", 0)]
    return sorted(advice, key=lambda a: -a["severity"])


def explain(forecast: pd.DataFrame, profile: dict) -> str:
    """Full reasoning trace - useful for the report and the demo."""
    facts = extract_facts(forecast, profile)
    wm, advice, trace = ENGINE.run(facts)
    lines = ["FACTS:"] + [f"  {k} = {v}" for k, v in facts.items() if not k.endswith("_name")]
    lines += ["", "RULES FIRED (in order): " + ", ".join(trace),
              f"DERIVED: risk = {RISK[wm['risk']]}" if "risk" in wm else "", "", "ADVICE:"]
    lines += [f"  [{a['severity']}] {a['title']}: {a['advice']}\n      because {a['rule']}" for a in advice]
    return "\n".join(lines)


if __name__ == "__main__":
    print("KNOWLEDGE BASE")
    for r in RULES:
        print(" ", r.text())
    from src.forecast import get_forecast
    fc = get_forecast(mode="replay")
    print("\nEXAMPLE: child with asthma, playing outside\n")
    print(explain(fc, {"age_group": "child", "conditions": ["asthma"], "activity": "outdoor_kids"}))
