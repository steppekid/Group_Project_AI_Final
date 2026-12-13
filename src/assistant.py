"""BishkekAir assistant - natural-language Q&A about the forecast (English, Russian, Kyrgyz).

Two engines:
  1. LLM (generative AI): OpenAI or Google Gemini, used when an API key is set as an environment
     variable. The model only gets the forecast and the advisor's output as context and must
     answer from them (grounding), with fixed safety rules.
  2. Offline fallback: a small rule-based language-understanding engine (keyword intents +
     time expressions in three languages) that answers from the forecast table. It keeps the
     demo working with no internet and no key.

Set ONE of these before `streamlit run app.py` (never put keys in the code):
    Windows:   set OPENAI_API_KEY=sk-...          macOS/Linux:  export OPENAI_API_KEY=sk-...
    or         set GEMINI_API_KEY=...
Optional:  BISHKEKAIR_LLM_MODEL  to change the model name.
"""
from __future__ import annotations

import os
import re

import pandas as pd
import requests

from src.aqi import CATEGORIES, category_index, pm25_to_aqi

SYSTEM_PROMPT = """You are BishkekAir, an air-quality assistant for residents of Bishkek, Kyrgyzstan.
Rules:
1. Answer ONLY from the forecast and health advice provided below. Never invent numbers.
2. Answer in the same language as the question (English, Russian or Kyrgyz).
3. Be short: 2-5 sentences. Give concrete times (e.g. "Saturday 14:00-16:00") and AQI categories.
4. Mention uncertainty when the forecast range is wide.
5. You do not give medical diagnoses. For symptoms such as chest pain or breathing problems, tell the
   person to contact a doctor or call 103 in an emergency.
6. If the question is not about air quality, health precautions or the forecast, say politely that you
   can only help with Bishkek air quality.
"""


# ======================================================================= LLM engine
def _llm(question: str, context: str) -> str | None:
    if os.getenv("OPENAI_API_KEY"):
        r = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            json={"model": os.getenv("BISHKEKAIR_LLM_MODEL", "gpt-4o-mini"), "temperature": 0.2,
                  "messages": [{"role": "system", "content": SYSTEM_PROMPT + "\n" + context},
                               {"role": "user", "content": question}]},
            timeout=30)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    if os.getenv("GEMINI_API_KEY"):
        model = os.getenv("BISHKEKAIR_LLM_MODEL", "gemini-2.0-flash")
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            params={"key": os.environ["GEMINI_API_KEY"]},
            json={"system_instruction": {"parts": [{"text": SYSTEM_PROMPT + "\n" + context}]},
                  "contents": [{"role": "user", "parts": [{"text": question}]}],
                  "generationConfig": {"temperature": 0.2}},
            timeout=30)
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    return None


def _context(forecast_text: str, advice: list[dict]) -> str:
    adv = "\n".join(f"- {a['title']}: {a['advice']}" for a in advice) or "- (no advice available)"
    return f"FORECAST:\n{forecast_text}\n\nHEALTH ADVICE FROM THE RULE-BASED ADVISOR:\n{adv}"


# ======================================================================= offline engine
CAT_NAMES = {
    "en": CATEGORIES,
    "ru": ["Хорошо", "Умеренно", "Вредно для чувствительных групп", "Вредно", "Очень вредно", "Опасно"],
    "ky": ["Жакшы", "Орточо", "Сезгич топтор үчүн зыяндуу", "Зыяндуу", "Абдан зыяндуу", "Коркунучтуу"],
}
DAYS = {"en": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        "ru": ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"],
        "ky": ["Дш", "Шш", "Шр", "Бш", "Жм", "Иш", "Жк"]}
T = {  # answer templates
    "window": {"en": "{when}: PM2.5 around {mean} µg/m³, up to {peak} (AQI {aqi}, {cat}).",
               "ru": "{when}: PM2.5 около {mean} мкг/м³, до {peak} (AQI {aqi}, {cat}).",
               "ky": "{when}: PM2.5 болжол менен {mean} мкг/м³, {peak} чейин (AQI {aqi}, {cat})."},
    "ok": {"en": "That is fine for your plans.", "ru": "Для ваших планов это нормально.",
           "ky": "Пландарыңыз үчүн бул жакшы."},
    "caution": {"en": "Keep it short and avoid heavy exertion, especially for children, older people and anyone with asthma or heart disease.",
                "ru": "Сократите время на улице и избегайте нагрузок, особенно детям, пожилым и людям с астмой или болезнями сердца.",
                "ky": "Сыртта азыраак болуңуз жана оор жүктөмдөн качыңыз, айрыкча балдар, карылар жана астмасы же жүрөк оорусу барлар."},
    "avoid": {"en": "I would not recommend it: stay indoors if you can.",
              "ru": "Не рекомендую: по возможности оставайтесь дома.",
              "ky": "Сунуштабайм: мүмкүн болсо үйдө болуңуз."},
    "best": {"en": "The cleanest time is {best} (AQI {aqi}, {cat}).",
             "ru": "Самое чистое время: {best} (AQI {aqi}, {cat}).",
             "ky": "Эң таза убакыт: {best} (AQI {aqi}, {cat})."},
    "worst": {"en": "The worst time is {worst} (AQI {aqi}, {cat}).",
              "ru": "Хуже всего будет: {worst} (AQI {aqi}, {cat}).",
              "ky": "Эң начар убакыт: {worst} (AQI {aqi}, {cat})."},
    "mask": {"en": "On days at 'Unhealthy' or worse, a well-fitted N95/KN95 respirator helps; cloth and surgical masks give little protection.",
             "ru": "При уровне «Вредно» и выше помогает плотно прилегающий респиратор N95/KN95; тканевые и медицинские маски почти не защищают.",
             "ky": "«Зыяндуу» жана андан жогору деңгээлде N95/KN95 респиратору жардам берет; кездеме жана медициналык маскалар дээрлик коргобойт."},
    "window_air": {"en": "Keep windows closed during {worst} and air out the room around {best}.",
                   "ru": "Держите окна закрытыми в {worst} и проветривайте около {best}.",
                   "ky": "{worst} учурунда терезелерди жабык кармаңыз, бөлмөнү {best} желдетиңиз."},
    "symptoms": {"en": "I can't give medical advice. If you have chest pain or trouble breathing, contact a doctor or call 103.",
                 "ru": "Я не даю медицинских советов. При боли в груди или затруднённом дыхании обратитесь к врачу или звоните 103.",
                 "ky": "Мен медициналык кеңеш бере албайм. Көкүрөк ооруса же дем алуу кыйын болсо, дарыгерге кайрылыңыз же 103кө чалыңыз."},
    "offtopic": {"en": "I can only help with Bishkek air quality. Try: 'When is the best time to walk tomorrow?'",
                 "ru": "Я помогаю только с качеством воздуха в Бишкеке. Например: «Когда лучше погулять завтра?»",
                 "ky": "Мен Бишкектин аба сапаты боюнча гана жардам берем. Мисалы: «Эртең качан сейилдесе болот?»"},
    "now": {"en": "Right now", "ru": "Сейчас", "ky": "Азыр"},
    "next": {"en": "Next 24 hours", "ru": "Ближайшие 24 часа", "ky": "Кийинки 24 саат"},
}
KW = {  # intent keywords (lower-case stems)
    "activity": ["run", "jog", "walk", "sport", "exercise", "bike", "outside", "outdoor", "play", "child", "kid",
                 "бег", "бегать", "гуля", "прогул", "спорт", "трениров", "на улиц", "ребен", "дет",
                 "чурка", "сейилд", "басып", "сыртка", "бала", "ойно"],
    "best": ["best", "when", "cleanest", "лучше", "когда", "чище", "качан", "эң таза", "жакшы убакыт"],
    "worst": ["worst", "peak", "хуже", "пик", "эң начар"],
    "mask": ["mask", "respirator", "маск", "респиратор"],
    "window_air": ["window", "ventilat", "air out", "purifier", "окн", "провет", "очистит", "терезе", "желдет"],
    "symptoms": ["pain", "cough", "breath", "doctor", "symptom", "sick", "боль", "кашл", "дыш", "врач", "симптом",
                 "оору", "жөтөл", "дем ал", "дарыгер"],
    "now": ["now", "current", "today", "сейчас", "сегодня", "азыр", "бүгүн"],
    "air": ["air", "aqi", "pm", "smog", "pollut", "воздух", "смог", "загрязн", "аба", "түтүн", "булган"],
}
PARTS = {  # (start hour, end hour) of day parts, checked in this order
    "morning": ((6, 11), ["morning", "утр", "эртең менен", "эрте менен"]),
    "afternoon": ((12, 17), ["afternoon", "днём", "днем", "после обеда", "түштөн кийин", "күндүз"]),
    "evening": ((18, 22), ["evening", "вечер", "кечинде", "кечкурун"]),
    "night": ((23, 5), ["night", "ноч", "түн"]),
}


def _lang(q: str) -> str:
    if re.search(r"[өүңҢӨҮ]", q) or re.search(r"\b(эртең|бүгүн|качан|аба|болот|барсам)\b", q.lower()):
        return "ky"
    return "ru" if re.search(r"[а-яА-ЯёЁ]", q) else "en"


def _has(q, key):
    return any(k in q for k in KW[key])


def _fmt(t, lang):
    return f"{DAYS[lang][t.dayofweek]} {t:%H:%M}"


def _range(t0, t1, lang):
    if t1.normalize() == t0.normalize() or (t1.hour == 0 and t1 - t0 <= pd.Timedelta(hours=24)):
        return f"{_fmt(t0, lang)}–{t1:%H:%M}"
    return f"{_fmt(t0, lang)} – {_fmt(t1, lang)}"


def _select(fc: pd.DataFrame, q: str) -> tuple[pd.DataFrame, str | None]:
    """Pick forecast hours that match the time expression in the question."""
    start = fc.time.iloc[0]
    df = fc[fc.horizon <= 24]
    day = None
    q2 = q.replace("эртең менен", "MORNING_KY").replace("эрте менен", "MORNING_KY")
    if any(w in q2 for w in ["tomorrow", "завтра", "эртең"]):
        day = (start + pd.Timedelta(days=1)).normalize()
    elif any(w in q2 for w in ["day after", "послезавтра", "бүрсүгүнү"]):
        day = (start + pd.Timedelta(days=2)).normalize()
    elif any(w in q2 for w in ["today", "сегодня", "бүгүн", "tonight"]):
        day = start.normalize()
    if day is not None:
        df = fc[fc.time.dt.normalize() == day]
    part = None
    for name, ((h0, h1), words) in PARTS.items():
        if any(w in q2 for w in words) or (name == "morning" and "MORNING_KY" in q2):
            base = df if day is not None else fc
            hrs = base.time.dt.hour
            mask = (hrs >= h0) & (hrs <= h1) if h0 < h1 else (hrs >= h0) | (hrs <= h1)
            sub = base[mask]
            if day is None:  # first occurrence of that part of day
                sub = sub[sub.time.dt.normalize() == sub.time.dt.normalize().iloc[0]] if len(sub) else sub
            df, part = sub, name
            break
    return (df if len(df) else fc[fc.horizon <= 24]), part


def _offline(question: str, fc: pd.DataFrame | None, advice: list[dict]) -> str:
    q = question.lower().strip()
    lang = _lang(question)
    if fc is None or fc.empty:
        return T["offtopic"][lang]
    if _has(q, "symptoms"):
        return T["symptoms"][lang]
    known = any(_has(q, k) for k in KW) or any(w in q for _, (_, ws) in PARTS.items() for w in ws) \
        or any(w in q for w in ["tomorrow", "завтра", "эртең"])
    if not known:
        return T["offtopic"][lang]

    sel, part = _select(fc, q)
    mean, peak = sel.pm25.mean(), sel.pm25.max()
    cat_i = category_index(peak)
    when = T["now"][lang] if (_has(q, "now") and part is None and len(sel) == len(fc[fc.horizon <= 24])) \
        else _range(sel.time.iloc[0], sel.time.iloc[-1] + pd.Timedelta(hours=1), lang)
    if when == T["now"][lang]:
        row = fc.iloc[0]
        mean, peak, cat_i = row.pm25, row.pm25, category_index(row.pm25)
    out = [T["window"][lang].format(when=when, mean=round(mean), peak=round(peak), aqi=pm25_to_aqi(peak),
                                    cat=CAT_NAMES[lang][cat_i])]

    day24 = fc[fc.horizon <= 24]
    daytime = day24[(day24.time.dt.hour >= 7) & (day24.time.dt.hour <= 21)]
    pool = sel if len(sel) >= 3 and part is not None else (daytime if len(daytime) else day24)
    b = pool.loc[pool.pm25.idxmin()]
    w = day24.loc[day24.pm25.idxmax()]
    best_txt = _fmt(b.time, lang)
    worst_txt = _fmt(w.time, lang)

    if _has(q, "activity"):
        out.append(T["ok"][lang] if cat_i <= 1 else T["caution"][lang] if cat_i <= 3 else T["avoid"][lang])
    if _has(q, "best") or (_has(q, "activity") and cat_i >= 2):
        out.append(T["best"][lang].format(best=best_txt, aqi=pm25_to_aqi(b.pm25),
                                          cat=CAT_NAMES[lang][category_index(b.pm25)]))
    if _has(q, "worst"):
        out.append(T["worst"][lang].format(worst=worst_txt, aqi=pm25_to_aqi(w.pm25),
                                           cat=CAT_NAMES[lang][category_index(w.pm25)]))
    if _has(q, "mask"):
        out.append(T["mask"][lang])
    if _has(q, "window_air"):
        out.append(T["window_air"][lang].format(worst=worst_txt, best=best_txt))
    return " ".join(out)


# ======================================================================= entry point
def answer(question: str, forecast_text: str, advice: list[dict], forecast: pd.DataFrame | None = None) -> str:
    """Called by the dashboard. Uses the LLM when a key is set, otherwise the offline engine."""
    try:
        reply = _llm(question, _context(forecast_text, advice))
        if reply:
            return reply
    except Exception:  # noqa: BLE001  - any API problem -> offline answer
        pass
    return _offline(question, forecast, advice)


def engine_name() -> str:
    if os.getenv("OPENAI_API_KEY"):
        return f"OpenAI ({os.getenv('BISHKEKAIR_LLM_MODEL', 'gpt-4o-mini')})"
    if os.getenv("GEMINI_API_KEY"):
        return f"Google Gemini ({os.getenv('BISHKEKAIR_LLM_MODEL', 'gemini-2.0-flash')})"
    return "offline rule-based engine (no API key set)"
