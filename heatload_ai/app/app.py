import math

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
from pathlib import Path
import xgboost as xgb
import time

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "xgboost.json"
FEATURES = [f"X{i}" for i in range(1, 9)]

@st.cache_resource(show_spinner=False)
def load_heating_model():
    """Загружает native Booster, не используя sklearn-wrapper XGBRegressor."""
    booster = xgb.Booster()
    booster.load_model(str(MODEL_PATH))
    model_features = booster.feature_names
    if model_features is not None and list(model_features) != FEATURES:
        raise ValueError(f"Порядок признаков модели не совпадает: {list(model_features)}")
    if model_features is None:
        raise ValueError("В файле модели не найдены имена признаков X1–X8.")
    return booster

ORIENTATION_LABELS = {
    2: "Север (код 2)",
    3: "Восток (код 3)",
    4: "Юг (код 4)",
    5: "Запад (код 5)",
}
DISTRIBUTION_LABELS = {
    0: "Нет остекления / равномерно 0% (код 0)",
    1: "Равномерно по 25% на каждую сторону (код 1)",
    2: "Север 55%, остальные по 15% (код 2)",
    3: "Восток 55%, остальные по 15% (код 3)",
    4: "Юг 55%, остальные по 15% (код 4)",
    5: "Запад 55%, остальные по 15% (код 5)",
}
GEOMETRY_DESCRIPTIONS = {
    "Геометрия 1": "Наиболее компактная форма, высота 7.0 м",
    "Геометрия 2": "Компактная форма, высота 7.0 м",
    "Геометрия 3": "Компактная форма, высота 7.0 м",
    "Геометрия 4": "Средняя компактность, высота 7.0 м",
    "Геометрия 5": "Средняя компактность, высота 7.0 м",
    "Геометрия 6": "Менее компактная, высота 7.0 м",
    "Геометрия 7": "Менее компактная (низкая), высота 3.5 м",
    "Геометрия 8": "Умеренно вытянутая, высота 3.5 м",
    "Геометрия 9": "Вытянутая, высота 3.5 м",
    "Геометрия 10": "Вытянутая, высота 3.5 м",
    "Геометрия 11": "Сильно вытянутая, высота 3.5 м",
    "Геометрия 12": "Наиболее вытянутая, высота 3.5 м",
}
FEATURE_META = {
    "X1": ("Относительная компактность", "безразм.", "Насколько компактна форма здания (чем выше, тем компактнее)."),
    "X2": ("Площадь ограждающих поверхностей", "м²", "Суммарная площадь наружных поверхностей здания."),
    "X3": ("Площадь стен", "м²", "Площадь наружных стен."),
    "X4": ("Площадь крыши", "м²", "Площадь крыши (в этом датасете равна площади пола)."),
    "X5": ("Общая высота", "м", "Высота здания: 3.5 м или 7.0 м."),
    "X6": ("Ориентация", "код категории", "Категориальный код ориентации из датасета (2–5)."),
    "X7": ("Доля остекления", "доля 0–1", "Отношение площади остекления к площади пола (в этом датасете площадь пола равна X4)."),
    "X8": ("Распределение остекления", "код категории", "Категориальный код распределения окон по сторонам (0–5)."),
}

# SVG is rendered through components.html (its own iframe), so the drawing
# styles are self-contained here instead of relying on the main app stylesheet.
DRAWING_CSS = """
<style>
:root { --font-body: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif; }
html, body { margin:0; padding:0; background:transparent; font-family:var(--font-body); color:#252B29; }
.surface.technical-preview { background:#FFFFFF !important; border:1px solid #D9DED9 !important; border-radius:17px; }
.metric-label { color:#7A837C; font-size:11px; text-transform:uppercase; letter-spacing:.12em; font-weight:700; }
.drawing-heading { display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:8px; }
.drawing-note { color:#7B8580; font-size:10px; letter-spacing:.12em; font-weight:600; }
.architectural-svg { display:block; overflow:visible; }
.architectural-svg .building-outline { fill:#F7F8F5; stroke:#334E48; stroke-width:2; vector-effect:non-scaling-stroke; transition:x .38s ease, y .38s ease, width .38s ease, height .38s ease; }
.architectural-svg .edge-line { stroke:#334E48; stroke-width:2.2; fill:none; vector-effect:non-scaling-stroke; }
.architectural-svg .ground-line { stroke:#9AA69F; stroke-width:1; vector-effect:non-scaling-stroke; }
.architectural-svg .drawing-window { fill:#DCE8E4; stroke:#334E48; stroke-width:1.6; vector-effect:non-scaling-stroke; animation:paneIn .38s ease both; }
@keyframes paneIn { from { opacity:0; } to { opacity:1; } }
.architectural-svg .dimension-line { stroke:#68766E; stroke-width:1; fill:none; vector-effect:non-scaling-stroke; }
.architectural-svg .dimension-tick { stroke:#68766E; stroke-width:1; vector-effect:non-scaling-stroke; }
.architectural-svg .dimension-text { fill:#59665F; font-size:11px; font-family:var(--font-body); }
.architectural-svg .view-caption { fill:#59665F; font-size:10px; font-family:var(--font-body); letter-spacing:.09em; font-weight:600; }
.drawing-meta { display:flex; flex-wrap:wrap; gap:8px; margin-top:4px; }
.drawing-meta span { font-family:var(--font-body); padding:5px 9px; border:1px solid #E1E6E1; background:#F8FAF8; color:#52645B; font-size:11px; white-space:normal; overflow-wrap:anywhere; max-width:100%; }
.small-projection .architectural-svg { margin-top:8px; }
.small-muted { font-family:var(--font-body); font-size:12px; color:#89918A; line-height:1.5; white-space:normal; overflow-wrap:anywhere; }
@media (max-width:700px) { .drawing-meta { gap:5px; } .drawing-meta span { font-size:10px; padding:4px 7px; } }
</style>
"""

def orientation_name(code):
    return ORIENTATION_LABELS.get(int(code), f"Код {int(code)}")

def distribution_name(code):
    return DISTRIBUTION_LABELS.get(int(code), f"Код {int(code)}")

def geometry_name(name):
    desc = GEOMETRY_DESCRIPTIONS.get(name, "")
    return f"{name} — {desc}" if desc else name

def building_dimensions(roof_area, wall_area, height_m):
    """Габариты здания в метрах, вычисленные из X3, X4 и X5 датасета.

    Для прямоугольного плана X4 = L·W (площадь крыши/пола),
    а X3 = 2(L+W)·H (площадь стен). Отсюда L+W = X3/(2H) и L,W — корни
    уравнения t² − (L+W)t + X4 = 0. У части синтетических конфигураций
    X3 и X4 несовместимы с прямоугольником: тогда план принимается
    квадратным с точной площадью X4, и это помечается отдельно.
    """
    h = max(float(height_m), 0.1)
    area = max(float(roof_area), 0.1)
    sum_sides = float(wall_area) / (2 * h)
    if sum_sides < 2 * math.sqrt(area) - 1e-6:
        side = math.sqrt(area)
        return side, side, h, True
    root = math.sqrt(max(0.0, sum_sides * sum_sides - 4 * area))
    return (sum_sides + root) / 2, (sum_sides - root) / 2, h, False

def fmt_m(value):
    return f"{float(value):.1f}".replace(".", ",")

def svg_tween(prev, key, current, attrs, dur=".38s"):
    """Плавный переход от прошлого кадра к новому.

    components.html пересоздаёт iframe при каждом rerun, поэтому обычные CSS
    transition здесь не срабатывают. SMIL-анимация стартует при загрузке
    нового кадра и чтёт сохранённые в session_state прошлые координаты.
    """
    if not prev or key not in prev:
        return ""
    old = prev[key]
    parts = []
    for attr in attrs:
        if attr not in old or attr not in current:
            continue
        try:
            a, b = float(old[attr]), float(current[attr])
        except (TypeError, ValueError):
            continue
        if abs(a - b) < 0.05:
            continue
        parts.append(
            f'<animate attributeName="{attr}" from="{a:.1f}" to="{b:.1f}" '
            f'dur="{dur}" fill="freeze" calcMode="spline" '
            'keyTimes="0;1" keySplines=".2 .75 .25 1"/>'
        )
    return "".join(parts)

def animated_rect(prev, key, x, y, w, h, css_class="building-outline"):
    current = {"x": x, "y": y, "width": w, "height": h}
    anim = svg_tween(prev, key, current, ("x", "y", "width", "height"))
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'class="{css_class}">{anim}</rect>'
    )

def animated_line(prev, key, x1, y1, x2, y2, css_class):
    current = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    anim = svg_tween(prev, key, current, ("x1", "y1", "x2", "y2"))
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'class="{css_class}">{anim}</line>'
    )

def format_feature_value(key, value):
    if key == "X6":
        return orientation_name(value)
    if key == "X8":
        return distribution_name(value)
    if key == "X7":
        return f"{float(value):.2f}".replace(".", ",")
    if key in ("X1",):
        return f"{float(value):.2f}".replace(".", ",")
    if key in ("X2", "X3", "X5"):
        v = float(value)
        return (f"{v:.1f}" if v % 1 else f"{int(v)}").replace(".", ",")
    if key in ("X4",):
        v = float(value)
        return (f"{v:.2f}" if v % 1 else f"{int(v)}").replace(".", ",")
    return value

def display_config_df(df):
    out = df.copy()
    rename = {}
    for k in FEATURES:
        label, unit, _ = FEATURE_META[k]
        rename[k] = f"{k} — {label} ({unit})"
    for k in FEATURES:
        if k in out.columns:
            if k in ("X6", "X8"):
                out[rename[k]] = out[k].map(lambda v, key=k: format_feature_value(key, v))
            else:
                # errors="ignore" удалён в pandas 3: пробуем привести к числу,
                # а если ячейки строковые — оставляем исходные значения.
                converted = pd.to_numeric(out[k], errors="coerce")
                if converted.notna().equals(out[k].notna()):
                    out[rename[k]] = converted
                else:
                    out[rename[k]] = out[k]
    cols = [c for c in ["Ранг", "Геометрия"] if c in out.columns] + [rename[k] for k in FEATURES if k in out.columns]
    extra = [c for c in out.columns if c not in cols and c not in FEATURES]
    # avoid duplicates while preserving order
    seen = set()
    ordered = []
    for c in cols + extra:
        if c not in seen:
            ordered.append(c); seen.add(c)
    return out[ordered]

def vertical_config_df(building):
    rows = []
    if "Геометрия" in building:
        desc = GEOMETRY_DESCRIPTIONS.get(building["Геометрия"], "")
        rows.append({"Параметр": "Геометрия", "Значение": building["Геометрия"], "Описание / единица": desc or "Выбранная геометрия из 12 вариантов датасета"})
    for k in FEATURES:
        label, unit, desc = FEATURE_META[k]
        rows.append({
            "Параметр": f"{k} — {label}",
            "Значение": format_feature_value(k, building[k]),
            "Описание / единица": f"{desc} Единица: {unit}.",
        })
    return pd.DataFrame(rows)

GEOMETRIES = [
    {"name":"Геометрия 1", "X1":0.98,"X2":514.5,"X3":294.0,"X4":110.25,"X5":7.0},
    {"name":"Геометрия 2", "X1":0.90,"X2":563.5,"X3":318.5,"X4":122.5,"X5":7.0},
    {"name":"Геометрия 3", "X1":0.86,"X2":588.0,"X3":294.0,"X4":147.0,"X5":7.0},
    {"name":"Геометрия 4", "X1":0.82,"X2":612.5,"X3":318.5,"X4":147.0,"X5":7.0},
    {"name":"Геометрия 5", "X1":0.79,"X2":637.0,"X3":343.0,"X4":147.0,"X5":7.0},
    {"name":"Геометрия 6", "X1":0.76,"X2":661.5,"X3":416.5,"X4":122.5,"X5":7.0},
    {"name":"Геометрия 7", "X1":0.74,"X2":686.0,"X3":245.0,"X4":220.5,"X5":3.5},
    {"name":"Геометрия 8", "X1":0.71,"X2":710.5,"X3":269.5,"X4":220.5,"X5":3.5},
    {"name":"Геометрия 9", "X1":0.69,"X2":735.0,"X3":294.0,"X4":220.5,"X5":3.5},
    {"name":"Геометрия 10", "X1":0.66,"X2":759.5,"X3":318.5,"X4":220.5,"X5":3.5},
    {"name":"Геометрия 11", "X1":0.64,"X2":784.0,"X3":343.0,"X4":220.5,"X5":3.5},
    {"name":"Геометрия 12", "X1":0.62,"X2":808.5,"X3":367.5,"X4":220.5,"X5":3.5},
]

st.set_page_config(
    page_title="HeatLoad AI",
    page_icon="⌂",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Visual system ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  --paper: #F7F6F2;
  --surface: #FFFFFF;
  --ink: #252B29;
  --muted: #737B75;
  --line: #E5E7E1;
  --accent: #52796F;
  --accent-dark: #365D53;
  --accent-soft: #E8F0EC;
  --warm: #C58B62;
  --font-body: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif;
  --font-display: 'Manrope', 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif;
}
html, body, [class*="css"] {
  font-family: var(--font-body);
  color: var(--ink);
}
.stApp { background: var(--paper); }

/* После скрытия кнопки Deploy нативная шапка Streamlit остаётся пустой —
   сворачиваем её в ноль. Кнопку раскрытия сайдбара оставляем плавающей. */
header[data-testid="stHeader"] {
  height: 0 !important;
  min-height: 0 !important;
  padding: 0 !important;
  margin: 0 !important;
  background: transparent !important;
  border: 0 !important;
  box-shadow: none !important;
  backdrop-filter: none !important;
  overflow: visible !important;
  z-index: 1000 !important;
}
header[data-testid="stHeader"] > div { height: 0 !important; padding: 0 !important; }
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
  position: fixed !important;
  top: 10px !important;
  left: 10px !important;
  z-index: 1001 !important;
}
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button {
  background: #FFFFFF !important;
  color: #365D53 !important;
  border: 1px solid #D8E1D9 !important;
  border-radius: 10px !important;
  box-shadow: 0 3px 12px rgba(37,43,41,.08) !important;
}
/* Hide only the legacy menu/decoration/footer, never the toolbar. */
#MainMenu, [data-testid="stDecoration"], footer {
  visibility: hidden !important;
  height: 0 !important;
}
/* Встроенная кнопка Deploy в шапке Streamlit — убираем её из вида. */
[data-testid="stAppDeployButton"], .stAppDeployButton {
  display: none !important;
  visibility: hidden !important;
}
.block-container { padding-top: .85rem !important; padding-bottom: 2.5rem; max-width: 1240px; }
[data-testid="stAppViewContainer"] .main .block-container { position:relative; z-index:1; }
[data-testid="stAppViewContainer"] .main { padding-top:0 !important; }
@keyframes pageEnter { from {opacity:0; transform:translateY(9px)} to {opacity:1; transform:translateY(0)} }
.main .block-container { animation:pageEnter .48s cubic-bezier(.2,.7,.25,1) both; }
h1, h2, h3, .display-title {
  font-family: var(--font-display) !important;
  letter-spacing: -0.045em !important;
  color: var(--ink) !important;
}
h1 { font-weight: 800 !important; font-size: clamp(2.2rem, 4vw, 3.25rem) !important; line-height: 1.08 !important; }
h2 { font-weight: 750 !important; font-size: 1.65rem !important; }
h3 { font-weight: 700 !important; font-size: 1.12rem !important; }
p, li, label, .stCaption { color: var(--muted); }
[data-testid="stSidebar"] {
  background: #F0F1EB;
  border-right: 1px solid #E1E5DD;
}
[data-testid="stSidebar"] > div:first-child { padding: 1.5rem 1.1rem; }
.brand {
  display:flex; align-items:center; gap:11px; margin: 0.3rem 0 2.3rem 0;
}
.brand-mark {
  width:48px; height:48px; border-radius:12px; background:var(--accent);
  display:flex; align-items:center; justify-content:center; color:white;
  font-family:var(--font-display); font-size:21px; font-weight:800;
}
.brand-name { font-family:var(--font-display); font-size:17px; font-weight:800; letter-spacing:-.04em; color:var(--ink); }
.brand-sub { font-size:10px; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); margin-top:1px; }
.nav-label { font-size:10px; text-transform:uppercase; letter-spacing:.15em; font-weight:700; color:#89918A; margin: 0 0 .65rem .5rem; }
div[role="radiogroup"] { gap: 5px; }
.nav-category { font-size:10px; text-transform:uppercase; letter-spacing:.16em; font-weight:800; color:#87928A; margin:1.15rem 0 .45rem .45rem; }
[data-testid="stSidebar"] [data-testid="stImage"] img { object-fit:contain; image-rendering:auto; filter:none !important; transition:transform .28s ease; }
[data-testid="stSidebar"] [data-testid="stImage"] img:hover { transform:scale(1.025); filter:none !important; }
div[role="radiogroup"] label {
  border-radius: 11px; padding: 10px 12px !important; transition: background .22s ease, transform .22s ease;
  color:#5F6962 !important; border:1px solid transparent;
}
div[role="radiogroup"] label:hover { background:#E5EAE3; transform:translateX(2px); }
div[role="radiogroup"] label:has(input:checked) {
  background:#FFFFFF; border-color:#E0E6DF; color:var(--accent-dark) !important;
  box-shadow:0 3px 12px rgba(37,43,41,.045);
}
div[role="radiogroup"] label p { font-weight:600; color:inherit !important; }
.sidebar-note {
  margin-top:2.5rem; padding:13px 14px; border-top:1px solid #DDE2DA;
  color:#7A837C; font-size:11px; line-height:1.55;
}
.eyebrow { color:var(--accent); text-transform:uppercase; letter-spacing:.16em; font-size:10px; font-weight:700; margin-bottom:12px; }
.lead { font-size:16px; line-height:1.7; max-width:720px; color:#6C756E; }
.rule { height:1px; background:var(--line); margin:1.6rem 0; }
.surface {
  background:var(--surface); border:1px solid var(--line); border-radius:17px;
  padding:22px 23px; transition: transform .42s cubic-bezier(.2,.75,.25,1), box-shadow .42s ease, border-color .42s ease;
}
.surface:hover { transform:translateY(-2px); box-shadow:0 10px 28px rgba(35,47,40,.055); border-color:#D7DFD7; }
.metric-label { color:#7A837C; font-size:11px; text-transform:uppercase; letter-spacing:.12em; font-weight:700; }
.metric-value { font-family:var(--font-display); font-size:29px; font-weight:800; letter-spacing:-.05em; color:var(--ink); margin-top:7px; }
.metric-foot { color:#8A928B; font-size:12px; margin-top:4px; }
.info-strip {
  border-left:3px solid var(--accent); background:#EDF3EF; padding:13px 16px;
  border-radius:0 10px 10px 0; font-family:var(--font-body); color:#52665C; font-size:13px; line-height:1.6;
}
.section-kicker { font-family:var(--font-display); color:var(--accent-dark); font-size:13px; font-weight:800; letter-spacing:.02em; }
.param-code { font-size:10px; color:#89918A; letter-spacing:.12em; text-transform:uppercase; font-weight:700; }
.param-title { font-family:var(--font-display); font-size:16px; color:var(--ink); font-weight:800; margin:4px 0 6px; }
.param-desc { font-size:13px; line-height:1.6; color:#737B75; }
.stButton > button,
.stFormSubmitButton > button,
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-secondary"] {
  border-radius:10px; border:1px solid #294F46; background:#365D53; color:#FFFFFF !important;
  -webkit-text-fill-color:#FFFFFF !important; padding:.62rem 1rem; font-weight:750;
  transition:background .35s ease, color .35s ease, border-color .35s ease, box-shadow .35s ease, transform .28s cubic-bezier(.2,.75,.25,1), filter .35s ease;
}
.stButton > button *, .stButton > button p, .stButton > button span, .stButton > button div,
.stFormSubmitButton > button *, .stFormSubmitButton > button p, .stFormSubmitButton > button span, .stFormSubmitButton > button div,
[data-testid="stBaseButton-primary"] *, [data-testid="stBaseButton-secondary"] * {
  color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; opacity:1 !important;
}
.stButton > button:hover, .stFormSubmitButton > button:hover,
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-secondary"]:hover {
  background:#2A564A; border-color:#23483F; transform:translateY(-2px); box-shadow:0 8px 20px rgba(35,72,63,.22); color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; filter:brightness(1.03);
}
.stButton > button:active, .stFormSubmitButton > button:active { transform:translateY(0px); box-shadow:0 3px 8px rgba(35,72,63,.18); transition-duration:.12s; }
.stButton > button:focus, .stButton > button:focus-visible,
.stFormSubmitButton > button:focus, .stFormSubmitButton > button:focus-visible {
  color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; box-shadow:0 0 0 3px rgba(82,121,111,.24); outline:none;
}
.stButton > button:disabled, .stFormSubmitButton > button:disabled { color:#F3F7F5 !important; -webkit-text-fill-color:#F3F7F5 !important; opacity:.72; }
.stTextInput input, .stNumberInput input, .stSelectbox [data-baseweb="select"] {
  border-radius:9px !important; background:white !important;
}
[data-testid="stForm"] { border:1px solid var(--line); border-radius:16px; padding:20px; background:white; }
div[data-testid="stAlert"] { border-radius:12px; }
.stDataFrame { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
.small-muted { font-family:var(--font-body); font-size:12px; color:#89918A; }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition:none !important; animation:none !important; }
}
/* Prediction control: cold idle glow, live warm calculation, subdued completed state.
   Selectors are html-prefixed with data-testid so text color wins over Streamlit's
   emotion CSS while the original visual design stays untouched. */
html body [data-testid="stElementContainer"].st-key-predict_btn button {
  border: 1px solid #8CCFE4 !important;
  background: linear-gradient(110deg,#DDF7FF,#BDEAF8 48%,#EAFBFF) !important;
  color: #183F4D !important; -webkit-text-fill-color:#183F4D !important;
  box-shadow: 0 0 10px rgba(89,199,232,.48), inset 0 0 14px rgba(255,255,255,.92) !important;
  animation: frostPulse 2.8s ease-in-out infinite;
}
html body [data-testid="stElementContainer"].st-key-predict_btn button:hover,
html body [data-testid="stElementContainer"].st-key-predict_btn button * {
  color: #183F4D !important; -webkit-text-fill-color:#183F4D !important;
}
html body [data-testid="stElementContainer"].st-key-predict_btn.calculating button {
  background: linear-gradient(110deg,#F7B36A,#E9782F,#FFD08C) !important;
  border-color:#E98A43 !important; color:#FFF8F2 !important; -webkit-text-fill-color:#FFF8F2 !important;
  box-shadow: 0 0 17px rgba(238,126,47,.78), inset 0 0 13px rgba(255,223,174,.7) !important;
  animation: emberFlow 1.05s linear infinite;
}
html body [data-testid="stElementContainer"].st-key-predict_btn.calculating button * { color:#FFF8F2 !important; -webkit-text-fill-color:#FFF8F2 !important; }
html body [data-testid="stElementContainer"].st-key-predict_btn.completed button {
  background: linear-gradient(110deg,#E7A15E,#D97A36) !important;
  border-color:#D17A3C !important; color:#FFF8F2 !important; -webkit-text-fill-color:#FFF8F2 !important;
  box-shadow: 0 0 8px rgba(224,126,54,.36), inset 0 0 8px rgba(255,218,176,.42) !important;
  animation: none;
}
html body [data-testid="stElementContainer"].st-key-predict_btn.completed button * { color:#FFF8F2 !important; -webkit-text-fill-color:#FFF8F2 !important; }
@keyframes frostPulse { 0%,100% {box-shadow:0 0 8px rgba(89,199,232,.35),inset 0 0 12px rgba(255,255,255,.9)} 50% {box-shadow:0 0 18px rgba(89,199,232,.72),inset 0 0 17px rgba(255,255,255,1)} }
@keyframes emberFlow { 0% {filter:hue-rotate(-8deg);box-shadow:0 0 10px rgba(238,126,47,.55)} 50% {filter:hue-rotate(8deg);box-shadow:0 0 22px rgba(255,159,67,.95)} 100% {filter:hue-rotate(-8deg);box-shadow:0 0 10px rgba(238,126,47,.55)} }

/* Restrained architectural drawing language for the live building preview. */
.technical-preview { border: 1px solid #D9DED9 !important; background: #FFFFFF !important; }
.drawing-heading { display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:8px; }
.drawing-note { color:#7B8580; font-size:10px; letter-spacing:.12em; font-weight:600; }
.architectural-svg { display:block; overflow:visible; }
.architectural-svg .building-outline { fill:#F7F8F5; stroke:#334E48; stroke-width:2; vector-effect:non-scaling-stroke; transition: x .38s ease, y .38s ease, width .38s ease, height .38s ease; }
.architectural-svg .edge-line { stroke:#334E48; stroke-width:2.2; fill:none; vector-effect:non-scaling-stroke; }
.architectural-svg .ground-line { stroke:#9AA69F; stroke-width:1; vector-effect:non-scaling-stroke; }
.architectural-svg .drawing-window { fill:#DCE8E4; stroke:#334E48; stroke-width:1.6; vector-effect:non-scaling-stroke; transition: x .38s ease, y .38s ease, width .38s ease, height .38s ease, fill .25s ease; }
.architectural-svg .dimension-line { stroke:#68766E; stroke-width:1; fill:none; vector-effect:non-scaling-stroke; }
.architectural-svg .dimension-tick { stroke:#68766E; stroke-width:1; vector-effect:non-scaling-stroke; }
.architectural-svg .dimension-text { fill:#59665F; font-size:11px; font-family:'DM Sans',sans-serif; }
.architectural-svg .view-caption { fill:#59665F; font-size:10px; font-family:'DM Sans',sans-serif; letter-spacing:.09em; font-weight:600; }
.drawing-meta { display:flex; flex-wrap:wrap; gap:8px; margin-top:4px; }
.drawing-meta span { font-family:var(--font-body); padding:5px 9px; border:1px solid #E1E6E1; background:#F8FAF8; color:#52645B; font-size:11px; white-space:normal; overflow-wrap:anywhere; max-width:100%; }
.small-projection .architectural-svg { margin-top:8px; }
@media (max-width: 700px) {
  .drawing-meta { gap:5px; }
  .drawing-meta span { font-size:10px; padding:4px 7px; }
}

</style>
""", unsafe_allow_html=True)

PARAMS = [
    ("X1", "Компактность здания", "Relative Compactness",
     "Показывает, насколько компактна форма здания. Чем выше значение, тем меньше наружной поверхности приходится на сопоставимый объём.", "0,62–0,98", "Безразмерная величина"),
    ("X2", "Площадь поверхности", "Surface Area",
     "Суммарная площадь наружных поверхностей здания. Через них происходит теплообмен с окружающей средой.", "514,5–808,5", "м²"),
    ("X3", "Площадь стен", "Wall Area",
     "Площадь наружных стен. Влияет на площадь ограждающих конструкций, через которые здание теряет или получает тепло.", "245–416,5", "м²"),
    ("X4", "Площадь крыши", "Roof Area",
     "Площадь кровли. Учитывается как часть наружной оболочки здания.", "110,25–220,5", "м²"),
    ("X5", "Высота здания", "Overall Height",
     "Высота здания в рассматриваемой модели. В наборе данных используются два основных уровня высоты.", "3,5 или 7", "м"),
    ("X6", "Ориентация здания", "Orientation",
     "Категориальный код ориентации здания. В датасете представлены четыре варианта, обозначенные числами 2–5.", "2, 3, 4 или 5", "Код категории"),
    ("X7", "Площадь остекления", "Glazing Area",
     "Доля остекления в наружной оболочке. Отражает, какая часть фасадной площади приходится на окна.", "0–0,40", "Доля"),
    ("X8", "Распределение остекления", "Glazing Area Distribution",
     "Код схемы распределения окон по фасадам. Это отдельный параметр: он описывает не количество, а расположение остекления.", "0–5", "Код категории"),
]

def page_header(kicker, title, lead):
    st.markdown(f'<div class="eyebrow">{kicker}</div><h1>{title}</h1><p class="lead">{lead}</p>', unsafe_allow_html=True)

def metric(label, value, foot):
    st.markdown(f'<div class="surface"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>', unsafe_allow_html=True)

def parameter_card(item):
    code, title, eng, desc, limits, unit = item
    st.markdown(f"""
    <div class="surface" style="height:100%">
      <div class="param-code">{code} · {eng}</div>
      <div class="param-title">{title}</div>
      <div class="param-desc">{desc}</div>
      <div style="height:13px"></div>
      <div class="small-muted">Диапазон в датасете: <b style="color:#52665C">{limits}</b> · {unit}</div>
    </div>""", unsafe_allow_html=True)

if "variants" not in st.session_state:
    st.session_state.variants = []
if "prediction" not in st.session_state:
    st.session_state.prediction = None
if "current_building" not in st.session_state:
    st.session_state.current_building = None
if "predict_state" not in st.session_state:
    st.session_state.predict_state = "idle"
if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Главная"

def navigate_to(page_name):
    # Callbacks run before widgets are instantiated on the rerun.
    st.session_state.nav_page = page_name
    if page_name in ["Создание конфигурации", "Предсказание нагрузки", "Сравнение вариантов", "Оптимизация"]:
        st.session_state.nav_functional = page_name
        st.session_state.nav_info = None
    else:
        st.session_state.nav_info = page_name
        st.session_state.nav_functional = None

def choose_functional_page():
    st.session_state.nav_page = st.session_state.nav_functional
    st.session_state.nav_info = None

def choose_info_page():
    st.session_state.nav_page = st.session_state.nav_info
    st.session_state.nav_functional = None

def navigate_to_prediction(building):
    st.session_state.current_building = dict(building)
    st.session_state.prediction = None
    st.session_state.predict_state = "idle"
    navigate_to("Предсказание нагрузки")

with st.sidebar:
    logo_path = BASE_DIR / "assets" / "heatload_logo.webp"
    logo_col, name_col = st.columns([1.25, 3], vertical_alignment="center")
    with logo_col:
        # Read bytes to avoid Streamlit rejecting UNC/network paths (e.g. \\wsl.localhost\...).
        st.image(logo_path.read_bytes(), width=104)
    with name_col:
        st.markdown('<div class="brand-name">HeatLoad AI</div><div class="brand-sub">Building analytics</div>', unsafe_allow_html=True)

    functional_pages = ["Создание конфигурации", "Предсказание нагрузки", "Сравнение вариантов", "Оптимизация"]
    info_pages = ["Главная", "Параметры здания", "Источники"]
    if "nav_functional" not in st.session_state:
        st.session_state.nav_functional = st.session_state.nav_page if st.session_state.nav_page in functional_pages else None
    if "nav_info" not in st.session_state:
        st.session_state.nav_info = st.session_state.nav_page if st.session_state.nav_page in info_pages else "Главная"

    st.markdown('<div class="nav-category">Информационные</div>', unsafe_allow_html=True)
    st.radio(
        "Информационные страницы", info_pages,
        label_visibility="collapsed", key="nav_info", index=None,
        format_func=lambda x: {
            "Главная":"Главная",
            "Параметры здания":"Параметры здания",
            "Источники":"Источники и методология",
        }[x],
        on_change=choose_info_page,
    )
    st.markdown('<div class="nav-category">Функциональные</div>', unsafe_allow_html=True)
    st.radio(
        "Функциональные страницы", functional_pages,
        label_visibility="collapsed", key="nav_functional", index=None,
        format_func=lambda x: {
            "Создание конфигурации":"Создание конфигурации",
            "Предсказание нагрузки":"Предсказание нагрузки",
            "Сравнение вариантов":"Сравнение вариантов",
            "Оптимизация":"Оптимизация",
        }[x],
        on_change=choose_functional_page,
    )
    page = st.session_state.nav_page
    st.markdown('<div class="sidebar-note">Исследовательский прототип<br>Модель XGBoost · целевая переменная Y1</div>', unsafe_allow_html=True)

# ---------- Pages ----------
if page == "Главная":
    page_header("HEATLOAD AI · УМНЫЙ АНАЛИЗ ЗДАНИЙ", "Понимайте тепловую эффективность здания ещё на этапе проектирования",
                "HeatLoad AI помогает оценить, как форма здания, его размеры и остекление связаны с будущими затратами на отопление.")
    st.write("")
    st.markdown("""
    <div class="surface" style="padding:30px 32px">
      <div class="eyebrow">ЗАЧЕМ НУЖЕН HEATLOAD AI</div>
      <div style="font-family:'Manrope','DM Sans',Arial,sans-serif;font-weight:800;font-size:clamp(22px,3vw,34px);letter-spacing:-.045em;line-height:1.2;color:#252B29;max-width:820px">
        Хорошие решения об энергоэффективности начинаются не после строительства, а во время проектирования.
      </div>
      <p style="font-size:15px;line-height:1.75;color:#6C756E;max-width:790px;margin-top:15px">
        Даже небольшие изменения геометрии, высоты и площади окон могут влиять на то, сколько тепла потребуется зданию.
        Мы собираем эти характеристики в одном месте, чтобы сделать предварительную оценку понятнее и помочь сравнивать проектные варианты.
      </p>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    st.markdown("### Почему HeatLoad AI")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown('<div class="surface" style="height:100%"><div class="metric-label">ПОНЯТНЫЙ ПОДХОД</div><div class="param-title">Без сложных терминов</div><div class="param-desc">Работайте с характеристиками здания, а не с техническими кодами и обозначениями.</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="surface" style="height:100%"><div class="metric-label">СРАВНЕНИЕ</div><div class="param-title">Несколько вариантов рядом</div><div class="param-desc">Сохраняйте конфигурации и сопоставляйте их параметры в одном рабочем пространстве.</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="surface" style="height:100%"><div class="metric-label">НАУЧНАЯ ОСНОВА</div><div class="param-title">Модельный подход</div><div class="param-desc">В основе проекта — расчётные данные и методы машинного обучения. Подробнее — в разделе «Источники».</div></div>', unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([1.1, .9], gap="large")
    with left:
        st.markdown("### Как это работает")
        for n, title, desc in [
            ("01", "Опишите здание", "Укажите геометрию, высоту и характеристики окон."),
            ("02", "Сохраните варианты", "Создайте несколько конфигураций для сравнения."),
            ("03", "Получите оценку", "Модель XGBoost оценивает Heating Load (Y1) по восьми признакам."),
        ]:
            st.markdown(f'<div style="display:flex;gap:15px;padding:13px 0;border-bottom:1px solid #E5E7E1"><div style="font-family:&quot;Manrope&quot;,&quot;DM Sans&quot;,Arial,sans-serif;font-weight:800;font-size:12px;color:#52796F">{n}</div><div><div style="font-weight:700;color:#303833;font-size:14px">{title}</div><div class="small-muted">{desc}</div></div></div>', unsafe_allow_html=True)
    with right:
        st.markdown("### Для кого этот инструмент")
        st.markdown("""
        - Для архитекторов и проектировщиков, сравнивающих ранние концепции.
        - Для студентов и исследователей, изучающих энергоэффективность зданий.
        - Для тех, кому важно увидеть, какие параметры стоит учитывать при проектировании.
        """)
        st.markdown('<div class="info-strip">Доступен предварительный прогноз Y1 моделью XGBoost. Он применим только в рамках ограничений исходного синтетического набора данных.</div>', unsafe_allow_html=True)
    st.write("")
    st.caption("HeatLoad AI — исследовательский прототип. Он не заменяет инженерный теплотехнический расчёт и профессиональную оценку проекта.")

elif page == "Создание конфигурации":
    page_header("НОВАЯ КОНФИГУРАЦИЯ", "Соберите вариант здания", "Выберите одну из 12 геометрий набора данных. Параметры X1–X5 заполняются автоматически; X6–X8 задаются отдельно.")
    st.markdown('<div class="info-strip">Схема строится в реальных пропорциях: высота и габариты плана пересчитываются из X3–X5 в метрах. При высоте 3,5 → 7 м здание на рисунке становится ровно вдвое выше. Это ортогональная схема, а не архитектурный чертёж.</div>', unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([0.88, 1.12], gap="large")
    with left:
        st.markdown("#### Геометрическая конфигурация")
        geometry_names = [g["name"] for g in GEOMETRIES]
        selected_name = st.selectbox(
            "Тип геометрии из набора UCI",
            geometry_names,
            index=5,
            format_func=geometry_name,
            help="Все пять геометрических признаков (X1–X5) берутся из одной из 12 согласованных конфигураций исходного набора."
        )
        st.caption(GEOMETRY_DESCRIPTIONS.get(selected_name, ""))
        geometry = next(g for g in GEOMETRIES if g["name"] == selected_name)
        compact, surface, wall, roof, height = (geometry[k] for k in ("X1","X2","X3","X4","X5"))
        st.caption("Автоматически рассчитанные параметры геометрии")
        st.dataframe(pd.DataFrame([{"X1 · Компактность":compact,"X2 · Поверхность, м²":surface,"X3 · Стены, м²":wall,"X4 · Крыша, м²":roof,"X5 · Высота, м":height}]), use_container_width=True, hide_index=True)
        st.markdown("#### Остекление и ориентация")
        glazing = st.number_input(
            "Доля остекления (X7), доля от 0 до 1",
            min_value=0.0, max_value=1.0, value=0.20, step=0.05, format="%.2f",
            help="X7 — отношение площади остекления к площади пола (в датасете площадь пола равна X4). Значения 0.0, 0.1, 0.25, 0.4; можно ввести своё значение (вне диапазона датасета прогноз менее надёжен)."
        )
        orientation = int(st.number_input(
            "Ориентация здания (X6), код категории",
            min_value=2, max_value=5, value=2, step=1,
            help="X6 — категориальный код ориентации из UCI Energy Efficiency: 2=север, 3=восток, 4=юг, 5=запад."
        ))
        distribution = int(st.number_input(
            "Распределение остекления по сторонам (X8), код категории",
            min_value=0, max_value=5, value=1, step=1,
            help="X8 — код распределения остекления: 0 — нет/0%; 1 — равномерно по 25%; 2 — север 55%; 3 — восток 55%; 4 — юг 55%; 5 — запад 55% (остальные по 15%)."
        ))
        orientation_label = orientation_name(orientation)
        distribution_label = distribution_name(distribution)
        st.caption(f"X6: {orientation_label}")
        st.caption(f"X8: {distribution_label}")
        if glazing > 0.4:
            st.warning("X7 > 0.40 — вне диапазона обучающих данных (макс. 0.40). Прогноз может быть менее надёжным.")
        if float(glazing) == 0.0 and int(distribution) != 0:
            st.info("В датасете при X7=0 используется только X8=0 (нет остекления). Значение X8 будет учтено моделью как введено, но это комбинация вне обучающего распределения.")
        if float(glazing) > 0.0 and int(distribution) == 0:
            st.info("В датасете при X7>0 используются коды X8 = 1–5. Код 0 означает отсутствие остекления.")

    # Orthographic projections in a fixed metric scale: one pixel always means
    # the same number of metres, so 3.5 -> 7 m is exactly twice as tall.
    length_m, width_m, height_m, square_plan = building_dimensions(roof, wall, height)
    ELEV_SCALE = 10.0  # px per metre, elevations
    PLAN_SCALE = 5.0   # px per metre, top view (fits the longest 48 m plan)
    facade_w = length_m * ELEV_SCALE
    facade_h = height_m * ELEV_SCALE
    side_w = width_m * ELEV_SCALE
    plan_w = length_m * PLAN_SCALE
    plan_h = width_m * PLAN_SCALE
    base_y = 310
    front_x = (600 - facade_w) / 2
    front_y = base_y - facade_h
    dim_x = max(24, front_x - 18)

    # Window layout is a (row, column) grid sized to the real facade.
    # Panes never overlap: their size is limited by the free cell size, and the
    # other dimension is stretched to keep the requested glazing area if possible.
    layouts = {
        0: [],
        1: [(0, 0), (0, 1), (0, 2)],
        2: [(0, 0), (0, 1), (1, 0), (1, 1)],
        3: [(0, 0), (0, 1), (0, 2)],
        4: [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)],
        5: [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)],
    }
    chosen_layout = layouts[int(distribution)]
    # X7 is a fraction of floor area (X4), so glazing area = X7 * X4 in m².
    glass_area_m2 = max(0.0, min(0.4, float(glazing))) * float(roof)
    count = len(chosen_layout)
    margin_x = max(3, min(12, facade_w * 0.03))
    margin_y = max(2, min(12, facade_h * 0.12))
    gap_x = max(2, min(8, facade_w * 0.02))
    gap_y = max(2, min(8, facade_h * 0.08))
    rows = sorted({r for r, _ in chosen_layout})
    row_h = max(1.0, (facade_h - 2 * margin_y - (len(rows) - 1) * gap_y) / max(len(rows), 1))
    cell_widths = [
        (facade_w - 2 * margin_x - (sum(1 for rr, _ in chosen_layout if rr == r) - 1) * gap_x)
        / max(sum(1 for rr, _ in chosen_layout if rr == r), 1)
        for r in rows
    ]
    cell_w = max(1.0, min(cell_widths)) if cell_widths else 1.0
    pane_w = pane_h = 0.0
    front_windows = ""
    if count and glass_area_m2 > 0:
        area_px2 = glass_area_m2 * ELEV_SCALE ** 2
        target = (area_px2 / count) ** 0.5
        pane_h = min(target, row_h)
        pane_w = min(target, cell_w)
        if pane_h < target:
            pane_w = min(cell_w, area_px2 / (count * pane_h))
        if pane_w < target:
            pane_h = min(row_h, area_px2 / (count * pane_w))
        pane_w, pane_h = min(pane_w, cell_w), min(pane_h, row_h)
        for r, c in chosen_layout:
            peers = [cc for rr, cc in chosen_layout if rr == r]
            idx = peers.index(c)
            cell = (facade_w - 2 * margin_x - (len(peers) - 1) * gap_x) / len(peers)
            x = front_x + margin_x + idx * (cell + gap_x) + (cell - pane_w) / 2
            y = front_y + margin_y + rows.index(r) * (row_h + gap_y) + (row_h - pane_h) / 2
            front_windows += (
                f'<rect class="drawing-window" x="{x:.1f}" y="{y:.1f}" '
                f'width="{pane_w:.1f}" height="{pane_h:.1f}" '
                f'rx="0" fill="#DCE8E4" stroke="#334E48" stroke-width="1.7"/>'
            )
    shown_area_m2 = count * pane_w * pane_h / ELEV_SCALE ** 2
    glazing_note = (
        f" Показано {fmt_m(shown_area_m2)} м² из {fmt_m(glass_area_m2)} м² — остальное не помещается на фасаде."
        if count and shown_area_m2 < glass_area_m2 - 0.05 else ""
    )

    # Дверь убрана: при двух рядах окон она пересекалась с нижним рядом.
    rotation = [0, 90, 180, 270][orientation - 2]
    plan_note = (
        " Для этой конфигурации X3/X4 не описывают прямоугольник точно — план показан квадратом той же площади X4."
        if square_plan else ""
    )
    prev = st.session_state.get("drawing_prev", {})

    with right:
        st.markdown("#### Как выглядит конфигурация")
        components.html(DRAWING_CSS + f"""
        <div class="surface technical-preview" style="padding:17px 18px 12px">
          <div class="drawing-heading">
            <span class="metric-label">ФАСАД · ОРТОГОНАЛЬНАЯ ПРОЕКЦИЯ</span>
            <span class="drawing-note">МАСШТАБ · 1 м = 10 px</span>
          </div>
          <svg class="architectural-svg main-elevation" viewBox="0 200 600 180" width="100%" role="img" aria-label="Архитектурный фасад в метрическом масштабе">
            <defs>
              <pattern id="drawingGrid" width="10" height="10" patternUnits="userSpaceOnUse">
                <path d="M 10 0 L 0 0 0 10" fill="none" stroke="#E9EDE9" stroke-width=".55"/>
              </pattern>
            </defs>
            <rect x="1" y="201" width="598" height="178" fill="url(#drawingGrid)" opacity=".55"/>
            <line x1="42" y1="{base_y}" x2="558" y2="{base_y}" class="ground-line"/>
            {animated_rect(prev, "main_rect", front_x, front_y, facade_w, facade_h)}
            {animated_line(prev, "main_edge", front_x, front_y, front_x + facade_w, front_y, "edge-line")}
            {front_windows}
            {animated_line(prev, "main_hdim", dim_x, front_y, dim_x, base_y, "dimension-line")}
            {animated_line(prev, "main_htick", dim_x - 6, front_y, dim_x + 6, front_y, "dimension-tick")}
            <line x1="{dim_x-6:.1f}" y1="{base_y}" x2="{dim_x+6:.1f}" y2="{base_y}" class="dimension-tick"/>
            <text x="{dim_x-8:.1f}" y="{(front_y+base_y)/2:.1f}" class="dimension-text" text-anchor="middle" transform="rotate(-90 {dim_x-8:.1f} {(front_y+base_y)/2:.1f})">{svg_tween(prev, 'main_htext', {'x': dim_x - 8, 'y': (front_y + base_y) / 2}, ('x', 'y'))}{fmt_m(height_m)} м</text>
            {animated_line(prev, "main_wdim", front_x, base_y + 22, front_x + facade_w, base_y + 22, "dimension-line")}
            {animated_line(prev, "main_wtick_l", front_x, base_y + 16, front_x, base_y + 28, "dimension-tick")}
            {animated_line(prev, "main_wtick_r", front_x + facade_w, base_y + 16, front_x + facade_w, base_y + 28, "dimension-tick")}
            <text x="{front_x+facade_w/2:.1f}" y="{base_y+40}" class="dimension-text" text-anchor="middle">{svg_tween(prev, 'main_wtext', {'x': front_x + facade_w / 2}, ('x',))}{fmt_m(length_m)} м</text>
            <text x="300" y="372" class="view-caption" text-anchor="middle">ВИД СПЕРЕДИ</text>
          </svg>
          <div class="drawing-meta">
            <span>Габариты: {fmt_m(length_m)} × {fmt_m(width_m)} × {fmt_m(height_m)} м</span>
            <span>Площадь пола X4: {fmt_m(roof)} м²</span>
            <span>Остекление X7: {str(glazing).replace('.', ',')} → {fmt_m(glass_area_m2)} м²</span>
            <span>X6: {orientation_name(orientation)}</span>
            <span>X8: код {distribution}</span>
          </div>
          <div class="small-muted" style="margin-top:8px; line-height:1.5; white-space:normal; overflow-wrap:anywhere;">Ориентация: {orientation_name(orientation)}. {distribution_label}.{plan_note}{glazing_note}</div>
        </div>
        """, height=360, scrolling=False)

        st.write("")
        view1, view2 = st.columns(2, gap="medium")
        with view1:
            side_x = (270 - side_w) / 2
            side_top = 210 - facade_h
            side_panes = ""
            # Side projection uses its own local coordinates, never front-view coordinates.
            side_count = max(1, min(3, count // 2)) if count and glass_area_m2 > 0 else 0
            side_pw = min(side_w / (side_count + 1) * 0.7, pane_w) if side_count else 0.0
            side_ph = min(facade_h * 0.55, pane_h) if side_count else 0.0
            for idx in range(side_count):
                sx = side_x + (idx + 1) * side_w / (side_count + 1) - side_pw / 2
                sy = side_top + (facade_h - side_ph) / 2
                side_panes += f'<rect class="drawing-window" x="{sx:.1f}" y="{sy:.1f}" width="{side_pw:.1f}" height="{side_ph:.1f}" rx="0"/>'
            components.html(DRAWING_CSS + f"""
            <div class="surface technical-preview small-projection" style="padding:13px">
              <div class="metric-label">БОКОВОЙ ФАСАД · 1 м = 10 px</div>
              <svg class="architectural-svg" viewBox="0 120 270 140" width="100%" role="img" aria-label="Боковой фасад в метрическом масштабе">
                <line x1="14" y1="210" x2="256" y2="210" class="ground-line"/>
                {animated_rect(prev, "side_rect", side_x, side_top, side_w, facade_h)}
                {side_panes}
                {animated_line(prev, "side_edge", side_x, side_top, side_x + side_w, side_top, "edge-line")}
                <text x="135" y="248" class="view-caption" text-anchor="middle">{fmt_m(width_m)} м × {fmt_m(height_m)} м</text>
              </svg>
            </div>
            """, height=215, scrolling=False)
        with view2:
            plan_x = (270 - plan_w) / 2
            plan_y = 160 - plan_h / 2
            components.html(DRAWING_CSS + f"""
            <div class="surface technical-preview small-projection" style="padding:13px">
              <div class="metric-label">ПЛАН · 1 м = 5 px</div>
              <svg class="architectural-svg" viewBox="0 120 270 140" width="100%" role="img" aria-label="План здания в метрическом масштабе">
                {animated_rect(prev, "plan_rect", plan_x, plan_y, plan_w, plan_h)}
                <line x1="135" y1="128" x2="135" y2="152" class="dimension-line" transform="rotate({rotation} 135 160)"/>
                <path d="M135 122 L129 134 L141 134 Z" fill="#334E48" transform="rotate({rotation} 135 160)"/>
                <text x="135" y="232" class="dimension-text" text-anchor="middle">{fmt_m(length_m)} × {fmt_m(width_m)} м</text>
                <text x="135" y="248" class="view-caption" text-anchor="middle">ОРИЕНТАЦИЯ · {orientation_label.upper()}</text>
              </svg>
            </div>
            """, height=215, scrolling=False)

        # Координаты текущего кадра понадобятся следующему rerun как «from».
        st.session_state.drawing_prev = {
            "main_rect": {"x": front_x, "y": front_y, "width": facade_w, "height": facade_h},
            "main_edge": {"x1": front_x, "y1": front_y, "x2": front_x + facade_w, "y2": front_y},
            "main_hdim": {"x1": dim_x, "y1": front_y, "x2": dim_x, "y2": base_y},
            "main_htick": {"x1": dim_x - 6, "y1": front_y, "x2": dim_x + 6, "y2": front_y},
            "main_htext": {"x": dim_x - 8, "y": (front_y + base_y) / 2},
            "main_wdim": {"x1": front_x, "y1": base_y + 22, "x2": front_x + facade_w, "y2": base_y + 22},
            "main_wtick_l": {"x1": front_x, "y1": base_y + 16, "x2": front_x, "y2": base_y + 28},
            "main_wtick_r": {"x1": front_x + facade_w, "y1": base_y + 16, "x2": front_x + facade_w, "y2": base_y + 28},
            "main_wtext": {"x": front_x + facade_w / 2},
            "side_rect": {"x": side_x, "y": side_top, "width": side_w, "height": facade_h},
            "side_edge": {"x1": side_x, "y1": side_top, "x2": side_x + side_w, "y2": side_top},
            "plan_rect": {"x": plan_x, "y": plan_y, "width": plan_w, "height": plan_h},
        }
        st.caption("Габариты получены из X3 (площадь стен), X4 (площадь пола/крыши) и X5 (высота) в метрах; масштаб фиксирован для всех конфигураций. Это наглядная ортогональная схема, а не рабочий чертёж.")
    st.write("")
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    current = {"Геометрия": selected_name, "X1": float(compact), "X2": float(surface), "X3": float(wall),
               "X4": float(roof), "X5": float(height), "X6": int(orientation), "X7": float(glazing), "X8": int(distribution)}
    st.markdown("#### Входные признаки модели")
    st.dataframe(vertical_config_df(current), use_container_width=True, hide_index=True)
    save_col, predict_col = st.columns(2)
    with save_col:
        if st.button("Сохранить конфигурацию", use_container_width=True):
            st.session_state.current_building = dict(current)
            st.session_state.prediction = None
            st.session_state.predict_state = "idle"
            st.success("Конфигурация сохранена.")
    with predict_col:
        st.button(
            "Перейти к предсказанию →", type="primary", use_container_width=True,
            on_click=navigate_to_prediction, args=(dict(current),), key="go_prediction_btn"
        )
    if st.session_state.current_building:
        st.caption("Последняя сохранённая конфигурация доступна на странице предсказания.")

elif page == "Предсказание нагрузки":
    page_header("МОДЕЛЬ XGBOOST · Y1", "Предсказание нагрузки на отопление", "Модель принимает восемь признаков X1–X8 и оценивает Heating Load (Y1) в кВт·ч/м² для выбранной конфигурации.")
    if not st.session_state.current_building:
        st.warning("Сначала создайте конфигурацию. Её параметры будут автоматически перенесены на эту страницу.")
        st.button(
            "Открыть создание конфигурации",
            on_click=navigate_to, args=("Создание конфигурации",),
            key="go_configuration_btn"
        )
    else:
        building = st.session_state.current_building
        st.markdown(f'<div class="info-strip">Текущая конфигурация: <b>{building.get("Геометрия", "Пользовательская")}</b>. При необходимости измените параметры на странице создания конфигурации.</div>', unsafe_allow_html=True)
        st.markdown("#### Данные, передаваемые модели")
        st.dataframe(vertical_config_df(building), use_container_width=True, hide_index=True)
        state = st.session_state.predict_state
        if state == "completed":
            st.markdown('<style>html body [data-testid="stElementContainer"].st-key-predict_btn button{background:linear-gradient(110deg,#E7A15E,#D97A36)!important;border-color:#D17A3C!important;color:#FFF8F2!important;-webkit-text-fill-color:#FFF8F2!important;box-shadow:0 0 8px rgba(224,126,54,.36),inset 0 0 8px rgba(255,218,176,.42)!important;animation:none!important}html body [data-testid="stElementContainer"].st-key-predict_btn button *{color:#FFF8F2!important;-webkit-text-fill-color:#FFF8F2!important}</style>', unsafe_allow_html=True)
        if st.button("Рассчитать Heating Load", type="primary", use_container_width=True, key="predict_btn"):
            st.session_state.predict_state = "calculating"
            st.markdown('<style>html body [data-testid="stElementContainer"].st-key-predict_btn button{background:linear-gradient(110deg,#F7B36A,#E9782F,#FFD08C)!important;border-color:#E98A43!important;color:#FFF8F2!important;-webkit-text-fill-color:#FFF8F2!important;box-shadow:0 0 17px rgba(238,126,47,.78)!important;animation:emberFlow 1.05s ease-in-out infinite!important;transition:all .55s cubic-bezier(.2,.75,.25,1)!important}html body [data-testid="stElementContainer"].st-key-predict_btn button *{color:#FFF8F2!important;-webkit-text-fill-color:#FFF8F2!important}</style>', unsafe_allow_html=True)
            try:
                progress = st.progress(0, text="Подготовка входных параметров…")
                for pct, message in [(18, "Подготовка входных параметров…"), (42, "Загрузка модели XGBoost…"), (68, "Расчёт тепловой нагрузки…")]:
                    progress.progress(pct, text=message)
                    time.sleep(0.22)
                with st.spinner("Завершение расчёта…"):
                    model = load_heating_model()
                    row = pd.DataFrame([[building[k] for k in FEATURES]], columns=FEATURES)
                    dmatrix = xgb.DMatrix(row, feature_names=FEATURES)
                    prediction = float(model.predict(dmatrix)[0])
                progress.progress(100, text="Расчёт завершён")
                time.sleep(0.18)
                progress.empty()
                if not np.isfinite(prediction):
                    raise ValueError("Модель вернула некорректное числовое значение.")
                st.session_state.prediction = {"value": prediction, "building": dict(building)}
                st.session_state.predict_state = "completed"
                st.rerun()
            except Exception as exc:
                st.session_state.predict_state = "idle"
                st.session_state.prediction = None
                st.markdown('<style>html body [data-testid="stElementContainer"].st-key-predict_btn button{background:linear-gradient(110deg,#DDF7FF,#BDEAF8 48%,#EAFBFF)!important;border-color:#8CCFE4!important;color:#183F4D!important;-webkit-text-fill-color:#183F4D!important;box-shadow:0 0 10px rgba(89,199,232,.48),inset 0 0 14px rgba(255,255,255,.92)!important;animation:frostPulse 2.8s ease-in-out infinite!important}html body [data-testid="stElementContainer"].st-key-predict_btn button *{color:#183F4D!important;-webkit-text-fill-color:#183F4D!important}</style>', unsafe_allow_html=True)
                st.error(f"Не удалось выполнить предсказание: {exc}")
        if st.session_state.prediction and st.session_state.prediction.get("building") == building:
            value = st.session_state.prediction["value"]
            st.markdown('<div class="surface" style="margin-top:16px;border-color:#E6B17F"><div class="metric-label">ПРОГНОЗ HEATING LOAD · Y1</div><div class="metric-value" style="color:#B9682F">'+f'{value:.3f}'.replace('.', ',')+'</div><div class="metric-foot">кВт·ч/м² · прогноз модели XGBoost · расчёт завершён</div></div>', unsafe_allow_html=True)
            st.caption("Y1 (Heating Load) выражается в кВт·ч/м² — это удельная тепловая нагрузка на единицу площади. Это оценка в пределах исходного набора данных, не инженерный расчёт реального здания.")
            if st.button("Добавить результат в сравнение", use_container_width=True):
                item = dict(building)
                item["Прогноз Y1"] = value
                st.session_state.variants.append(item)
                st.success("Конфигурация и прогноз добавлены в сравнение.")

elif page == "Сравнение вариантов":
    page_header("СРАВНЕНИЕ ПРОЕКТОВ", "Сравните несколько конфигураций", "Добавляйте варианты, выбирайте их для сопоставления и сравнивайте геометрию вместе с прогнозом отопительной нагрузки.")
    if st.session_state.current_building:
        if st.button("Добавить текущую конфигурацию"):
            item = dict(st.session_state.current_building)
            if not any(all(v.get(k) == item.get(k) for k in FEATURES) for v in st.session_state.variants):
                st.session_state.variants.append(item)
            st.toast("Конфигурация добавлена")
    if st.session_state.variants:
        labels = [f"Вариант {i+1} · {v.get('Геометрия','') }" for i,v in enumerate(st.session_state.variants)]
        selected = st.multiselect("Выберите варианты для сравнения", labels, default=labels[:min(3,len(labels))])
        indices = [labels.index(x) for x in selected]
        if indices:
            chosen = [st.session_state.variants[i] for i in indices]
            frame = pd.DataFrame(chosen, index=[f"Вариант {i+1}" for i in indices])
            st.markdown("#### Сводная таблица")
            table = display_config_df(frame.reset_index(drop=True))
            table.insert(0, "Вариант", [f"Вариант {i+1}" for i in indices])
            if "Прогноз Y1" in frame.columns:
                table["Прогноз Y1 (кВт·ч/м²)"] = frame["Прогноз Y1"].values
            st.dataframe(table, use_container_width=True, hide_index=True)

            chart_specs = [
                ("X1", "Компактность (X1)", "#52796F"),
                ("X2", "Площадь поверхностей (X2), м²", "#7A9E8C"),
                ("X7", "Доля остекления (X7)", "#C58B62"),
            ]
            cols = st.columns(3)
            for col, (key, label, color) in zip(cols, chart_specs):
                with col:
                    st.markdown(f"**{label}**")
                    chart_df = frame[[key]].rename(columns={key: label})
                    st.bar_chart(chart_df, color=color, height=220, use_container_width=True)
            if "Прогноз Y1" in frame.columns and frame["Прогноз Y1"].notna().any():
                st.markdown("#### Сопоставление прогнозов Heating Load")
                pred_frame = frame[["Прогноз Y1"]].dropna().rename(columns={"Прогноз Y1": "Y1, кВт·ч/м²"})
                if not pred_frame.empty:
                    left_c, right_c = st.columns([1.2, 1])
                    with left_c:
                        st.bar_chart(pred_frame, color="#365D53", height=260, use_container_width=True)
                    with right_c:
                        best_idx = pred_frame["Y1, кВт·ч/м²"].idxmin()
                        best_val = pred_frame.loc[best_idx, "Y1, кВт·ч/м²"]
                        st.markdown(
                            f'<div class="surface"><div class="metric-label">Наименьший прогноз</div>'
                            f'<div class="metric-value" style="font-size:24px;color:#365D53">{best_val:.3f} кВт·ч/м²</div>'
                            f'<div class="metric-foot">{best_idx}. Сравнение прогнозов модели, не доказательство оптимальности для реального здания.</div></div>',
                            unsafe_allow_html=True,
                        )
        if st.button("Удалить все варианты"):
            st.session_state.variants = []
            st.rerun()
    else:
        st.markdown('<div class="surface"><div class="param-title">Список сравнения пуст</div><div class="param-desc">Сохраните конфигурацию или добавьте её вместе с прогнозом на странице предсказания.</div></div>', unsafe_allow_html=True)

elif page == "Параметры здания":
    page_header("СПРАВОЧНИК", "Какие характеристики важны", "Коротко объясняем, что означает каждый параметр и почему он может быть важен для теплового комфорта.")
    st.markdown("### Форма и размеры")
    friendly = [
        ("Форма здания", "Насколько компактно здание", "Компактная форма обычно имеет меньшую площадь наружных поверхностей относительно своего объёма. Это может уменьшать площадь теплообмена с внешней средой."),
        ("Общая площадь поверхностей", "Сколько наружной поверхности контактирует с улицей", "Через стены, крышу и другие ограждающие конструкции происходит теплообмен с окружающей средой."),
        ("Площадь наружных стен", "Размер стен, выходящих на улицу", "Стены — значимая часть оболочки здания. Их площадь учитывается при оценке теплопотерь."),
        ("Площадь крыши", "Размер верхней ограждающей конструкции", "Крыша также участвует в теплообмене между помещением и внешней средой."),
        ("Высота здания", "Высота от основания до верхней точки", "Высота влияет на геометрию здания и соотношение площадей его наружных поверхностей."),
        ("Расположение здания", "Как здание ориентировано относительно сторон света", "Ориентация может влиять на количество солнечного тепла, поступающего через окна. В текущей версии доступны стандартные варианты модели; точная схема будет уточнена в техническом описании."),
        ("Доля остекления", "Отношение площади окон к площади пола", "X7 задаёт долю остекления относительно площади пола. В рассматриваемых конфигурациях площадь пола равна площади крыши X4, поэтому суммарная площадь окон оценивается как X7 × X4."),
        ("Схема расположения окон", "На каких фасадах находятся окна", "При одинаковой общей площади окон их размещение по сторонам здания может менять поступление солнечного тепла. В текущей версии варианты обозначены буквами до добавления проверенных схем."),
    ]
    for idx in range(0, len(friendly), 2):
        c1, c2 = st.columns(2, gap="medium")
        for col, item in zip((c1,c2), friendly[idx:idx+2]):
            with col:
                title, subtitle, desc = item
                st.markdown(f'<div class="surface" style="height:100%"><div class="param-code">ХАРАКТЕРИСТИКА</div><div class="param-title">{title}</div><div style="font-size:12px;color:#52796F;font-weight:700;margin-bottom:8px">{subtitle}</div><div class="param-desc">{desc}</div></div>', unsafe_allow_html=True)
        st.write("")
    st.markdown('<div class="info-strip">Эти параметры описывают геометрию и оболочку здания. На реальную тепловую нагрузку также влияют климат, утепление, окна, вентиляция, режим эксплуатации и инженерные системы — не все эти факторы представлены в текущей модели.</div>', unsafe_allow_html=True)

elif page == "Источники":
    page_header("ПРОЗРАЧНОСТЬ И МЕТОДОЛОГИЯ", "Источники и методология", "Техническая информация для тех, кто хочет разобраться, на чём основан HeatLoad AI и какие у подхода есть ограничения.")
    st.markdown("### Откуда берутся данные")
    st.markdown("""
    В исследовательской версии используется открытый набор **Energy Efficiency** из репозитория UCI Machine Learning Repository. Он содержит 768 расчётных конфигураций зданий и восемь входных характеристик. Данные были получены компьютерным моделированием, а не измерениями в реальных зданиях.
    """)
    st.markdown("[Открыть карточку набора данных в UCI](https://archive.ics.uci.edu/dataset/242/energy+efficiency)")
    st.markdown("### Что прогнозируется")
    st.markdown("""
    Основная целевая величина проекта — расчётная потребность здания в отоплении (*Heating Load*). В исходной таблице она обозначена как **Y1**. Вторая величина — потребность в охлаждении (*Cooling Load*, **Y2**) — может рассматриваться как дополнительное направление исследования.
    """)
    st.markdown("### Технические обозначения")
    tech = pd.DataFrame([
        ["X1","Компактность здания","Относительная компактность формы"],
        ["X2","Площадь поверхности","Суммарная площадь наружных поверхностей"],
        ["X3","Площадь стен","Площадь стен"],
        ["X4","Площадь крыши","Площадь крыши"],
        ["X5","Высота здания","Общая высота"],
        ["X6","Ориентация","Категориальный код одного из четырёх вариантов"],
        ["X7","Доля остекления","Отношение площади окон к площади пола; площадь окон = X7 × X4"],
        ["X8","Распределение остекления","Категориальный код схемы размещения окон"],
    ], columns=["Код в исходных данных","Название для пользователя","Смысл"])
    st.dataframe(tech, use_container_width=True, hide_index=True)
    st.markdown("### Используемая модель")
    st.markdown("""
    В приложении подключена сохранённая модель **XGBoost Regressor** (`models/xgboost.json`). По ноутбуку обучения целевая переменная — **Y1 (Heating Load)**, входы — X1–X8 в исходном порядке. В JSON модели указаны 8 признаков, 404 дерева и `reg:squarederror`. Предобработка признаков в ноутбуке перед обучением не выделена в отдельный Pipeline; приложение передаёт модели DataFrame с колонками X1–X8.

    Разбиение в ноутбуке: 70% train, 15% validation, 15% test, `random_state=42`; подбор параметров — `RandomizedSearchCV` с 5-fold `KFold`. Тестовая часть отделяется до настройки моделей.
    """)
    st.markdown("### Результаты оценки (воспроизведено, random split 70/15/15)")
    st.markdown("Протокол из `notebooks/model_training.ipynb` (seed=42, KFold(5) внутри RandomizedSearchCV, n_iter=30, early stopping 50). Метрики ниже **воспроизведены** повторным расчётом на UCI ENB2012 (те же разбиение/seed) и совпали с зафиксированным отчётом; сохранённый артефакт `models/xgboost.json` дополнительно проверен на том же split.")
    metrics = pd.DataFrame([
        ["XGBoost (сохранённый артефакт)", "Validation", 0.9986, 0.2832, 0.3780, 1.1877],
        ["XGBoost (сохранённый артефакт)", "Test",       0.9985, 0.2527, 0.3837, 1.1938],
        ["XGBoost (переобучение, ref)", "Test", 0.9983, 0.2754, 0.4043, 1.3183],
        ["LightGBM (альтернатива)", "Validation", 0.9983, 0.3144, 0.4144, 1.3846],
        ["LightGBM (альтернатива)", "Test",       0.9982, 0.2931, 0.4225, 1.4656],
    ], columns=["Модель", "Выборка", "R²", "MAE", "RMSE", "MAPE, %"])
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    st.caption("Пример чтения: на test MAE сохранённого XGBoost = 0,253 кВт·ч/м² при диапазоне Y1 6,01–43,10 (среднее 22,31) — ~1,1% от среднего; MAPE 1,19%.")

    st.markdown("### Обоснование выбора модели и гиперпараметров")
    st.markdown("""
- **Сравнение альтернатив (одинаковый random split 70/15/15, одинаковые признаки X1–X8, seed=42):** XGBoost, LightGBM, RandomForest, GradientBoosting и Ridge (линейный ориентир). На random-split XGBoost лучший по MAE/RMSE/MAPE.
- **Подбор гиперпараметров:** `RandomizedSearchCV`, `n_iter=30`, `scoring='neg_root_mean_squared_error'`, `cv=KFold(5, shuffle=True, random_state=42)`. Тестовая выборка отделена до подбора.
- **Пространство XGBoost:** `n_estimators` [300,600,900], `max_depth` [2,3,4,5], `learning_rate` [0.01,0.03,0.05,0.1], `subsample` [0.7,0.85,1.0], `colsample_bytree` [0.7,0.85,1.0]. Early stopping (`early_stopping_rounds=50`, eval на validation, метрика rmse).
- **Пространство LightGBM:** `n_estimators` [300,600,900], `num_leaves` [7,15,31], `learning_rate` [0.01,0.03,0.05,0.1], `subsample` [0.7,0.85,1.0], `colsample_bytree` [0.7,0.85,1.0], early stopping 50.
- **Реальный артефакт (`models/xgboost.json`):** 404 дерева (`best_iteration=403`), objective `reg:squarederror`, 8 признаков X1–X8. `best_score` (validation RMSE) = **0.377956** (согласуется с validation RMSE ~0.378).
""")

    st.markdown("### Проверка на ранее не встречавшихся геометриях (критично, воспроизведено)")
    st.markdown("""
Случайный split завышает качество: 768 строк — вариации всего **12 базовых геометрий** (X1–X5), по 64 строки на геометрию. При random split одна и та же геометрия попадает и в train, и в test.

**Выполненная проверка (group split по геометрии, seed=42):** группа = `(X1..X5)` (12 групп). Разбиение по группам: 8 геометрий train / 2 val / 2 test (test-геометрии не встречаются в train). Модели обучались заново на train-группах и оценивались на test-группах.
""")
    group_metrics = pd.DataFrame([
        ["Ridge (linear)", "Group-split test (новые геометрии)", 0.9633, 1.2198, 1.5986, 7.1488],
        ["RandomForest",   "Group-split test (новые геометрии)", 0.9283, 2.1522, 2.2346, 11.6010],
        ["GradientBoosting","Group-split test (новые геометрии)", 0.9235, 2.1354, 2.3072, 10.7332],
        ["XGBoost (retrained ref)", "Group-split test (новые геометрии)", 0.8948, 2.6823, 2.7065, 15.7018],
        ["XGBoost (сохранённый артефакт)", "Random-split test (те же геометрии могли быть в train)", 0.9985, 0.2527, 0.3837, 1.1938],
    ], columns=["Модель", "Схема оценки", "R²", "MAE", "RMSE", "MAPE, %"])
    st.dataframe(group_metrics, use_container_width=True, hide_index=True)
    st.caption("Вывод: на реально новых геометриях ошибка бустингов/деревьев вырастает в ~7–10 раз по MAE против random-split (это честная оценка обобщения). Линейная Ridge деградирует меньше, но всё равно хуже random-split. Поэтому высокая метрика random-split НЕ означает, что модель точно обобщает на новые формы зданий; для продакшена нужны данные с большим разнообразием геометрий или явное ограничение области применения 12 конфигурациями.")
    example = pd.DataFrame([
        {"Пример":"Компактный высокий, без остекления", "X1":0.98,"X2":514.5,"X3":294.0,"X4":110.25,"X5":7.0,"X6":2,"X7":0.0,"X8":0,"Ожидаемый Y1 (диапазон датасета)":"~15.6 (min-класс)"},
        {"Пример":"Компактный высокий, макс. остекление", "X1":0.98,"X2":514.5,"X3":294.0,"X4":110.25,"X5":7.0,"X6":2,"X7":0.4,"X8":5,"Ожидаемый Y1 (диапазон датасета)":"~28–32"},
        {"Пример":"Вытянутый низкий, без остекления", "X1":0.62,"X2":808.5,"X3":367.5,"X4":220.5,"X5":3.5,"X6":2,"X7":0.0,"X8":0,"Ожидаемый Y1 (диапазон датасета)":"~6–8 (близко к min)"},
        {"Пример":"Вытянутый низкий, макс. остекление", "X1":0.62,"X2":808.5,"X3":367.5,"X4":220.5,"X5":3.5,"X6":2,"X7":0.4,"X8":5,"Ожидаемый Y1 (диапазон датасета)":"~16–20"},
    ])
    st.markdown("### Примеры входов и ориентиры по Y1 (из структуры датасета)")
    st.dataframe(example, use_container_width=True, hide_index=True)
    st.caption("Диапазон Y1 в датасете: 6.01–43.1, среднее 22.31 кВт·ч/м². Точные прогнозы для примеров даёт модель в приложении; ориентиры показаны для sanity-check.")
    st.markdown("### Характеристики обучающей выборки")
    st.markdown("768 строк, 8 входных признаков и две целевые переменные Y1/Y2. Данные получены компьютерным моделированием 12 геометрических конфигураций в Ecotect. В приложении подключена модель только для Y1; прогноз Y2 пока не реализован.")
    st.markdown("### Связи геометрических признаков")
    st.markdown("Для 12 геометрических конфигураций набора выполняется соотношение X2 = X3 + 2 × X4. X7 — доля площади остекления относительно площади пола; в этих конфигурациях площадь пола равна X4, поэтому суммарная площадь окон равна X7 × X4. X6 и X8 используются как категориальные коды, без назначения им конкретных сторон света или схем фасадов.")
    st.markdown("### Ограничения")
    st.markdown("""
    - Данные синтетические: они получены моделированием, а не обследованием реальных объектов.
    - Набор охватывает ограниченный набор геометрий и сценариев.
    - В нём нет полного описания климата, материалов, качества утепления, вентиляции и режима эксплуатации.
    - Поэтому прогноз модели будет предварительной оценкой в рамках обучающих данных, а не заменой инженерного расчёта.
    """)
    st.markdown('<div class="info-strip">Перед публикацией прогнозов необходимо проверить качество модели на отложенной выборке, документировать диапазоны применимости и не выдавать оценку за гарантированный результат для реального здания.</div>', unsafe_allow_html=True)

elif page == "Оптимизация":
    page_header("ИССЛЕДОВАНИЕ КОНФИГУРАЦИЙ", "Поиск энергоэффективных решений", "Перебор допустимых конфигураций в пределах домена датасета (12 геометрий × X6/X7/X8) с оценкой Heating Load (Y1) сохранённой моделью XGBoost.")
    st.markdown('<div class="info-strip">Оптимизация ограничена данными UCI Energy Efficiency: только 12 геометрий (X1–X5) и наблюдавшиеся комбинации X6–X8. Это поиск минимума <i>прогноза модели</i> в допустимой области, а не инженерная оптимизация реального здания.</div>', unsafe_allow_html=True)
    st.write("")
    with st.form("opt_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            height_filter = st.selectbox("Высота X5", ["Любая", "3.5 м (низкие)", "7.0 м (высокие)"])
            top_n = st.slider("Показать лучших вариантов", 3, 15, 5)
        with c2:
            glazing_text = st.text_input(
                "Доля остекления (X7), значения через запятую",
                value="0.0, 0.1, 0.25, 0.4",
                help="Введите одно или несколько значений X7 (доля 0–1) через запятую. Пример: 0.0, 0.1, 0.2, 0.25, 0.4. Значения вне 0.0–0.4 выходят за диапазон датасета."
            )
            orient_text = st.text_input(
                "Ориентация (X6), коды через запятую",
                value="2, 3, 4, 5",
                help="Коды ориентации X6 через запятую. Датасет: 2=север, 3=восток, 4=юг, 5=запад."
            )
        with c3:
            dist_text = st.text_input(
                "Распределение остекления (X8), коды через запятую",
                value="0, 1, 2, 3, 4, 5",
                help="Коды X8 через запятую (0–5). 0=нет остекления, 1=равномерно, 2=север 55%, 3=восток 55%, 4=юг 55%, 5=запад 55%."
            )
            st.selectbox("Цель оптимизации", ["Минимальная отопительная нагрузка Y1 (кВт·ч/м²)"])  # фиксированная цель для Y1
        submitted = st.form_submit_button("Найти лучшие конфигурации", type="primary", use_container_width=True)

    if submitted:
        def _parse_floats(text):
            parts = [p.strip().replace(',', '.') for p in str(text).replace(';', ',').split(',')]
            vals = []
            for p in parts:
                if p:
                    vals.append(float(p))
            return vals
        def _parse_ints(text):
            parts = [p.strip() for p in str(text).replace(';', ',').split(',')]
            vals = []
            for p in parts:
                if p:
                    vals.append(int(float(p)))
            return vals

        parse_error = None
        orient_vals = []
        glazing_vals = []
        dist_vals = []
        try:
            orient_vals = _parse_ints(orient_text)
            glazing_vals = _parse_floats(glazing_text)
            dist_vals = _parse_ints(dist_text)
        except Exception:
            parse_error = "Не удалось разобрать X6/X7/X8. Введите числа через запятую. Пример: X7 = 0.0, 0.1, 0.25, 0.4; X6 = 2,3,4,5; X8 = 0,1,2,3,4,5."

        if parse_error:
            st.error(parse_error)
        elif not glazing_vals or not orient_vals or not dist_vals:
            st.error("Введите хотя бы одно значение для X6, X7 и X8.")
        else:
            bad_x7 = [v for v in glazing_vals if v < 0 or v > 1]
            bad_x6 = [v for v in orient_vals if v < 2 or v > 5]
            bad_x8 = [v for v in dist_vals if v < 0 or v > 5]
            if bad_x7:
                st.error(f"X7 должен быть в диапазоне 0–1. Некорректные значения: {bad_x7}")
            elif bad_x6 or bad_x8:
                st.error(f"Коды вне диапазона датасета: X6={bad_x6} (допустимо 2–5), X8={bad_x8} (допустимо 0–5).")
            else:
                if any(v > 0.4 for v in glazing_vals):
                    st.warning("Есть значения X7 > 0.40 (вне диапазона датасета 0.0–0.4). Прогноз для них менее надёжен.")
                try:
                    model = load_heating_model()
                    geoms = GEOMETRIES
                    if height_filter.startswith("3.5"):
                        geoms = [g for g in geoms if g["X5"] == 3.5]
                    elif height_filter.startswith("7.0"):
                        geoms = [g for g in geoms if g["X5"] == 7.0]
                    rows = []
                    for g in geoms:
                        for x6 in orient_vals:
                            for x7 in glazing_vals:
                                # ограничение датасета: X8==0 только при X7==0; при X7>0 допустимы X8 1..5
                                valid_x8 = [0] if float(x7) == 0.0 else [d for d in dist_vals if d != 0]
                                for x8 in valid_x8:
                                    rows.append({
                                        "Геометрия": g["name"], "X1": g["X1"], "X2": g["X2"], "X3": g["X3"], "X4": g["X4"], "X5": g["X5"],
                                        "X6": int(x6), "X7": float(x7), "X8": int(x8),
                                    })
                    if not rows:
                        st.warning("Нет допустимых комбинаций для выбранных ограничений (учтите: при X7=0 допустим только X8=0).")
                    else:
                        cand = pd.DataFrame(rows)
                        dmatrix = xgb.DMatrix(cand[FEATURES], feature_names=FEATURES)
                        cand["Прогноз Y1, кВт·ч/м²"] = model.predict(dmatrix)
                        cand = cand.sort_values("Прогноз Y1, кВт·ч/м²", ascending=True).reset_index(drop=True)
                        st.session_state["opt_results"] = cand
                        st.session_state["opt_top_n"] = top_n
                except Exception as exc:
                    st.error(f"Не удалось выполнить оптимизацию: {exc}")

    if "opt_results" in st.session_state:
        cand = st.session_state["opt_results"]
        top_n = int(st.session_state.get("opt_top_n", 5))
        best = cand.head(top_n).copy()
        best.insert(0, "Ранг", range(1, len(best) + 1))
        st.markdown(f"#### Лучшие конфигурации (топ-{len(best)} из {len(cand)} допустимых)")
        rename = {k: f"{k} — {FEATURE_META[k][0]} ({FEATURE_META[k][1]})" for k in FEATURES}
        show_cols = ["Ранг", "Геометрия"] + [rename[k] for k in FEATURES] + ["Прогноз Y1, кВт·ч/м²"]
        best_display = display_config_df(best.copy())
        if "Ранг" not in best_display.columns:
            best_display.insert(0, "Ранг", best["Ранг"].values)
        best_display["Прогноз Y1, кВт·ч/м²"] = best["Прогноз Y1, кВт·ч/м²"].values
        fmt = {
            rename["X1"]: "{:.2f}",
            rename["X2"]: "{:.1f}",
            rename["X3"]: "{:.1f}",
            rename["X4"]: "{:.2f}",
            rename["X5"]: "{:.1f}",
            rename["X7"]: "{:.2f}",
            "Прогноз Y1, кВт·ч/м²": "{:.3f}",
        }
        existing_cols = [c for c in show_cols if c in best_display.columns]
        st.dataframe(best_display[existing_cols].style.format(fmt), use_container_width=True, hide_index=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Минимальный прогноз Y1", f"{cand['Прогноз Y1, кВт·ч/м²'].min():.3f} кВт·ч/м²")
        m2.metric("Максимальный прогноз Y1", f"{cand['Прогноз Y1, кВт·ч/м²'].max():.3f} кВт·ч/м²")
        m3.metric("Перебрано вариантов", f"{len(cand)}")
        st.caption("Перебор полный по выбранной допустимой области (не эвристика). Минимум — по прогнозу модели внутри домена датасета.")

        pick = st.selectbox("Выбрать вариант для действий", best["Ранг"].tolist(), format_func=lambda r: f"Ранг {int(r)}: {best.loc[best['Ранг']==r, 'Геометрия'].values[0]}, Y1={best.loc[best['Ранг']==r, 'Прогноз Y1, кВт·ч/м²'].values[0]:.3f}")
        picked = best[best["Ранг"] == pick].iloc[0].to_dict()
        a, b = st.columns(2)
        with a:
            if st.button("Добавить выбранный вариант в сравнение", use_container_width=True):
                item = {k: picked[k] for k in ["Геометрия", "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]}
                item["Прогноз Y1"] = float(picked["Прогноз Y1, кВт·ч/м²"])
                st.session_state.variants.append(item)
                st.success("Вариант добавлен в сравнение.")
        with b:
            bld = {k: picked[k] for k in ["Геометрия", "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]}
            st.button("Открыть в предсказании", use_container_width=True, on_click=navigate_to_prediction, args=(bld,))
        st.markdown('<div class="info-strip">Важно: найденный минимум относится к прогнозу модели в пределах 12 геометрий UCI. Group-split проверка показала, что на <b>новых</b> геометриях ошибка модели заметно выше; поэтому результат нельзя трактовать как глобальный оптимум для произвольного реального здания.</div>', unsafe_allow_html=True)

