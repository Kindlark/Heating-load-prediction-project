import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

st.set_page_config(
    page_title="HeatLoad AI",
    page_icon="⌂",
    layout="wide",
    initial_sidebar_state="expanded",
)


# pip install -r requirements.txt
# streamlit run app/app.py   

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
}
html, body, [class*="css"] {
  font-family: 'DM Sans', sans-serif;
  color: var(--ink);
}
.stApp { background: var(--paper); }

/* Keep Streamlit's native header and sidebar controls available.
   Do not hide stToolbar: Streamlit places the collapsed-sidebar control there. */
header[data-testid="stHeader"] {
  background: rgba(247, 246, 242, 0.92) !important;
  z-index: 1000 !important;
}
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
  display: flex !important;
  visibility: visible !important;
  opacity: 1 !important;
  pointer-events: auto !important;
}
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button {
  visibility: visible !important;
  opacity: 1 !important;
  pointer-events: auto !important;
  background: #FFFFFF !important;
  color: #365D53 !important;
  border: 1px solid #D8E1D9 !important;
  border-radius: 10px !important;
  box-shadow: 0 3px 12px rgba(37,43,41,.08) !important;
}
/* Hide only the legacy menu/decoration/footer, never the toolbar or header. */
#MainMenu, [data-testid="stDecoration"], footer {
  visibility: hidden !important;
  height: 0 !important;
}
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px; }
h1, h2, h3, .display-title {
  font-family: 'Manrope', sans-serif !important;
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
  width:38px; height:38px; border-radius:12px; background:var(--accent);
  display:flex; align-items:center; justify-content:center; color:white;
  font-family:'Manrope'; font-size:21px; font-weight:800;
}
.brand-name { font-family:'Manrope'; font-size:17px; font-weight:800; letter-spacing:-.04em; color:var(--ink); }
.brand-sub { font-size:10px; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); margin-top:1px; }
.nav-label { font-size:10px; text-transform:uppercase; letter-spacing:.15em; font-weight:700; color:#89918A; margin: 0 0 .65rem .5rem; }
div[role="radiogroup"] { gap: 5px; }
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
  padding:22px 23px; transition: transform .22s ease, box-shadow .22s ease, border-color .22s ease;
}
.surface:hover { transform:translateY(-2px); box-shadow:0 10px 28px rgba(35,47,40,.055); border-color:#D7DFD7; }
.metric-label { color:#7A837C; font-size:11px; text-transform:uppercase; letter-spacing:.12em; font-weight:700; }
.metric-value { font-family:'Manrope'; font-size:29px; font-weight:800; letter-spacing:-.05em; color:var(--ink); margin-top:7px; }
.metric-foot { color:#8A928B; font-size:12px; margin-top:4px; }
.info-strip {
  border-left:3px solid var(--accent); background:#EDF3EF; padding:13px 16px;
  border-radius:0 10px 10px 0; color:#52665C; font-size:13px; line-height:1.6;
}
.section-kicker { font-family:'Manrope'; color:var(--accent-dark); font-size:13px; font-weight:800; letter-spacing:.02em; }
.param-code { font-size:10px; color:#89918A; letter-spacing:.12em; text-transform:uppercase; font-weight:700; }
.param-title { font-family:'Manrope'; font-size:16px; color:var(--ink); font-weight:800; margin:4px 0 6px; }
.param-desc { font-size:13px; line-height:1.6; color:#737B75; }
.stButton > button {
  border-radius:10px; border:1px solid #D8E1D9; background:#52796F; color:white;
  padding:.62rem 1rem; font-weight:700; transition:all .2s ease;
}
.stButton > button:hover { background:#365D53; border-color:#365D53; transform:translateY(-1px); box-shadow:0 5px 14px rgba(54,93,83,.18); color:white; }
.stButton > button:focus { box-shadow:0 0 0 3px rgba(82,121,111,.18); }
.stTextInput input, .stNumberInput input, .stSelectbox [data-baseweb="select"] {
  border-radius:9px !important; background:white !important;
}
[data-testid="stForm"] { border:1px solid var(--line); border-radius:16px; padding:20px; background:white; }
div[data-testid="stAlert"] { border-radius:12px; }
.stDataFrame { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
.small-muted { font-size:12px; color:#89918A; }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition:none !important; animation:none !important; }
}

/* Restrained architectural drawing language for the live building preview. */
.technical-preview { border: 1px solid #D9DED9 !important; background: #FFFFFF !important; }
.drawing-heading { display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:8px; }
.drawing-note { color:#7B8580; font-size:10px; letter-spacing:.12em; font-weight:600; }
.architectural-svg { display:block; overflow:visible; }
.architectural-svg .building-outline { fill:#F7F8F5; stroke:#334E48; stroke-width:2; vector-effect:non-scaling-stroke; transition: x .38s ease, y .38s ease, width .38s ease, height .38s ease; }
.architectural-svg .edge-line { stroke:#334E48; stroke-width:2.2; fill:none; vector-effect:non-scaling-stroke; }
.architectural-svg .ground-line { stroke:#9AA69F; stroke-width:1; vector-effect:non-scaling-stroke; }
.architectural-svg .drawing-window { fill:#DCE8E4; stroke:#334E48; stroke-width:1.6; vector-effect:non-scaling-stroke; transition: x .38s ease, y .38s ease, width .38s ease, height .38s ease, fill .25s ease; }
.architectural-svg .door-outline { fill:#EEF1ED; stroke:#53665D; stroke-width:1.5; vector-effect:non-scaling-stroke; }
.architectural-svg .dimension-line { stroke:#68766E; stroke-width:1; fill:none; vector-effect:non-scaling-stroke; }
.architectural-svg .dimension-tick { stroke:#68766E; stroke-width:1; vector-effect:non-scaling-stroke; }
.architectural-svg .dimension-text { fill:#59665F; font-size:11px; font-family:'DM Sans',sans-serif; }
.architectural-svg .view-caption { fill:#59665F; font-size:10px; font-family:'DM Sans',sans-serif; letter-spacing:.09em; font-weight:600; }
.drawing-meta { display:flex; flex-wrap:wrap; gap:8px; margin-top:4px; }
.drawing-meta span { padding:5px 9px; border:1px solid #E1E6E1; background:#F8FAF8; color:#52645B; font-size:11px; }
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

with st.sidebar:
    st.markdown("""
    <div class="brand">
      <div class="brand-mark">H</div>
      <div><div class="brand-name">HeatLoad AI</div><div class="brand-sub">Building analytics</div></div>
    </div>
    <div class="nav-label">Рабочее пространство</div>
    """, unsafe_allow_html=True)
    page = st.radio(
        "Навигация",
        ["Главная", "Оценка здания", "Сравнение вариантов", "Параметры здания", "Источники", "Оптимизация"],
        label_visibility="collapsed",
        format_func=lambda x: {
            "Главная":"⌂　Главная",
            "Оценка здания":"⌁　Оценка здания",
            "Сравнение вариантов":"▤　Сравнение вариантов",
            "Параметры здания":"ⓘ　Параметры здания",
            "Источники":"↗　Источники",
            "Оптимизация":"＋　Оптимизация",
        }[x],
    )
    st.markdown('<div class="sidebar-note">Исследовательский прототип<br>Модель прогнозирования пока не подключена.</div>', unsafe_allow_html=True)

# ---------- Pages ----------
if page == "Главная":
    page_header("HEATLOAD AI · УМНЫЙ АНАЛИЗ ЗДАНИЙ", "Понимайте тепловую эффективность здания ещё на этапе проектирования",
                "HeatLoad AI помогает оценить, как форма здания, его размеры и остекление связаны с будущими затратами на отопление.")
    st.write("")
    st.markdown("""
    <div class="surface" style="padding:30px 32px">
      <div class="eyebrow">ЗАЧЕМ НУЖЕН HEATLOAD AI</div>
      <div style="font:800 clamp(22px,3vw,34px) Manrope;letter-spacing:-.045em;line-height:1.2;color:#252B29;max-width:820px">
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
            ("03", "Получите оценку", "После подключения расчётной модели появится прогноз тепловой нагрузки."),
        ]:
            st.markdown(f'<div style="display:flex;gap:15px;padding:13px 0;border-bottom:1px solid #E5E7E1"><div style="font:800 12px Manrope;color:#52796F">{n}</div><div><div style="font-weight:700;color:#303833;font-size:14px">{title}</div><div class="small-muted">{desc}</div></div></div>', unsafe_allow_html=True)
    with right:
        st.markdown("### Для кого этот инструмент")
        st.markdown("""
        - Для архитекторов и проектировщиков, сравнивающих ранние концепции.
        - Для студентов и исследователей, изучающих энергоэффективность зданий.
        - Для тех, кому важно увидеть, какие параметры стоит учитывать при проектировании.
        """)
        st.markdown('<div class="info-strip">Сейчас доступен режим подготовки и сравнения конфигураций. Автоматическая оценка появится после подключения и проверки обученной модели.</div>', unsafe_allow_html=True)
    st.write("")
    st.caption("HeatLoad AI — исследовательский прототип. Он не заменяет инженерный теплотехнический расчёт и профессиональную оценку проекта.")

elif page == "Оценка здания":
    page_header("НОВАЯ КОНФИГУРАЦИЯ", "Опишите ваше здание", "Меняйте характеристики и сразу смотрите, как меняется схематичное представление здания.")
    st.markdown('<div class="info-strip">Схема обновляется при изменении параметров. Это визуальная иллюстрация пропорций и расположения окон, а не архитектурный чертёж или точная 3D-модель.</div>', unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([0.88, 1.12], gap="large")
    with left:
        st.markdown("#### Размеры и форма")
        compact = st.slider("Компактность формы", min_value=0.62, max_value=0.98, value=0.75, step=0.01,
                            help="Влияет на условную ширину фасада в схеме. Это показатель формы, а не размер в метрах.")
        height = st.select_slider("Высота здания", options=[3.5, 7.0], value=3.5,
                                  format_func=lambda x: "Ниже · 3,5 м" if x == 3.5 else "Выше · 7 м")
        surface = st.slider("Площадь наружных поверхностей, м²", 514.5, 808.5, 650.0, 1.0)
        wall = st.slider("Площадь стен, м²", 245.0, 416.5, 300.0, 1.0)
        roof = st.slider("Площадь крыши, м²", 110.25, 220.5, 150.0, 1.0)
        st.markdown("#### Окна и расположение")
        glazing = st.select_slider("Доля остекления", options=[0.0, 0.1, 0.2, 0.25, 0.3, 0.4],
                                   value=0.2, format_func=lambda x: f"{x:.2f}".replace(".", ","))
        orientation_label = st.selectbox("Вариант ориентации", ["Вариант A", "Вариант B", "Вариант C", "Вариант D"],
                                         help="Категория ориентации, предусмотренная расчётной моделью. Буквенные названия не обозначают конкретную сторону света.")
        distribution_label = st.selectbox("Схема окон", ["Схема A", "Схема B", "Схема C", "Схема D", "Схема E", "Схема F"],
                                          help="Выберите один из вариантов распределения окон. Превью показывает условный рисунок фасада.")
        orientation = ["Вариант A", "Вариант B", "Вариант C", "Вариант D"].index(orientation_label) + 2
        distribution = ["Схема A", "Схема B", "Схема C", "Схема D", "Схема E", "Схема F"].index(distribution_label)

    # Architectural preview: normalized orthographic projections.
    # Dataset inputs do not define a complete building model; dimensions are therefore illustrative.
    facade_w = 390 + (compact - 0.62) / (0.98 - 0.62) * 70
    facade_h = 190 if height == 3.5 else 250
    side_w = 150 + (roof - 110.25) / (220.5 - 110.25) * 55
    front_x, base_y = 82, 326
    front_y = base_y - facade_h

    # Window count/layout is a visual convention for the selected category.
    layouts = [
        [(0.30, 0.48), (0.70, 0.48)],
        [(0.18, 0.48), (0.50, 0.48), (0.82, 0.48)],
        [(0.27, 0.30), (0.73, 0.30), (0.27, 0.70), (0.73, 0.70)],
        [(0.18, 0.48), (0.50, 0.48), (0.82, 0.48)],
        [(0.18, 0.30), (0.50, 0.30), (0.82, 0.30), (0.35, 0.70), (0.65, 0.70)],
        [(0.18, 0.30), (0.50, 0.30), (0.82, 0.30), (0.18, 0.70), (0.50, 0.70), (0.82, 0.70)],
    ]
    chosen_layout = layouts[distribution]
    glass_ratio = max(0.0, min(0.4, float(glazing)))
    count = len(chosen_layout)
    # Equal-area panes: total pane area scales with the selected glazing fraction.
    pane_side = (facade_w * facade_h * glass_ratio / max(count, 1)) ** 0.5
    pane_w = min(pane_side, facade_w * (0.36 if count <= 3 else 0.22))
    pane_h = min(pane_side, facade_h * 0.65)
    # Preserve a visible minimum gap and keep every pane inside the facade.
    pane_w = min(pane_w, facade_w * 0.29)
    pane_h = min(pane_h, facade_h * 0.65)
    front_windows = ""
    for wx, wy in chosen_layout:
        cx = front_x + wx * facade_w
        cy = front_y + wy * facade_h
        x = max(front_x + 12, min(cx - pane_w / 2, front_x + facade_w - pane_w - 12))
        y = max(front_y + 12, min(cy - pane_h / 2, base_y - pane_h - 12))
        front_windows += (
            f'<rect class="drawing-window" x="{x:.1f}" y="{y:.1f}" '
            f'width="{pane_w:.1f}" height="{pane_h:.1f}" '
            f'rx="0" fill="#DCE8E4" stroke="#334E48" stroke-width="1.7"/>'
        )

    # Entrance is deliberately understated and kept clear of the window field.
    door_w = min(42, facade_w * 0.12)
    door_h = min(66, facade_h * 0.34)
    door_x = front_x + (facade_w - door_w) / 2
    door_y = base_y - door_h

    plan_w = 178 + (surface - 514.5) / (808.5 - 514.5) * 62
    plan_h = 78 + (roof - 110.25) / (220.5 - 110.25) * 36
    rotation = [0, 90, 180, 270][orientation - 2]

    with right:
        st.markdown("#### Как выглядит конфигурация")
        st.markdown(f"""
        <div class="surface technical-preview" style="padding:17px 18px 12px">
          <div class="drawing-heading">
            <span class="metric-label">ФАСАД · ОРТОГОНАЛЬНАЯ ПРОЕКЦИЯ</span>
            <span class="drawing-note">УСЛОВНЫЙ МАСШТАБ</span>
          </div>
          <svg class="architectural-svg main-elevation" viewBox="0 0 600 405" width="100%" role="img" aria-label="Условный архитектурный фасад">
            <defs>
              <pattern id="drawingGrid" width="10" height="10" patternUnits="userSpaceOnUse">
                <path d="M 10 0 L 0 0 0 10" fill="none" stroke="#E9EDE9" stroke-width=".55"/>
              </pattern>
            </defs>
            <rect x="1" y="1" width="598" height="403" fill="url(#drawingGrid)" opacity=".55"/>
            <!-- ground and building outline -->
            <line x1="42" y1="{base_y}" x2="558" y2="{base_y}" class="ground-line"/>
            <rect x="{front_x}" y="{front_y:.1f}" width="{facade_w:.1f}" height="{facade_h}" class="building-outline"/>
            <line x1="{front_x}" y1="{front_y:.1f}" x2="{front_x+facade_w:.1f}" y2="{front_y:.1f}" class="edge-line"/>
            {front_windows}
            <rect x="{door_x:.1f}" y="{door_y:.1f}" width="{door_w:.1f}" height="{door_h:.1f}" class="door-outline"/>
            <line x1="{door_x+door_w-7:.1f}" y1="{door_y+door_h*.52:.1f}" x2="{door_x+door_w-4:.1f}" y2="{door_y+door_h*.52:.1f}" class="dimension-tick"/>
            <!-- dimensions -->
            <line x1="55" y1="{front_y:.1f}" x2="55" y2="{base_y}" class="dimension-line"/>
            <line x1="49" y1="{front_y:.1f}" x2="61" y2="{front_y:.1f}" class="dimension-tick"/>
            <line x1="49" y1="{base_y}" x2="61" y2="{base_y}" class="dimension-tick"/>
            <text x="42" y="{(front_y+base_y)/2:.1f}" class="dimension-text" text-anchor="middle" transform="rotate(-90 42 {(front_y+base_y)/2:.1f})">{str(height).replace('.', ',')} м</text>
            <line x1="{front_x}" y1="348" x2="{front_x+facade_w:.1f}" y2="348" class="dimension-line"/>
            <line x1="{front_x}" y1="342" x2="{front_x}" y2="354" class="dimension-tick"/>
            <line x1="{front_x+facade_w:.1f}" y1="342" x2="{front_x+facade_w:.1f}" y2="354" class="dimension-tick"/>
            <text x="{front_x+facade_w/2:.1f}" y="366" class="dimension-text" text-anchor="middle">условная ширина фасада</text>
            <text x="300" y="393" class="view-caption" text-anchor="middle">ВИД СПЕРЕДИ · {distribution_label.upper()}</text>
          </svg>
          <div class="drawing-meta">
            <span>Высота: {str(height).replace('.', ',')} м</span>
            <span>Доля остекления: {int(glazing*100)}%</span>
            <span>{distribution_label}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.write("")
        view1, view2 = st.columns(2, gap="medium")
        with view1:
            side_x = (270 - side_w) / 2
            side_top = 210 - facade_h * 0.72
            side_panes = ""
            # Side projection uses its own local coordinates, never front-view coordinates.
            side_count = max(1, min(3, count // 2))
            side_pw = min(38, max(0, pane_w * 0.55))
            side_ph = min(62, max(0, pane_h * 0.55))
            for idx in range(side_count):
                sx = side_x + (idx + 1) * side_w / (side_count + 1) - side_pw / 2
                sy = side_top + facade_h * 0.34
                side_panes += f'<rect class="drawing-window" x="{sx:.1f}" y="{sy:.1f}" width="{side_pw:.1f}" height="{side_ph:.1f}" rx="0"/>'
            st.markdown(f"""
            <div class="surface technical-preview small-projection" style="padding:13px">
              <div class="metric-label">БОКОВОЙ ФАСАД</div>
              <svg class="architectural-svg" viewBox="0 0 270 270" width="100%" role="img" aria-label="Условный боковой фасад">
                <line x1="14" y1="210" x2="256" y2="210" class="ground-line"/>
                <rect x="{side_x:.1f}" y="{side_top:.1f}" width="{side_w:.1f}" height="{facade_h*.72:.1f}" class="building-outline"/>
                {side_panes}
                <line x1="{side_x:.1f}" y1="{side_top:.1f}" x2="{side_x+side_w:.1f}" y2="{side_top:.1f}" class="edge-line"/>
                <text x="135" y="248" class="view-caption" text-anchor="middle">ПРОЕКЦИЯ СБОКУ</text>
              </svg>
            </div>
            """, unsafe_allow_html=True)
        with view2:
            plan_x = (270 - plan_w) / 2
            plan_y = (210 - plan_h) / 2 + 5
            st.markdown(f"""
            <div class="surface technical-preview small-projection" style="padding:13px">
              <div class="metric-label">ПЛАН · ВИД СВЕРХУ</div>
              <svg class="architectural-svg" viewBox="0 0 270 270" width="100%" role="img" aria-label="Условный план здания сверху">
                <rect x="{plan_x:.1f}" y="{plan_y:.1f}" width="{plan_w:.1f}" height="{plan_h:.1f}" class="building-outline"/>
                <line x1="135" y1="20" x2="135" y2="52" class="dimension-line" transform="rotate({rotation} 135 135)"/>
                <path d="M135 14 L129 26 L141 26 Z" fill="#334E48" transform="rotate({rotation} 135 135)"/>
                <text x="135" y="248" class="view-caption" text-anchor="middle">ОРИЕНТАЦИЯ · {orientation_label.upper()}</text>
              </svg>
            </div>
            """, unsafe_allow_html=True)
        st.caption("Проекции построены как наглядная схема по входным параметрам. Они не являются рабочим чертежом и не восстанавливают точную геометрию здания.")
    st.write("")
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    if st.button("Сохранить эту конфигурацию", use_container_width=True):
        st.session_state.current_building = {
            "Компактность здания": compact, "Площадь поверхности, м²": surface,
            "Площадь стен, м²": wall, "Площадь крыши, м²": roof,
            "Высота здания, м": height, "Ориентация здания": orientation,
            "Доля остекления": glazing, "Распределение остекления": distribution
        }
        st.success("Конфигурация сохранена в текущем сеансе.")
    if "current_building" in st.session_state:
        st.markdown("#### Сохранённые характеристики")
        st.dataframe(pd.DataFrame([st.session_state.current_building]), use_container_width=True, hide_index=True)

elif page == "Сравнение вариантов":
    page_header("СРАВНЕНИЕ ПРОЕКТОВ", "Сравните варианты здания", "Сопоставляйте размеры, форму и характеристики окон в нескольких сохранённых конфигурациях.")
    st.markdown('<div class="info-strip">Таблица показывает только введённые характеристики. Без обученной модели приложение не ранжирует варианты по энергоэффективности.</div>', unsafe_allow_html=True)
    if "current_building" in st.session_state:
        if st.button("Добавить текущую конфигурацию в сравнение"):
            st.session_state.variants.append(dict(st.session_state.current_building))
            st.toast("Вариант добавлен")
    else:
        st.caption("Сначала создайте конфигурацию на странице «Прогноз нагрузки».")
    if st.session_state.variants:
        st.markdown("#### Сохранённые варианты")
        names = [f"Вариант {i+1}" for i in range(len(st.session_state.variants))]
        table = pd.DataFrame(st.session_state.variants, index=names)
        st.dataframe(table, use_container_width=True)
        x_axis = st.selectbox("Параметр для графика", list(table.columns), index=0)
        chart = pd.DataFrame({ "Вариант":names, x_axis:table[x_axis].values }).set_index("Вариант")
        st.bar_chart(chart)
        if st.button("Очистить список вариантов"):
            st.session_state.variants = []
            st.rerun()
    else:
        st.markdown('<div class="surface"><div class="param-title">Пока нет сохранённых вариантов</div><div class="param-desc">Создайте конфигурацию на странице прогноза и добавьте её сюда для сравнения.</div></div>', unsafe_allow_html=True)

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
        ("Площадь окон", "Какая часть фасада занята остеклением", "Окна отличаются от стен по теплоизоляционным свойствам и пропускают солнечное излучение. Поэтому важны и их площадь, и характеристики."),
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
        ["X7","Площадь остекления","Доля остекления"],
        ["X8","Распределение остекления","Категориальный код схемы размещения окон"],
    ], columns=["Код в исходных данных","Название для пользователя","Смысл"])
    st.dataframe(tech, use_container_width=True, hide_index=True)
    st.markdown("### Ограничения")
    st.markdown("""
    - Данные синтетические: они получены моделированием, а не обследованием реальных объектов.
    - Набор охватывает ограниченный набор геометрий и сценариев.
    - В нём нет полного описания климата, материалов, качества утепления, вентиляции и режима эксплуатации.
    - Поэтому прогноз модели будет предварительной оценкой в рамках обучающих данных, а не заменой инженерного расчёта.
    """)
    st.markdown('<div class="info-strip">Перед публикацией прогнозов необходимо проверить качество модели на отложенной выборке, документировать диапазоны применимости и не выдавать оценку за гарантированный результат для реального здания.</div>', unsafe_allow_html=True)

elif page == "Оптимизация":
    page_header("ИССЛЕДОВАНИЕ КОНФИГУРАЦИЙ", "Поиск энергоэффективных решений", "Модуль для последующего поиска допустимых сочетаний параметров здания.")
    st.markdown('<div class="surface"><div class="eyebrow">МОДУЛЬ В РАЗРАБОТКЕ</div><div class="param-title" style="font-size:21px">Оптимизация станет доступна после обучения модели</div><div class="param-desc">Планируется использовать обученную модель как приближённую функцию для оценки вариантов. Поиск будет ограничен диапазонами и согласованными комбинациями исходного набора данных.</div></div>', unsafe_allow_html=True)
    st.write("")
    st.markdown("**Что появится после подключения модели**")
    st.markdown("- Генерация допустимых конфигураций здания.\n- Оценка прогнозируемой нагрузки на отопление.\n- Сравнение лучших вариантов и просмотр исходных параметров.")
