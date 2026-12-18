"""
Run with:   streamlit run app.py
     
"""

import sys
from pathlib import Path

# locate Sol/ from the notebook directory (notebooks/PTx/) or the repo root
here = Path.cwd().resolve()
for candidate in [here, *here.parents]:
    if (candidate / "src" / "har").is_dir():
        SOL_ROOT = candidate
        break
else:
    raise RuntimeError("Sol/src/har not found; run the notebook from the repository")
sys.path.insert(0, str(SOL_ROOT / "src"))
print("Sol root:", SOL_ROOT)


import html as _html
import inspect

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from har.data import load_wisdm, parse_summary,load_raw_wisdm,make_windows

ORDER = ["Sitting", "Downstairs", "Jogging", "Upstairs", "Walking", "Standing"]

# Base pastel palette (from the colour card): butter, baby blue, blush pink.
BUTTER, SKY, BLUSH = "#FFE9B7", "#CAE1E9", "#FFD8E5"

THEMES = {
    "Light": {
        "scheme": "light",
        "bg": "#FFFAF2", "side": SKY, "surface": "#FFFFFF", "input": "#FFFFFF",
        "text": "#3A3550", "muted": "#7A7490", "line": "#EAD9E0", "shadow": "rgba(120,90,130,.10)",
        "accent": BLUSH, "accent_soft": "#FFEBF2", "zebra": "#FFF8EC", "on_accent": "#3A3550",
        "hero": f"linear-gradient(120deg, {BUTTER} 0%, {BLUSH} 52%, {SKY} 100%)",
        "plot": "#FFFFFF", "grid": "#F1E6EB",
        # deeper tones of the palette so lines stay readable on white
        "x": "#E0568A", "y": "#E8A12E", "z": "#4A9CC0", "bar": "#E0568A",
        "cycle": ["#E0568A", "#4A9CC0", "#E8A12E", "#8E7CC3", "#4FB391",
                  "#F28B6B", "#6C8EBF", "#C06C9C", "#9AA84B", "#7F7F95"],
    },
    "Dark": {
        # calm ink-blue neutrals; the pastels are used only as accents
        "scheme": "dark",
        "bg": "#12141B", "side": "#171A23", "surface": "#1B1F2A", "input": "#232837",
        "text": "#EDEFF5", "muted": "#9AA2B7", "line": "#2C3243", "shadow": "rgba(0,0,0,.45)",
        "accent": "#FFB8D1", "accent_soft": "#262B3B", "zebra": "#202533", "on_accent": "#1B1F2A",
        "hero": "linear-gradient(135deg, #222839 0%, #1B1F2A 100%)",
        "plot": "#1B1F2A", "grid": "#2A3042",
        "x": "#FF9EC2", "y": "#FFD98A", "z": "#8FD3EA", "bar": "#FF9EC2",
        "cycle": ["#FF9EC2", "#8FD3EA", "#FFD98A", "#C3B1F2", "#9BE3C3",
                  "#FFB596", "#A9C8F5", "#F0A8DA", "#D3E39A", "#C3C7D6"],
    },
}

st.set_page_config(page_title="Accelerometer Dashboard", page_icon="🍬", layout="wide")

# ---------------------------------------------------------------- theme ----
st.sidebar.header("Appearance")
theme_name = st.sidebar.radio("Theme", list(THEMES), horizontal=True, key="theme")
T = THEMES[theme_name]
chart_h = int(st.sidebar.number_input("Chart height (px)", 300, 1400, 640, step=20,
                                      help="Make charts taller or shorter to fit your screen."))
AXIS_COLORS = {"X": T["x"], "Y": T["y"], "Z": T["z"]}
PALETTE = T["cycle"]

_vars = {k: T[k] for k in ("bg", "side", "surface", "input", "text", "muted", "line", "shadow",
                           "accent", "zebra", "hero")}
_vars.update({"accent-soft": T["accent_soft"], "on-accent": T["on_accent"],
              "butter": BUTTER, "sky": SKY, "blush": BLUSH})
CSS_VARS = ":root{color-scheme:" + T["scheme"] + ";" + "".join(
    f"--{k}:{v};" for k, v in _vars.items()) + "}"


# ---------------------------------------------------------------- theme ----


STATIC_CSS = """
html{font-size:17px !important;}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--bg);color:var(--text);}
[data-testid="stHeader"],[data-testid="stToolbar"]{background:transparent;}
[data-testid="stSidebar"],[data-testid="stSidebar"]>div{background:var(--side);}
[data-testid="stSidebar"]{border-right:1px solid var(--line);}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp label,.stApp p,.stApp li,
[data-testid="stMarkdownContainer"],[data-testid="stWidgetLabel"] *,
[data-testid="stSidebar"] *{color:var(--text);}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{color:var(--muted);}
.block-container{padding:1.4rem 2rem 2rem 2rem;max-width:1800px;}

/* hero banner + stat pills */
.hero{position:relative;overflow:hidden;background:var(--hero);border:1px solid var(--line);
      border-radius:22px;padding:1.2rem 1.6rem;margin-bottom:1rem;box-shadow:0 8px 24px var(--shadow);}
.hero::before{content:"";position:absolute;left:0;top:0;right:0;height:5px;
      background:linear-gradient(90deg,var(--butter),var(--blush),var(--sky));}
.hero-row{display:flex;justify-content:space-between;align-items:center;gap:1rem;flex-wrap:wrap;}
.hero h1{margin:0;padding:0;font-size:1.8rem;color:var(--text);}
.hero p{margin:.2rem 0 0 0;color:var(--text);opacity:.75;}
.pills{display:flex;gap:.6rem;flex-wrap:wrap;}
.pill{background:var(--surface);color:var(--text);border:1px solid var(--line);
      border-radius:999px;padding:.35rem 1rem;font-weight:600;font-size:.9rem;}
.pill i{display:inline-block;width:.65rem;height:.65rem;border-radius:50%;margin-right:.5rem;}

/* tabs */
button[data-baseweb="tab"]{background:transparent;color:var(--muted);font-weight:600;
      font-size:1.02rem;border-radius:14px 14px 0 0;padding:.6rem 1.2rem;}
button[data-baseweb="tab"] *{color:inherit;}
button[data-baseweb="tab"][aria-selected="true"]{background:var(--accent-soft);color:var(--text);}
div[data-baseweb="tab-highlight"]{background:var(--accent)!important;height:3px;}
div[data-baseweb="tab-border"]{background:var(--line)!important;}

/* inputs: select, number, text */
/* inputs: select, number, text */
[data-baseweb="select"] div,[data-baseweb="input"],[data-baseweb="input"] div,
[data-baseweb="base-input"],[data-baseweb="base-input"] input,
[data-testid="stNumberInput"] input,[data-testid="stTextInput"] input{
      background:var(--input)!important;color:var(--text)!important;border-color:var(--line)!important;}
[data-baseweb="select"] *{color:var(--text)!important;}
[data-baseweb="select"] > div,[data-baseweb="input"]{border:1px solid var(--line)!important;border-radius:12px;}
[data-baseweb="select"] svg,[data-testid="stNumberInput"] svg{fill:var(--muted)!important;color:var(--muted)!important;}
[data-testid="stNumberInput"] button{background:var(--input)!important;border-color:var(--line)!important;}
[data-baseweb="select"] input{caret-color:var(--text);}
/* dropdown menus (rendered in a portal outside the select) */
[data-baseweb="popover"] *{background-color:transparent!important;color:var(--text)!important;}
[data-baseweb="popover"],[data-baseweb="popover"]>div{background-color:var(--surface)!important;}
[data-baseweb="popover"]>div{border:1px solid var(--line);border-radius:12px;
      box-shadow:0 10px 28px var(--shadow);}
[data-baseweb="popover"] li:hover,[data-baseweb="popover"] li[aria-selected="true"]{
      background-color:var(--accent-soft)!important;}
/* multiselect tags */
span[data-baseweb="tag"]{background:var(--accent)!important;border-radius:10px;}
span[data-baseweb="tag"] *{color:var(--on-accent)!important;background:transparent!important;}c

/* radio buttons */
label[data-baseweb="radio"]>div:first-child{background-color:var(--input)!important;
      border-color:var(--muted)!important;}
label[data-baseweb="radio"]:has(input:checked)>div:first-child{background-color:var(--accent)!important;
      border-color:var(--accent)!important;}





/* chart cards */
[data-testid="stPlotlyChart"]{background:var(--surface);border:1px solid var(--line);
      border-radius:20px;padding:.6rem;box-shadow:0 6px 18px var(--shadow);margin-bottom:.4rem;}

/* tables */
.pt-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:18px;
      background:var(--surface);box-shadow:0 6px 18px var(--shadow);margin:.3rem 0.3rem 1.2rem 0.3rem;}
table.pt{width:100%;border-collapse:separate;border-spacing:0;color:var(--text);
      font-size:clamp(.92rem,1.05vw,1.1rem);font-variant-numeric:tabular-nums;}
table.pt th,table.pt td{padding: 1rem 1rem;text-align:right;white-space:nowrap;
      border-bottom:1px solid var(--line);}
table.pt thead th{background:var(--accent-soft);color:var(--text);font-weight:700;}
table.pt thead tr:first-child th{border-bottom:none;}
table.pt thead tr:first-child th.grp{text-align:center;border-bottom:3px solid var(--c);}
table.pt .gs{border-left:1px solid var(--line);}
table.pt thead th.rl,table.pt tbody th.rl{text-align:left;position:sticky;left:0;}
table.pt tbody th.rl{background:var(--surface);color:var(--text);font-weight:700;}
table.pt tbody tr:nth-child(even) td,table.pt tbody tr:nth-child(even) th.rl{background:var(--zebra);}
table.pt tbody tr:hover td,table.pt tbody tr:hover th.rl{background:var(--accent-soft);}
table.pt tbody tr:last-child td,table.pt tbody tr:last-child th{border-bottom:none;}
"""
st.markdown(f"<style>{CSS_VARS}{STATIC_CSS}</style>", unsafe_allow_html=True)

_PLOTLY_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters


def show(fig):
    """Show a Plotly figure full-width, whatever the Streamlit version."""
    if _PLOTLY_HAS_WIDTH:
        st.plotly_chart(fig, width="stretch", theme=None)
    else:
        st.plotly_chart(fig, use_container_width=True, theme=None)


def id_key(v):
    """Sort participant ids numerically even when they are stored as strings."""
    s = str(v).strip()
    try:
        return (0, float(s), s)
    except ValueError:
        return (1, 0.0, s)


# ----------------------------------------------------------------- data ----
@st.cache_data(show_spinner="Loading data...")
def load_frame(path) -> pd.DataFrame:
    return load_raw_wisdm()


@st.cache_resource(show_spinner="Creating windows...")
def build_windows(path: str, window_size: int, step_size: int):
    frame = load_frame(path)
    ws = make_windows(frame, window_size=window_size, step_size=step_size)
    pairs = frame[["activity", "activity_code"]].drop_duplicates()
    code_to_name = {int(c): str(n) for n, c in zip(pairs["activity"], pairs["activity_code"])}
    subjects = np.asarray(ws.subjects).astype(str)  # one consistent string array
    return ws, code_to_name, subjects


def window_indices(user, code):
    return np.where((SUBJ == str(user)) & (ws.labels == code))[0]


def get_window(user, code, k=0):
    idx = window_indices(user, code)
    if len(idx) == 0:
        return None, None
    i = idx[min(k, len(idx) - 1)]
    t = np.linspace(0, ws.end_time[i] - ws.start_time[i], ws.window_size)
    return ws.X[i], t


def users_with(code):
    return sorted(set(SUBJ[ws.labels == code].tolist()), key=id_key)


def summarize(X):
    """X has shape (n_windows, window_size, 3)."""
    flat = X.reshape(-1, 3).astype(float)
    mag = np.linalg.norm(flat, axis=1)
    out = {"Windows": X.shape[0]}
    for j, a in enumerate("XYZ"):
        out[f"{a} mean"] = flat[:, j].mean()
        out[f"{a} std"] = flat[:, j].std()
        out[f"{a} min"] = flat[:, j].min()
        out[f"{a} max"] = flat[:, j].max()
    out["Magnitude mean"] = mag.mean()
    out["Magnitude std"] = mag.std()
    return out


def stats_table(rows: dict, first_col: str, show_windows: bool = True):
    """Render summary statistics as one themed table with grouped headers (no empty rows)."""
    groups = [("X", ("mean", "std", "min", "max"), AXIS_COLORS["X"]),
              ("Y", ("mean", "std", "min", "max"), AXIS_COLORS["Y"]),
              ("Z", ("mean", "std", "min", "max"), AXIS_COLORS["Z"]),
              ("Magnitude", ("mean", "std"), PALETTE[3])]
    head1 = f'<th rowspan="2" class="rl">{_html.escape(first_col)}</th>'
    if show_windows:
        head1 += '<th rowspan="2">Windows</th>'
    head2 = ""
    for name, subs, color in groups:
        head1 += f'<th colspan="{len(subs)}" class="grp gs" style="--c:{color}">{name}</th>'
        head2 += "".join(f'<th class="gs">{s}</th>' if i == 0 else f"<th>{s}</th>"
                         for i, s in enumerate(subs))
    body = ""
    for label, X in rows.items():
        s = summarize(X)
        cells = f'<th class="rl">{_html.escape(str(label))}</th>'
        if show_windows:
            cells += f'<td>{s["Windows"]}</td>'
        for name, subs, _ in groups:
            for i, sub in enumerate(subs):
                cls = ' class="gs"' if i == 0 else ""
                cells += f"<td{cls}>{s[f'{name} {sub}']:.2f}</td>"
        body += f"<tr>{cells}</tr>"
    table = (f'<table class="pt"><thead><tr>{head1}</tr><tr>{head2}</tr></thead>'
             f"<tbody>{body}</tbody></table>")
    st.markdown(f'<div class="pt-wrap">{table}</div>', unsafe_allow_html=True)


# def style(fig, height=None, top=60, legend_y=1.02):
#     grid = dict(gridcolor=T["grid"], zerolinecolor=T["grid"], linecolor=T["grid"],
#                 tickfont=dict(color=T["muted"]))
#     fig.update_layout(
#         height=height or chart_h, margin=dict(l=10, r=10, t=top, b=10),
#         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=T["plot"],
#         font=dict(color=T["text"], size=14, family="Inter, Segoe UI, system-ui, sans-serif"),
#         title_font=dict(size=19), title_x=0.01,
#         legend=dict(orientation="h", yanchor="bottom", y=legend_y, xanchor="right", x=1),
#         hovermode="x unified",
#         hoverlabel=dict(bgcolor=T["surface"], font_color=T["text"], bordercolor=T["line"]),
#     )
#     fig.update_xaxes(**grid)
#     fig.update_yaxes(**grid)
#     fig.update_annotations(font_color=T["text"], font_size=15)
#     return fig

def style(fig, height=None, top=60, legend_y=1.02):
    grid = dict(
        gridcolor=T["grid"],
        zerolinecolor=T["grid"],
        linecolor=T["line"],
        tickfont=dict(color=T["muted"]),
        automargin=True
    )

    fig.update_layout(
        height=height or chart_h,

        # Increased bottom margin to prevent X-axis labels from being clipped
        margin=dict(l=65, r=20, t=top, b=85),

        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=T["plot"],

        font=dict(
            color=T["text"],
            size=14,
            family="Inter, Segoe UI, system-ui, sans-serif"
        ),

        title_font=dict(size=19),
        title_x=0.01,

        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=legend_y,
            xanchor="right",
            x=1
        ),

        hovermode="x unified",

        hoverlabel=dict(
            bgcolor=T["surface"],
            font_color=T["text"],
            bordercolor=T["line"]
        )
    )

    fig.update_xaxes(
        **grid,
        title_standoff=18
    )

    fig.update_yaxes(
        **grid,
        title_standoff=15
    )

    fig.update_annotations(
        font_color=T["text"],
        font_size=15
    )

    return fig


# -------------------------------------------------------------- sidebar ----
st.sidebar.header("Data")
path = st.sidebar.text_input("Data file (.csv or .parquet)", "raw_frame.csv")
window_size = int(st.sidebar.number_input("Window size (samples)", 10, 500, 51, step=1))
overlap = int(st.sidebar.number_input("Window overlap (%)", 0, 90, 0, step=10,
                                      help="0 = windows do not overlap. A higher overlap creates "
                                           "more windows per participant and activity."))
step_size = max(1, round(window_size * (1 - overlap / 100)))
st.sidebar.caption(f"Step between windows: {step_size} samples")

try:
    ws, code_to_name, SUBJ = build_windows(path, window_size, step_size)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load data: {exc}")
    st.stop()

present_codes = set(ws.labels.tolist())
name_to_code = {n: c for c, n in code_to_name.items() if c in present_codes}
names = sorted(name_to_code, key=lambda n: ORDER.index(n.title()) if n.title() in ORDER else 99)
all_users = sorted(set(SUBJ.tolist()), key=id_key)

# ----------------------------------------------------------------- hero ----
st.markdown(
    f"""<div class="hero"><div class="hero-row">
      <div><h1>Accelerometer signals dashboard</h1>
      <p>Explore X, Y, Z signals, compare activities and participants, and read summary statistics.</p></div>
      <div class="pills">
        <span class="pill"><i style="background:var(--blush)"></i>{len(all_users)} participants</span>
        <span class="pill"><i style="background:var(--butter)"></i>{len(names)} activities</span>
        <span class="pill"><i style="background:var(--sky)"></i>{len(ws.X):,} windows &middot; {window_size} samples</span>
      </div></div></div>""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(["Signal explorer", "Compare activities",
                                  "Compare participants", "Statistics"])

# ----------------------------------------------------------- tab 1 ---------
with tab1:
    c0, c1, c2 = st.columns([1, 1, 1])
    act = c0.selectbox("Activity", names, key="act1")
    code = name_to_code[act]
    user = c1.selectbox("Participant", users_with(code), key="user1")
    n_win = len(window_indices(user, code))
    if n_win > 1:
        k = int(c2.number_input(f"Window number (1 to {n_win})", min_value=1, max_value=n_win,
                                value=1, step=1, key=f"win1_{act}_{user}_{window_size}_{step_size}")) - 1
    else:
        k = 0
        c2.caption("This participant has only one window for this activity.")
    st.caption(f"{n_win} windows available for this participant and activity. "
               "Raise the overlap in the sidebar to create more.")

    sig, t = get_window(user, code, k)
    fig = go.Figure()
    for j, a in enumerate("XYZ"):
        fig.add_trace(go.Scatter(x=t, y=sig[:, j], name=a, line=dict(color=AXIS_COLORS[a], width=2.6)))
    fig.update_layout(title=f"{act} - participant {user} - window {k + 1}/{n_win}",
                      xaxis_title="Time (s)", yaxis_title="Acceleration")
    show(style(fig))
    st.markdown("**Summary of this window**")
    stats_table({f"{act} (window {k + 1})": sig[None]}, "Selection", show_windows=False)

# ----------------------------------------------------------- tab 2 ---------
with tab2:
    c1, c2 = st.columns([1, 2])
    user = c1.selectbox("Participant", all_users, key="user2")
    chosen = c2.multiselect("Activities", names, default=names, key="acts2")
    c3, c4 = st.columns([1, 1])
    mode = c3.selectbox("Layout", ["Grid (one panel per activity)", "Overlay (one axis)"], key="mode2")
    if mode.startswith("Grid"):
        scale = c4.selectbox("Y-axis scale", ["Same for all panels", "Independent per panel"],
                             key="scale2")
    else:
        axis = c4.selectbox("Axis", ["X", "Y", "Z"], key="axis2")

    available = [a for a in chosen if len(window_indices(user, name_to_code[a])) > 0]
    missing = [a for a in chosen if a not in available]
    if missing:
        st.warning(f"Participant {user} has no {window_size}-sample window for: {', '.join(missing)}")

    if available and mode.startswith("Grid"):
        n = len(available)
        cols = n if n <= 3 else (2 if n == 4 else 3)
        rows = int(np.ceil(n / cols))
        fig = make_subplots(rows=rows, cols=cols, subplot_titles=available,
                            shared_yaxes="all" if scale.startswith("Same") else False,
                            horizontal_spacing=0.04, vertical_spacing=0.14)
        for i, a in enumerate(available):
            sig, t = get_window(user, name_to_code[a])
            for j, ax in enumerate("XYZ"):
                fig.add_trace(go.Scatter(x=t, y=sig[:, j], name=ax, legendgroup=ax,
                                         showlegend=(i == 0),
                                         line=dict(color=AXIS_COLORS[ax], width=2.4)),
                              row=i // cols + 1, col=i % cols + 1)
        fig.update_xaxes(title_text="Time (s)")
        fig.update_yaxes(title_text="Acceleration", col=1)
        fig.update_layout(title=f"Participant {user}: all selected activities")
        show(style(fig, height=chart_h if rows <= 2 else int(chart_h * rows / 2), top=100,
                   legend_y=1.0))
    elif available:
        j = "XYZ".index(axis)
        fig = go.Figure()
        for i, a in enumerate(available):
            sig, t = get_window(user, name_to_code[a])
            fig.add_trace(go.Scatter(x=t, y=sig[:, j], name=a,
                                     line=dict(color=PALETTE[i % len(PALETTE)], width=2.6)))
        fig.update_layout(title=f"Axis {axis} - participant {user}",
                          xaxis_title="Time (s)", yaxis_title="Acceleration")
        show(style(fig))

# ----------------------------------------------------------- tab 3 ---------
with tab3:
    c1, c2 = st.columns([1, 2])
    act = c1.selectbox("Activity", names, key="act3")
    code = name_to_code[act]
    options = users_with(code)
    selected = c2.multiselect("Participants", options, default=options[:4], key=f"users3_{act}")
    selected = sorted(selected, key=id_key)
    st.caption("The first window of each participant is shown.")

    if selected:
        fig = make_subplots(rows=1, cols=3, subplot_titles=["X axis", "Y axis", "Z axis"],
                            horizontal_spacing=0.05)
        for i, u in enumerate(selected):
            sig, t = get_window(u, code)
            for j in range(3):
                fig.add_trace(go.Scatter(x=t, y=sig[:, j], name=f"Participant {u}",
                                         legendgroup=str(u), showlegend=(j == 0),
                                         line=dict(color=PALETTE[i % len(PALETTE)], width=2.4)),
                              row=1, col=j + 1)
        fig.update_xaxes(title_text="Time (s)")
        fig.update_yaxes(title_text="Acceleration", col=1)
        fig.update_layout(title=f"{act}: same activity across participants")
        show(style(fig, top=100, legend_y=1.0))
    else:
        st.info("Select at least one participant.")

# ----------------------------------------------------------- tab 4 ---------
with tab4:
    st.subheader("Per activity (one participant)")
    user = st.selectbox("Participant", all_users, key="user4")
    rows = {a: ws.X[(SUBJ == str(user)) & (ws.labels == c)] for a, c in name_to_code.items()}
    rows = {a: X for a, X in rows.items() if len(X)}
    if rows:
        stats_table(rows, "Activity")
        bar = go.Figure(go.Bar(x=list(rows), y=[summarize(X)["Magnitude std"] for X in rows.values()],
                               marker_color=T["bar"]))
        bar.update_layout(title="Signal variability (std of magnitude) by activity",
                          yaxis_title="Std of magnitude")
        show(style(bar, height=max(320, int(chart_h * 0.6))))

    st.subheader("Per participant (one activity)")
    act = st.selectbox("Activity", names, key="act4")
    code = name_to_code[act]
    rows = {u: ws.X[(SUBJ == u) & (ws.labels == code)] for u in users_with(code)}
    stats_table(rows, "Participant")