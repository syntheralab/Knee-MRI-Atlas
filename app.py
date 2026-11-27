from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

TEXT, PINK, PURPLE, LILAC = "#5B3A70", "#E8649F", "#9B72CF", "#E6D5F5"
SCALE = [[0, "#D9C6F2"], [0.5, "#C58BE0"], [1, "#E8438F"]]
SLOT_NAMES = ["Sagittal FS", "Coronal FS", "Axial FS", "Sagittal", "Coronal", "Axial"]

# Illustrative marker position of each finding on the schematic knee: (side, front-back, height)
SPOTS = {
    "ACL": (0.0, -0.15, 0.45), "MCL": (1.15, 0.0, 0.25),
    "Medial Meniscus": (0.85, -0.45, 0.25), "Lateral Meniscus": (-0.85, -0.45, 0.25),
    "Medial OA": (0.65, -0.65, 0.75), "Lateral OA": (-0.65, -0.65, 0.75),
    "PF OA": (0.0, -1.1, 0.85), "Effusion": (0.4, -0.65, 1.5),
    "Synovitis": (-0.5, -0.55, 1.45), "Baker's": (0.25, 0.95, 0.4),
    "Contusion": (-0.65, 0.35, -0.45), "Fracture": (0.0, -0.55, -1.1),
}
GROUPS = {
    "Ligament": ["ACL", "MCL"], "Meniscus": ["Medial Meniscus", "Lateral Meniscus"],
    "Osteoarthritis": ["Medial OA", "Lateral OA", "PF OA"],
    "Others": ["Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"],
}

st.set_page_config(page_title="Knee MRI Atlas", layout="wide")
st.markdown(f"""<style>
.hero {{background:linear-gradient(120deg,#F7A8C8,#B79CED);border-radius:28px;padding:26px 32px;color:white}}
.hero h1 {{color:white;margin:0;padding:0}}
.bubble {{background:white;border:2px solid {LILAC};border-radius:24px;padding:16px;text-align:center}}
.bubble b {{font-size:34px;color:{PINK}}}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load_results(path, modified):
    with np.load(path) as data:
        labels = [str(v) for v in data["labels"]]
        probs = data["probs"].astype(float)
        volumes = {int(k.split("_")[1]): data[k] for k in data.files if k.startswith("slot_")}
        synthetic = bool(data["synthetic"])
    return labels, probs, volumes, synthetic


def polish(fig, height):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_color=TEXT, margin=dict(l=10, r=10, t=40, b=10))
    return fig


# ---------- Schematic knee shapes ----------
def surface(x, y, z, color, opacity):
    return go.Surface(x=x, y=y, z=z, surfacecolor=np.zeros_like(z), showscale=False, opacity=opacity,
                      colorscale=[[0, color], [1, color]], hoverinfo="skip")


def ellipsoid(centre, radii, color="#EADCF0", opacity=0.35):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 30), np.linspace(0, np.pi, 20))
    return surface(centre[0] + radii[0] * np.cos(u) * np.sin(v),
                   centre[1] + radii[1] * np.sin(u) * np.sin(v),
                   centre[2] + radii[2] * np.cos(v), color, opacity)


def tube(x0, y0, z0, z1, r0, r1):
    u, t = np.meshgrid(np.linspace(0, 2 * np.pi, 30), np.linspace(0, 1, 10))
    r = r0 + (r1 - r0) * t
    return surface(x0 + r * np.cos(u), y0 + r * np.sin(u), z0 + (z1 - z0) * t, "#EADCF0", 0.35)


def ring(cx):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 30), np.linspace(0, 2 * np.pi, 12))
    r = 0.34 + 0.09 * np.cos(v)
    return surface(cx + r * np.cos(u), 1.25 * r * np.sin(u), 0.27 + 0.07 * np.sin(v), "#F28DBB", 0.8)


def band(points, color):
    x, y, z = zip(*points)
    return go.Scatter3d(x=x, y=y, z=z, mode="lines", line=dict(color=color, width=12), hoverinfo="skip")


def knee_figure(scores, selected):
    fig = go.Figure([
        tube(0, 0.05, 0.9, 2.5, 0.52, 0.34),                      # femur shaft
        ellipsoid((0.45, 0, 0.8), (0.46, 0.56, 0.42)),            # medial condyle
        ellipsoid((-0.45, 0, 0.8), (0.46, 0.56, 0.42)),           # lateral condyle
        ellipsoid((0, 0, -0.02), (0.98, 0.7, 0.22)),              # tibial plateau
        tube(0, 0.05, -2.0, -0.05, 0.3, 0.62),                    # tibia shaft
        tube(-0.85, 0.35, -2.0, -0.3, 0.12, 0.16),                # fibula
        ellipsoid((0, -0.78, 0.85), (0.3, 0.15, 0.36), "#D9C6F2", 0.55),  # patella
        ring(0.46), ring(-0.46),                                  # menisci
        band([(0.1, -0.2, 0.12), (-0.18, 0.2, 0.75)], PINK),      # ACL
        band([(0.9, 0, -0.55), (1.02, 0, 0.25), (0.88, 0, 0.95)], PURPLE),  # MCL
    ])
    names = list(scores.index)
    x, y, z = zip(*(SPOTS[n] for n in names))
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=z, mode="markers",
        customdata=[f"{n}: {scores[n]:.1%}" for n in names], hovertemplate="%{customdata}<extra></extra>",
        marker=dict(size=[12 + 34 * scores[n] for n in names], color=scores.values, cmin=0, cmax=1,
                    colorscale=SCALE, line=dict(color=TEXT, width=1),
                    colorbar=dict(title="Score", tickformat=".0%", len=0.6))))
    sx, sy, sz = SPOTS[selected]
    fig.add_trace(go.Scatter3d(x=[sx], y=[sy], z=[sz], mode="markers", hoverinfo="skip",
                               marker=dict(size=22 + 34 * scores[selected], symbol="circle-open",
                                           color=TEXT, line=dict(width=4))))
    fig.add_trace(go.Scatter3d(x=[sx], y=[sy], z=[sz + 0.42], mode="text", hoverinfo="skip",
                               text=[f"<b>{selected} {scores[selected]:.1%}</b>"],
                               textfont=dict(size=16, color=TEXT)))
    hidden = dict(visible=False)
    fig.update_layout(showlegend=False, uirevision="knee",
                      scene=dict(xaxis=hidden, yaxis=hidden, zaxis=hidden, aspectmode="data",
                                 camera=dict(eye=dict(x=0.7, y=-1.7, z=0.35))))
    return polish(fig, 650)


# ---------- Data ----------
path = Path(__file__).parent / "knee_results.npz"
if not path.exists():
    st.error("knee_results.npz not found. Run the export cell in your notebook first.")
    st.stop()
labels, probs, volumes, synthetic = load_results(str(path), path.stat().st_mtime)
folds = pd.DataFrame(probs.T, index=labels, columns=[f"Fold {i}" for i in range(len(probs))])
scores = folds.mean(axis=1)

note = ("Demo with synthetic data. " if synthetic else "") + "Not a medical diagnosis."
st.markdown(f"<div class='hero'><h1>Knee MRI Atlas</h1>Explore 12 predicted findings on a 3D knee. "
            f"<br><small>{note}</small></div>", unsafe_allow_html=True)
st.write("")
tab_knee, tab_mri, tab_rank = st.tabs(["3D Knee Map", "MRI Cube", "Ranking"])

# ---------- Tab 1: knee map ----------
with tab_knee:
    selected = st.pills("Pick a finding", labels, default=scores.idxmax()) or scores.idxmax()
    left, right = st.columns([2.3, 1])
    with left:
        st.plotly_chart(knee_figure(scores, selected))
        st.caption("Drag to rotate. The knee is a schematic: marker positions are illustrative "
                   "and the model does not locate anything.")
    with right:
        rank = int(scores.rank(ascending=False, method="min")[selected])
        st.markdown(f"<div class='bubble'>{selected}<br><b>{scores[selected]:.1%}</b><br>"
                    f"rank {rank} of {len(scores)}</div>", unsafe_allow_html=True)
        threshold = st.slider("Threshold", 0.0, 1.0, 0.2, 0.01)
        if scores[selected] >= threshold:
            st.warning("Above the threshold")
        else:
            st.success("Below the threshold")
        row = folds.loc[selected]
        fig = go.Figure(go.Scatter(x=row.values, y=row.index, mode="markers+text",
                                   text=[f"{v:.1%}" for v in row], textposition="top center",
                                   marker=dict(size=22, color=[PINK, PURPLE, "#F5A9C9"])))
        fig.update_layout(title="Model agreement", xaxis=dict(range=[0, 1], tickformat=".0%"),
                          yaxis=dict(range=[-0.5, len(row) - 0.2]))
        st.plotly_chart(polish(fig, 300))

# ---------- Tab 2: MRI cube ----------
with tab_mri:
    chosen = {p: (p if p in volumes else p + 3) for p in range(3) if p in volumes or p + 3 in volumes}
    shown = st.pills("Planes", [SLOT_NAMES[s] for s in chosen.values()], selection_mode="multi",
                     default=[SLOT_NAMES[s] for s in chosen.values()])
    depth_percent = {}
    for column, (plane, slot) in zip(st.columns(len(chosen)), chosen.items()):
        depth_percent[plane] = column.slider(f"{SLOT_NAMES[slot]} depth (%)", 0, 100, 50)
    fig = go.Figure()
    for plane, slot in chosen.items():
        if SLOT_NAMES[slot] not in shown:
            continue
        vol = volumes[slot]
        k = round(depth_percent[plane] / 100 * (len(vol) - 1))
        image = vol[k][::2, ::2]
        a, b = np.meshgrid(np.linspace(0, 1, image.shape[1]), np.linspace(0, 1, image.shape[0]))
        d = np.full(image.shape, k / max(len(vol) - 1, 1))
        x, y, z = [(d, a, 1 - b), (a, d, 1 - b), (a, b, 1 - d)][plane]
        fig.add_trace(go.Surface(x=x, y=y, z=z, surfacecolor=image, cmin=0, cmax=255, showscale=False,
                                 colorscale=[[0, "#1F1029"], [0.5, "#9B72CF"], [1, "#FFE4F0"]],
                                 name=SLOT_NAMES[slot], hoverinfo="name"))
    hidden = dict(visible=False, range=[0, 1])
    fig.update_layout(uirevision="mri", scene=dict(xaxis=hidden, yaxis=hidden, zaxis=hidden,
                                                   aspectmode="cube"))
    st.plotly_chart(polish(fig, 650))
    st.caption("Drag to rotate, scroll to zoom. Plane positions are schematic.")

# ---------- Tab 3: ranking ----------
with tab_rank:
    table = pd.DataFrame({"Finding": labels, "Score": scores.values,
                          "Group": [g for n in labels for g, members in GROUPS.items() if n in members]})
    left, right = st.columns(2)
    with left:
        fig = px.sunburst(table, path=["Group", "Finding"], values="Score", color="Score",
                          color_continuous_scale=SCALE, range_color=[0, 1], title="Scores by group")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(polish(fig, 500))
    with right:
        ranked = table.sort_values("Score")
        fig = go.Figure(go.Scatter(x=ranked["Score"], y=ranked["Finding"], mode="markers",
                                   marker=dict(size=18, color=ranked["Score"], cmin=0, cmax=1,
                                               colorscale=SCALE)))
        for name, value in zip(ranked["Finding"], ranked["Score"]):
            fig.add_shape(type="line", x0=0, x1=value, y0=name, y1=name, layer="below",
                          line=dict(color=LILAC, width=5))
        fig.update_layout(title="Ranking", xaxis=dict(range=[0, 1], tickformat=".0%"))
        st.plotly_chart(polish(fig, 500))
    st.download_button("Download CSV", folds.assign(Average=scores).to_csv(index_label="Finding"),
                       "knee_predictions.csv", "text/csv")
