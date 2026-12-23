from io import BytesIO
from pathlib import Path
import tempfile
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import hilbert
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import streamlit as st

try:
    import segyio

    HAS_SEGYIO = True
except ImportError:
    HAS_SEGYIO = False

try:
    import shap

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

FEATURE_COLS = [
    "amplitude_abs",
    "envelope",
    "rms_energy",
    "variance",
    "zero_crossings",
]

st.set_page_config(
    page_title="Seismic Anomaly Explorer (Uncertainty + SHAP)",
    layout="wide",
)

st.title("Seismic Anomaly Detection, Uncertainty & Explainable ML")
st.caption(
    "Standalone app.py: synthetic/SEG-Y input, Ensemble Isolation Forest uncertainty, and SHAP."
)


def ricker_wavelet(f0: float, dt: float, length: float = 0.128) -> np.ndarray:
    t = np.arange(-length / 2, length / 2, dt)
    pi2 = np.pi**2
    return (1.0 - 2.0 * pi2 * (f0**2) * (t**2)) * np.exp(-pi2 * (f0**2) * (t**2))


def generate_synthetic_seismic(
    n_traces: int = 120,
    n_samples: int = 300,
    dt: float = 0.002,
    f0: float = 28.0,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    wavelet = ricker_wavelet(f0=f0, dt=dt)

    reflectivity = np.zeros((n_samples, n_traces), dtype=np.float32)
    for depth, amp in zip([55, 115, 185, 240], [0.65, -0.8, 0.9, -0.55]):
        reflectivity[depth, :] = amp

    trace_grid, sample_grid = np.meshgrid(
        np.arange(n_traces), np.arange(n_samples)
    )
    anomaly_mask = np.exp(
        -(
            ((trace_grid - int(n_traces * 0.56)) ** 2) / (2 * 7.5**2)
            + ((sample_grid - int(n_samples * 0.52)) ** 2) / (2 * 11.0**2)
        )
    )
    reflectivity += (2.4 * anomaly_mask).astype(np.float32)

    seismic = np.apply_along_axis(
        lambda col: np.convolve(col, wavelet, mode="same"),
        axis=0,
        arr=reflectivity,
    )
    noise = rng.normal(0.0, 0.14, size=seismic.shape).astype(np.float32)
    return seismic + noise


def build_synthetic_segy_bytes(seismic: np.ndarray, dt: float = 0.002) -> bytes | None:
    if not HAS_SEGYIO:
        return None
    n_samples, n_traces = seismic.shape
    spec = segyio.spec()
    spec.ilines = np.arange(1, n_traces + 1, dtype=np.int32)
    spec.xlines = np.arange(1, n_traces + 1, dtype=np.int32)
    spec.samples = (np.arange(n_samples, dtype=np.float32) * dt * 1000.0)
    spec.format = 5  # IEEE float

    with tempfile.NamedTemporaryFile(delete=False, suffix=".sgy") as tmp:
        tmp_path = Path(tmp.name)

    try:
        with segyio.create(str(tmp_path), spec) as f:
            for i in range(n_traces):
                f.trace[i] = seismic[:, i].astype(np.float32)
                f.header[i] = {
                    segyio.TraceField.TRACE_SEQUENCE_LINE: i + 1,
                    segyio.TraceField.CDP: i + 1,
                    segyio.TraceField.TRACE_SAMPLE_COUNT: n_samples,
                    segyio.TraceField.TRACE_SAMPLE_INTERVAL: int(dt * 1_000_000),
                }
        return tmp_path.read_bytes()
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_segy_bytes(file_bytes: bytes, suffix: str = ".sgy") -> np.ndarray:
    if not HAS_SEGYIO:
        raise RuntimeError("segyio is not installed in this environment.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".sgy") as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)

    try:
        with segyio.open(str(tmp_path), "r", ignore_geometry=True) as f:
            data = segyio.tools.collect(f.trace[:]).T.astype(np.float32)
        return data
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def extract_features(data: np.ndarray, window_size: int = 15, step: int = 5) -> pd.DataFrame:
    n_samples, n_traces = data.shape
    envelope = np.abs(hilbert(data, axis=0))
    half_w = window_size // 2

    rows = []
    for t in range(n_traces):
        trace = data[:, t]
        env = envelope[:, t]
        for s in range(half_w, max(half_w + 1, n_samples - half_w), step):
            win = trace[s - half_w : s + half_w]
            if len(win) < 2:
                continue
            rows.append(
                {
                    "trace_idx": t,
                    "sample_idx": s,
                    "amplitude_abs": float(np.abs(trace[s])),
                    "envelope": float(env[s]),
                    "rms_energy": float(np.sqrt(np.mean(win**2))),
                    "variance": float(np.var(win)),
                    "zero_crossings": float(np.sum(np.diff(np.sign(win)) != 0) / len(win)),
                }
            )
    return pd.DataFrame(rows)


def detect_with_uncertainty(
    df: pd.DataFrame,
    contamination: float = 0.05,
    n_members: int = 8,
    subsample_frac: float = 0.85,
):
    """Ensemble bootstrap Isolation Forest for anomaly scores and uncertainty spread."""
    X = df[FEATURE_COLS].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rng = np.random.default_rng(42)
    scores_members = []
    labels_members = []

    n_rows = len(X_scaled)
    sample_size = max(20, int(n_rows * subsample_frac))

    for m in range(n_members):
        member = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=100 + m,
        )
        idx = rng.choice(n_rows, size=min(sample_size, n_rows), replace=False)
        member.fit(X_scaled[idx])

        member_score = -member.decision_function(X_scaled)
        member_anom = (member.predict(X_scaled) == -1).astype(float)

        scores_members.append(member_score)
        labels_members.append(member_anom)

    scores_arr = np.vstack(scores_members)
    labels_arr = np.vstack(labels_members)

    out = df.copy()
    out["anomaly_score"] = scores_arr.mean(axis=0)
    out["uncertainty_std"] = scores_arr.std(axis=0)
    out["consensus_ratio"] = labels_arr.mean(axis=0)
    out["anomaly_label"] = np.where(out["consensus_ratio"] >= 0.5, -1, 1)
    out["priority_score"] = (
        out["anomaly_score"] * out["consensus_ratio"]
    ) / (out["uncertainty_std"] + 1e-3)

    ref_model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
    ).fit(X_scaled)

    if HAS_SHAP:
        sample_n = min(len(X_scaled), 600)
        s_idx = rng.choice(len(X_scaled), size=sample_n, replace=False)
        explainer = shap.TreeExplainer(ref_model)
        shap_vals = explainer.shap_values(X_scaled[s_idx])
        importance = dict(
            zip(FEATURE_COLS, np.round(np.abs(shap_vals).mean(axis=0), 4))
        )
    else:
        anom_mask = out["anomaly_label"].values == -1
        if anom_mask.any() and (~anom_mask).any():
            mean_diff = np.abs(
                X_scaled[anom_mask].mean(axis=0) - X_scaled[~anom_mask].mean(axis=0)
            )
        else:
            mean_diff = np.zeros(len(FEATURE_COLS))
        importance = dict(zip(FEATURE_COLS, np.round(mean_diff, 4)))

    return out, importance


def save_overview_figure(
    data: np.ndarray,
    df: pd.DataFrame,
    importance: dict[str, float],
    source_label: str = "Synthetic",
    out_path: str = "overview.png",
) -> bytes:
    """Render a clean 2x2 benchmark figure and return PNG bytes."""
    anomalies = df[df["anomaly_label"] == -1]
    sorted_imp = dict(sorted(importance.items(), key=lambda item: item[1]))
    attr_label = "Mean |SHAP|" if HAS_SHAP else "Attribution Weight"

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        f"{source_label} 2D SEG-Y Benchmark: Anomaly Detection, Attribution & Uncertainty",
        fontsize=13,
        fontweight="bold",
    )

    lim = max(float(np.std(data) * 2), 1e-6)

    im0 = axes[0, 0].imshow(data, cmap="seismic", aspect="auto", vmin=-lim, vmax=lim)
    axes[0, 0].set_title(f"Raw Seismic Section ({source_label})")
    axes[0, 0].set_xlabel("Trace Index")
    axes[0, 0].set_ylabel("Sample Index")
    plt.colorbar(im0, ax=axes[0, 0], label="Amplitude")

    axes[0, 1].imshow(data, cmap="gray", aspect="auto", alpha=0.85)
    if not anomalies.empty:
        sc1 = axes[0, 1].scatter(
            anomalies["trace_idx"],
            anomalies["sample_idx"],
            c=anomalies["anomaly_score"],
            cmap="hot",
            s=16,
            alpha=0.9,
        )
        plt.colorbar(sc1, ax=axes[0, 1], label="Mean Anomaly Score")
    axes[0, 1].set_title("Ensemble Isolation Forest Anomalies")
    axes[0, 1].set_xlabel("Trace Index")
    axes[0, 1].set_ylabel("Sample Index")

    axes[1, 0].barh(list(sorted_imp.keys()), list(sorted_imp.values()), color="#1f77b4")
    axes[1, 0].set_title(f"Feature Importance ({attr_label})")
    axes[1, 0].set_xlabel(attr_label)

    axes[1, 1].imshow(data, cmap="gray", aspect="auto", alpha=0.75)
    sc2 = axes[1, 1].scatter(
        df["trace_idx"],
        df["sample_idx"],
        c=df["uncertainty_std"],
        cmap="viridis",
        s=12,
        alpha=0.85,
    )
    axes[1, 1].set_title("Epistemic Spread (Ensemble Score Std)")
    axes[1, 1].set_xlabel("Trace Index")
    axes[1, 1].set_ylabel("Sample Index")
    plt.colorbar(sc2, ax=axes[1, 1], label="Score Std")

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    png_bytes = buf.getvalue()

    try:
        Path(out_path).write_bytes(png_bytes)
    except OSError:
        pass

    return png_bytes


with st.sidebar:
    st.header("1. Data Source")
    source_mode = st.radio(
        "Input type",
        ["Synthetic Demo", "Upload SEG-Y (.sgy / .segy)"],
    )
    uploaded = None
    if source_mode == "Upload SEG-Y (.sgy / .segy)":
        uploaded = st.file_uploader("Upload SEG-Y", type=["sgy", "segy"])
    else:
        n_traces = st.slider("Traces", 60, 200, 120, step=20)
        n_samples = st.slider("Samples", 150, 400, 300, step=50)
        f0 = st.slider("Wavelet frequency (Hz)", 15.0, 50.0, 28.0, step=1.0)

    st.header("2. Model & Uncertainty Settings")
    window_size = st.slider("Window size", 7, 31, 15, step=2)
    contamination = st.slider("Anomaly ratio", 0.01, 0.15, 0.05, step=0.01)
    n_members = st.slider("Ensemble members", 4, 20, 8, step=2)
    subsample_frac = st.slider("Bootstrap subsample", 0.6, 1.0, 0.85, step=0.05)
    run_btn = st.button("Run Analysis", type="primary", use_container_width=True)

if run_btn:
    try:
        if source_mode == "Synthetic Demo":
            source_label = "Synthetic"
            data = generate_synthetic_seismic(
                n_traces=n_traces,
                n_samples=n_samples,
                f0=f0,
            )
            segy_bytes = build_synthetic_segy_bytes(data)
            if segy_bytes:
                st.download_button(
                    "Download Synthetic SEG-Y",
                    data=BytesIO(segy_bytes),
                    file_name="synthetic_survey.sgy",
                    mime="application/octet-stream",
                )
        else:
            if uploaded is None:
                st.warning("Upload a .sgy or .segy file first.")
                st.stop()
            source_label = "Uploaded SEG-Y"
            suffix = Path(uploaded.name).suffix or ".sgy"
            data = load_segy_bytes(uploaded.getvalue(), suffix=suffix)

        df = extract_features(data, window_size=window_size)
        df, importance = detect_with_uncertainty(
            df,
            contamination=contamination,
            n_members=n_members,
            subsample_frac=subsample_frac,
        )
        overview_png = save_overview_figure(
            data=data,
            df=df,
            importance=importance,
            source_label=source_label,
            out_path="overview.png",
        )
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        st.stop()

    anomalies = df[df["anomaly_label"] == -1].sort_values(
        "priority_score", ascending=False
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Grid Shape", f"{data.shape[0]} x {data.shape[1]}")
    c2.metric("Detected Anomalies", f"{len(anomalies):,}")
    c3.metric("Mean Uncertainty (std)", f"{df['uncertainty_std'].mean():.4f}")
    c4.metric(
        "High-Consensus Anomalies",
        f"{int((df['consensus_ratio'] >= 0.75).sum()):,}",
    )

    col_l, col_r = st.columns([2, 1])
    with col_l:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        lim = max(float(np.std(data) * 2), 1e-6)
        axes[0].imshow(data, cmap="seismic", aspect="auto", vmin=-lim, vmax=lim)
        axes[0].set_title("Raw Seismic Section")
        axes[0].set_xlabel("Trace Index")
        axes[0].set_ylabel("Sample Index")

        axes[1].imshow(data, cmap="gray", aspect="auto", alpha=0.85)
        if not anomalies.empty:
            sc = axes[1].scatter(
                anomalies["trace_idx"],
                anomalies["sample_idx"],
                c=anomalies["anomaly_score"],
                cmap="hot",
                s=14,
                alpha=0.9,
            )
            plt.colorbar(sc, ax=axes[1], label="Mean Anomaly Score")
        axes[1].set_title("Ensemble Isolation Forest Anomalies")
        axes[1].set_xlabel("Trace Index")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_r:
        sorted_imp = dict(sorted(importance.items(), key=lambda item: item[1]))
        fig_s, ax = plt.subplots(figsize=(5, 4.5))
        ax.barh(list(sorted_imp.keys()), list(sorted_imp.values()))
        ax.set_xlabel("SHAP / Attribution Weight")
        ax.set_title("Feature Importance")
        plt.tight_layout()
        st.pyplot(fig_s)
        plt.close(fig_s)

    st.subheader("Uncertainty Spread (Ensemble Score Std)")
    fig_u, ax_u = plt.subplots(figsize=(12, 4))
    ax_u.imshow(data, cmap="gray", aspect="auto", alpha=0.75)
    sc_u = ax_u.scatter(
        df["trace_idx"],
        df["sample_idx"],
        c=df["uncertainty_std"],
        cmap="viridis",
        s=10,
        alpha=0.85,
    )
    ax_u.set_title("Epistemic Spread / Uncertainty (Ensemble Score Std)")
    ax_u.set_xlabel("Trace Index")
    ax_u.set_ylabel("Sample Index")
    plt.colorbar(sc_u, ax=ax_u, label="Score Std")
    plt.tight_layout()
    st.pyplot(fig_u)
    plt.close(fig_u)

    with st.expander("Top Prioritized Anomalies"):
        st.dataframe(anomalies.head(50), use_container_width=True)

    d1, d2 = st.columns(2)
    d1.download_button(
        "Download Clean Overview PNG",
        data=overview_png,
        file_name="overview.png",
        mime="image/png",
        use_container_width=True,
    )
    d2.download_button(
        "Download Anomalies (CSV)",
        data=anomalies.to_csv(index=False).encode("utf-8"),
        file_name="detected_seismic_anomalies.csv",
        mime="text/csv",
        use_container_width=True,
    )
else:
    st.info("Configure parameters in the sidebar and click **Run Analysis**.")
