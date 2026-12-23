from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.features import load_segy_and_extract_features
from src.generate_synthetic_segy import generate_synthetic_segy
from src.model import detect_and_explain_anomalies

st.set_page_config(
    page_title="Seismic Anomaly Explorer (ML + SHAP)",
    layout="wide",
)

st.title("Seismic Anomaly Detection & Explainable ML")
st.caption("Automated feature extraction, Isolation Forest anomaly detection, and SHAP interpretability for SEG-Y data.")

with st.sidebar:
    st.header("1. Data Source")
    data_source = st.radio(
        "Choose input:",
        ["Synthetic SEG-Y Demo", "Upload SEG-Y File (.sgy / .segy)"],
    )

    uploaded_file = None
    if data_source == "Upload SEG-Y File (.sgy / .segy)":
        uploaded_file = st.file_uploader("Upload SEG-Y", type=["sgy", "segy"])
    else:
        n_traces = st.slider("Number of traces", 60, 200, 120, step=20)
        n_samples = st.slider("Number of samples", 150, 400, 300, step=50)
        f0 = st.slider("Ricker wavelet frequency (Hz)", 15.0, 50.0, 28.0, step=1.0)

    st.header("2. Model Parameters")
    window_size = st.slider("Feature window size", 7, 31, 15, step=2)
    contamination = st.slider("Expected anomaly ratio", 0.01, 0.15, 0.05, step=0.01)

    run_btn = st.button("Run Analysis", type="primary", use_container_width=True)

if run_btn:
    with st.spinner("Loading seismic data and running Isolation Forest + SHAP..."):
        segy_path = None
        temp_file_path = None

        if data_source == "Synthetic SEG-Y Demo":
            segy_path = "data/synthetic_survey.sgy"
            generate_synthetic_segy(
                output_path=segy_path,
                n_traces=n_traces,
                n_samples=n_samples,
                f0=f0,
            )
        else:
            if uploaded_file is None:
                st.warning("Please upload a .sgy or .segy file first.")
                st.stop()
            suffix = Path(uploaded_file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getbuffer())
                temp_file_path = tmp.name
                segy_path = temp_file_path

        try:
            data, df = load_segy_and_extract_features(segy_path, window_size=window_size)
            df, model, importance, shap_values = detect_and_explain_anomalies(
                df, contamination=contamination
            )
        finally:
            if temp_file_path and Path(temp_file_path).exists():
                Path(temp_file_path).unlink()

    anomalies = df[df["anomaly_label"] == -1]

    c1, c2, c3 = st.columns(3)
    c1.metric("Seismic Grid Shape", f"{data.shape[0]} x {data.shape[1]}")
    c2.metric("Extracted Windows", f"{len(df):,}")
    c3.metric("Detected Anomalies", f"{len(anomalies):,}")

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("Seismic Section & Detected Anomalies")
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

        vmin, vmax = -data.std() * 2, data.std() * 2
        axes[0].imshow(data, cmap="seismic", aspect="auto", vmin=vmin, vmax=vmax)
        axes[0].set_title("Raw Seismic Section")
        axes[0].set_xlabel("Trace Index")
        axes[0].set_ylabel("Sample Index")

        axes[1].imshow(data, cmap="gray", aspect="auto", alpha=0.85)
        sc = axes[1].scatter(
            anomalies["trace_idx"],
            anomalies["sample_idx"],
            c=anomalies["anomaly_score"],
            cmap="hot",
            s=14,
            alpha=0.9,
        )
        axes[1].set_title("Isolation Forest Anomalies")
        axes[1].set_xlabel("Trace Index")
        plt.colorbar(sc, ax=axes[1], label="Anomaly Score")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        st.subheader("SHAP Feature Importance")
        sorted_imp = dict(sorted(importance.items(), key=lambda item: item[1]))
        fig_shap, ax = plt.subplots(figsize=(5, 4.5))
        ax.barh(list(sorted_imp.keys()), list(sorted_imp.values()), color="#1f77b4")
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title("Drivers of Anomaly Score")
        plt.tight_layout()
        st.pyplot(fig_shap)
        plt.close(fig_shap)

    with st.expander("View & Download Top Anomaly Points"):
        top_anomalies = anomalies.sort_values("anomaly_score", ascending=False).head(50)
        st.dataframe(top_anomalies, use_container_width=True)
        csv_data = anomalies.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download All Anomalies (CSV)",
            data=csv_data,
            file_name="detected_seismic_anomalies.csv",
            mime="text/csv",
        )
else:
    st.info("Adjust parameters in the sidebar and click **Run Analysis** to generate the demo.")
