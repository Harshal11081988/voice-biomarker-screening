"""
Voice Biomarker Screening — Neurotech Self-Tracking Tool
------------------------------------------------------------
Extracts acoustic voice biomarkers studied in speech science and
neurological voice research: jitter (pitch instability), shimmer
(amplitude instability), pause structure, and speech rate variability.

⚠️ Research-inspired educational tool, NOT a medical device or
diagnostic aid. It cannot detect, screen for, or rule out Parkinson's
disease, depression, or any other condition. See "Important context"
below and the README for the full rationale, including a real
measured limitation of this specific implementation.

Run locally with: streamlit run app.py
"""

import os
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from voice_biomarkers import analyze_voice

st.set_page_config(page_title="Voice Biomarker Screening", page_icon="🎙️", layout="wide")


def init_session_state():
    if "history" not in st.session_state:
        st.session_state.history = []


def render_intro():
    st.title("🎙️ Voice Biomarker Screening")
    st.caption(
        "Extracts acoustic patterns from your voice — jitter, shimmer, pause structure, "
        "and speech rate variability — the same categories of measurement used in published "
        "neurological voice research (Parkinson's, depression-related speech changes)."
    )

    st.error(
        "⚠️ **This is not a medical device or diagnostic tool.** It cannot detect, screen "
        "for, or rule out Parkinson's disease, depression, or any other condition. It "
        "computes raw acoustic measurements only, for educational and self-tracking "
        "purposes. If you have health concerns, please talk to a doctor."
    )

    with st.expander("📋 Important context before you use this"):
        st.markdown(
            "- **This implementation's numbers are not comparable to clinical reference "
            "values.** Clinical tools (e.g. Praat) use precise pitch-synchronous cycle "
            "marking; this uses a simplified windowed approximation that reads "
            "systematically lower. Validated with synthetic audio — see README.\n"
            "- **Use it to compare your own recordings against each other over time**, "
            "not against any absolute \"normal\" threshold. The same bias applies "
            "consistently across your recordings, so relative change is meaningful even "
            "though absolute values aren't clinically calibrated.\n"
            "- **Recording quality matters a lot.** Background noise, microphone quality, "
            "and distance from the mic all affect these numbers more than genuine voice "
            "changes will. Try to keep conditions consistent between recordings if you're "
            "comparing over time.\n"
            "- **Read a fixed sentence aloud** (e.g. the classic \"The quick brown fox "
            "jumps over the lazy dog\" or count from 1-20) for 15-30 seconds, consistently "
            "across recordings, so you're comparing like with like."
        )


def render_analysis_page():
    uploaded_file = st.file_uploader(
        "Upload a voice recording (15-30 seconds, reading a fixed sentence works best)",
        type=["wav", "mp3", "m4a", "ogg", "flac"],
    )

    if uploaded_file is None:
        st.info("Upload an audio file above to get started.")
        return

    suffix = os.path.splitext(uploaded_file.name)[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        audio_path = tmp.name

    try:
        st.audio(uploaded_file)

        with st.spinner("Analyzing voice..."):
            try:
                result = analyze_voice(audio_path)
            except ValueError as e:
                st.error(str(e))
                return

        if result["voiced_ratio"] < 0.15:
            st.warning(
                "⚠️ Very little voiced speech detected in this recording — results may be "
                "unreliable. Try a clearer recording with less background noise."
            )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Jitter", f"{result['jitter_pct']:.2f}%" if result['jitter_pct'] is not None else "N/A")
        col2.metric("Shimmer", f"{result['shimmer_pct']:.2f}%" if result['shimmer_pct'] is not None else "N/A")
        col3.metric("Pause Ratio", f"{result['pause_ratio']*100:.0f}%")
        col4.metric(
            "Rate Variability",
            f"{result['rate_variability_cv']:.0f}%" if result['rate_variability_cv'] is not None else "N/A",
        )

        st.markdown("---")
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("Pitch (F0) Contour")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=result["times"], y=result["f0"], mode="lines", name="F0 (Hz)",
                                       connectgaps=False))
            fig.update_layout(xaxis_title="Time (s)", yaxis_title="Frequency (Hz)", height=350,
                               margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)

        with col_right:
            st.subheader("Waveform")
            time_axis = np.linspace(0, len(result["y"]) / result["sr"], len(result["y"]))
            # Downsample for plotting performance on longer clips
            step = max(len(time_axis) // 5000, 1)
            fig_wave = go.Figure()
            fig_wave.add_trace(go.Scatter(x=time_axis[::step], y=result["y"][::step], mode="lines", name="Waveform"))
            fig_wave.update_layout(xaxis_title="Time (s)", yaxis_title="Amplitude", height=350,
                                     margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_wave, use_container_width=True)

        st.markdown("---")
        st.markdown("### 📋 Log this result")
        st.caption("Add this recording's metrics to your session history to track trends over time.")
        if st.button("Add to history"):
            entry = {
                "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                "filename": uploaded_file.name,
                "jitter_pct": result["jitter_pct"],
                "shimmer_pct": result["shimmer_pct"],
                "pause_ratio": result["pause_ratio"] * 100,
                "rate_variability_cv": result["rate_variability_cv"],
                "voiced_ratio": result["voiced_ratio"] * 100,
            }
            st.session_state.history.append(entry)
            st.success("Logged! Check the Progress Dashboard tab to see trends.")

        with st.expander("What do these numbers mean?"):
            st.markdown(
                "- **Jitter:** cycle-to-cycle pitch instability. Voice research links elevated "
                "jitter to reduced fine motor control of the vocal folds, studied in the "
                "context of vocal fold pathology and some neurological conditions.\n"
                "- **Shimmer:** cycle-to-cycle amplitude (loudness) instability. Similarly "
                "studied as a marker of vocal control.\n"
                "- **Pause Ratio:** fraction of the recording that's silence. Speech pattern "
                "research has studied pause structure changes in relation to cognitive load "
                "and some neurological/psychiatric conditions.\n"
                "- **Rate Variability:** how consistent your speech \"chunks\" are in duration. "
                "Higher values suggest more irregular speech pacing.\n\n"
                "**None of these individually or combined constitute a diagnosis of anything.** "
                "They are the categories of measurement used in research studies, presented "
                "here for educational exploration and self-comparison only."
            )

    finally:
        os.unlink(audio_path)


def render_dashboard():
    st.markdown("### 📈 Progress Dashboard")

    if not st.session_state.history:
        st.info("No recordings logged yet this session. Analyze a recording and click 'Add to history'.")
        return

    df = pd.DataFrame(st.session_state.history)
    df["attempt_num"] = range(1, len(df) + 1)

    st.caption(
        "Comparing your own recordings against each other over time — not against "
        "absolute clinical thresholds (see 'Important context' on the Analyze tab for why)."
    )

    tab1, tab2, tab3, tab4 = st.tabs(["Jitter & Shimmer", "Pause Ratio", "Rate Variability", "Full history"])

    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["attempt_num"], y=df["jitter_pct"], mode="lines+markers", name="Jitter %"))
        fig.add_trace(go.Scatter(x=df["attempt_num"], y=df["shimmer_pct"], mode="lines+markers", name="Shimmer %"))
        fig.update_layout(xaxis_title="Recording #", yaxis_title="Percent", height=380,
                           margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=df["attempt_num"], y=df["pause_ratio"], mode="lines+markers", name="Pause Ratio %"))
        fig2.update_layout(xaxis_title="Recording #", yaxis_title="Pause Ratio (%)", height=380,
                            margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=df["attempt_num"], y=df["rate_variability_cv"], mode="lines+markers", name="Rate Variability CV %"))
        fig3.update_layout(xaxis_title="Recording #", yaxis_title="Coefficient of Variation (%)", height=380,
                            margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig3, use_container_width=True)

    with tab4:
        st.dataframe(df, use_container_width=True, hide_index=True)
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download history as CSV", csv, "voice_biomarker_history.csv", "text/csv")


def main():
    init_session_state()
    render_intro()

    page = st.radio("", ["Analyze Recording", "📈 Progress Dashboard"], horizontal=True, label_visibility="collapsed")
    st.markdown("---")

    if page == "Analyze Recording":
        render_analysis_page()
    else:
        render_dashboard()


if __name__ == "__main__":
    main()
