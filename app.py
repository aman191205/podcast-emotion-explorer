from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path
from time import perf_counter

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer


CHECKPOINT = Path(__file__).resolve().with_name("emotion_classifier.pt")
REQUIRED_COLUMNS = ["start_s", "transcript"]

st.set_page_config(page_title="Podcast Emotion Explorer", layout="wide")


@st.cache_resource
def load_models():
    torch.set_num_threads(2)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint["encoder_name"])
    encoder = AutoModel.from_pretrained(checkpoint["encoder_name"]).float().eval()
    classifier = nn.Sequential(
        nn.Linear(checkpoint["input_dim"], checkpoint["hidden_size"]),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(checkpoint["hidden_size"], len(checkpoint["classes"])),
    )
    classifier.load_state_dict(checkpoint["model_state"])
    return tokenizer, encoder, classifier.eval(), checkpoint


def read_episode(file_bytes):
    try:
        frame = pd.read_csv(
            BytesIO(file_bytes), encoding="utf-8-sig", keep_default_na=False
        )
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError("Upload a readable UTF-8 CSV with a header row.") from error

    missing = [column for column in REQUIRED_COLUMNS if column not in frame]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))
    if frame.empty:
        raise ValueError("The CSV contains no clip rows.")

    if "episode" in frame and frame["episode"].astype(str).str.strip().nunique() > 1:
        raise ValueError("Upload one episode per CSV.")

    starts = pd.to_numeric(frame["start_s"], errors="coerce").to_numpy(dtype=float)
    bad_times = ~np.isfinite(starts) | (starts < 0)
    bad_text = frame["transcript"].astype(str).str.strip().eq("").to_numpy()

    for invalid, message in [
        (bad_times, "start_s must contain finite, non-negative seconds"),
        (bad_text, "transcript must contain text"),
    ]:
        if invalid.any():
            rows = ", ".join(map(str, np.flatnonzero(invalid)[:5] + 1))
            raise ValueError(f"{message}. Check data row(s) {rows}.")

    return pd.DataFrame({
        "clip": np.arange(1, len(frame) + 1),
        "start_s": starts,
        "transcript": frame["transcript"].astype(str).str.strip(),
    })


def predict_emotions(clips, progress):
    tokenizer, encoder, classifier, checkpoint = load_models()
    texts = clips["transcript"].tolist()
    batch_size = checkpoint["batch_size"]
    class_names = np.array(checkpoint["classes"])
    predictions = []
    started = perf_counter()

    with torch.inference_mode():
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset:offset + batch_size]
            tokens = tokenizer(
                batch, padding=True, truncation=True,
                max_length=checkpoint["max_length"], return_tensors="pt",
            )
            hidden = encoder(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            scaled = (pooled - checkpoint["scaler_mean"]) / checkpoint["scaler_scale"]
            predicted_ids = classifier(scaled).argmax(dim=1).numpy()
            predictions.extend(class_names[predicted_ids].tolist())
            completed = offset + len(batch)
            progress.progress(completed / len(texts), text=f"Processed {completed}/{len(texts)} clips")

    result = clips.assign(predicted_emotion=predictions)
    return result, checkpoint["classes"], perf_counter() - started



PALETTE = {
    "neutral": "#7C8DAA",
    "anger": "#E76F73",
    "happy": "#EAB94D",
    "sad": "#6296E8",
    "fear": "#A18AE4",
    "surprise": "#41BEB1",
    "disgust": "#82AD66",
}

st.markdown("""
<style>
.block-container {max-width: 1200px; padding-top: 3.25rem;}
.podcast-hero {
    margin-bottom: 1.3rem; padding: clamp(1.4rem, 4vw, 2.8rem);
    border: 1px solid #35536e; border-radius: 24px;
    background: radial-gradient(ellipse at 85% 0%, #204d62 0%, transparent 58%),
                linear-gradient(120deg, #142438, #121c33);
    color: #f3f8ff;
}
.podcast-hero h1 {color: inherit; font-size: clamp(1.95rem, 5vw, 3.1rem);
                  line-height: 1.1; margin: 0 0 .7rem; padding: 0;}
.podcast-hero p {color: #c6d8e8; margin: 0; line-height: 1.6;}
.podcast-wave {height: 40px; display: flex; gap: 5px; align-items: center;
               margin-bottom: 1rem;}
.podcast-wave span {width: 4px; height: var(--h); background: #71d9cd;
                    border-radius: 8px;}
.podcast-transcript {font-size: 1.15rem; line-height: 2; text-align: right;
                     white-space: pre-wrap; overflow-wrap: anywhere;}
</style>
<section class="podcast-hero">
  <div class="podcast-wave" aria-hidden="true">
    <span style="--h:9px"></span><span style="--h:17px"></span>
    <span style="--h:30px"></span><span style="--h:21px"></span>
    <span style="--h:38px"></span><span style="--h:27px"></span>
    <span style="--h:15px"></span><span style="--h:24px"></span>
    <span style="--h:10px"></span>
  </div>
  <h1>Podcast Emotion Explorer</h1>
  <p>Explore how predicted emotions change across an Urdu podcast episode.</p>
</section>
""", unsafe_allow_html=True)

with st.container(border=True):
    st.subheader("Analyze an episode")
    st.caption("Upload one CSV with start_s in seconds and a transcript column.")
    uploaded = st.file_uploader("Episode CSV", type=["csv"], label_visibility="collapsed")
    if uploaded is None:
        st.session_state.pop("prediction_result", None)
        st.session_state.pop("result_key", None)
        st.stop()

    file_bytes = uploaded.getvalue()
    file_key = sha256(file_bytes).hexdigest()
    if st.session_state.get("result_key") != file_key:
        st.session_state.pop("prediction_result", None)

    try:
        clips = read_episode(file_bytes)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    st.caption(f"{len(clips):,} clips ready")
    if st.button("Predict emotions", type="primary"):
        progress = st.progress(0.0, text="Loading the emotion model")
        try:
            st.session_state["prediction_result"] = predict_emotions(clips, progress)
            st.session_state["result_key"] = file_key
        except (OSError, RuntimeError) as error:
            st.error(f"Prediction failed. {error}")
        finally:
            progress.empty()

if "prediction_result" not in st.session_state:
    st.stop()

results, classes, elapsed = st.session_state["prediction_result"]
label_counts = results["predicted_emotion"].value_counts()
top_emotion = label_counts.index[0]
top_share = label_counts.iloc[0] / len(results)
st.subheader("Episode summary")
metrics = st.columns(3)
for column, (label, value) in zip(metrics, [
    ("Clips processed", f"{len(results):,}"),
    ("Most frequent prediction", f"{top_emotion.title()} · {top_share:.0%}"),
    ("Inference time", f"{elapsed:.2f} s"),
]):
    with column:
        with st.container(border=True):
            st.metric(label, value)
st.caption("Inference time excludes model loading.")

plot_data = results.assign(
    start_min=results["start_s"] / 60,
    bin_start_min=(results["start_s"] // 300).astype(int) * 5,
)
counts = (
    plot_data.groupby(["bin_start_min", "predicted_emotion"])
    .size().unstack(fill_value=0).reindex(columns=classes, fill_value=0)
)
shares = counts.div(counts.sum(axis=1), axis=0).mul(100)
trend = shares.reset_index().melt(
    id_vars="bin_start_min", var_name="emotion", value_name="share_pct"
)
trend["clips"] = trend["bin_start_min"].map(counts.sum(axis=1))
color_scale = alt.Scale(domain=classes, range=[PALETTE.get(c, "#7C8DAA") for c in classes])

trend_tab, timeline_tab, predictions_tab = st.tabs(
    ["Emotion trends", "Clip timeline", "Predictions"]
)

with trend_tab:
    st.subheader("Emotion share over time")
    st.caption("Each bar shows the distribution of predictions within one five-minute bin.")
    chart = alt.Chart(trend).mark_bar().encode(
        x=alt.X("bin_start_min:O", title="Bin start (minutes)", sort="ascending"),
        y=alt.Y("share_pct:Q", title="Share of clips (%)", stack="zero", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("emotion:N", title=None, scale=color_scale,
                        legend=alt.Legend(orient="top")),
        tooltip=[
            alt.Tooltip("bin_start_min:O", title="Bin start (min)"),
            alt.Tooltip("emotion:N", title="Emotion"),
            alt.Tooltip("share_pct:Q", title="Share (%)", format=".1f"),
            alt.Tooltip("clips:Q", title="Clips in bin"),
        ],
    ).properties(height=315)
    st.altair_chart(chart, use_container_width=True)

with timeline_tab:
    st.subheader("Predictions across the episode")
    st.caption("Each dot represents one clip. Hover for its start time and predicted emotion.")
    chart = alt.Chart(plot_data[["clip", "start_min", "predicted_emotion"]]).mark_circle(
        size=64, opacity=0.85
    ).encode(
        x=alt.X("start_min:Q", title="Clip start (minutes)"),
        y=alt.Y("predicted_emotion:N", title=None, scale=alt.Scale(domain=classes)),
        color=alt.Color("predicted_emotion:N", scale=color_scale, legend=None),
        tooltip=[
            alt.Tooltip("clip:Q", title="Input row"),
            alt.Tooltip("start_min:Q", title="Start (min)", format=".2f"),
            alt.Tooltip("predicted_emotion:N", title="Predicted emotion"),
        ],
    ).properties(height=315)
    st.altair_chart(chart, use_container_width=True)

with predictions_tab:
    filters, export = st.columns([2, 1])
    with filters:
        chosen = st.multiselect("Filter by predicted emotion", classes)
    with export:
        st.download_button(
            "Download all predictions",
            data=results.to_csv(index=False).encode("utf-8-sig"),
            file_name="emotion_predictions.csv",
            mime="text/csv",
        )
    visible = results.loc[results["predicted_emotion"].isin(chosen)] if chosen else results
    st.dataframe(
        visible[["clip", "start_s", "predicted_emotion", "transcript"]],
        use_container_width=True, hide_index=True,
        column_config={
            "clip": "Clip",
            "start_s": st.column_config.NumberColumn("Start (s)", format="%.2f"),
            "predicted_emotion": "Predicted emotion",
            "transcript": st.column_config.TextColumn("Transcript", width="large"),
        },
    )
    if not visible.empty:
        selected = st.selectbox(
            "Read an Urdu transcript", visible["clip"].tolist(), index=None,
            placeholder="Select a clip number",
        )
        if selected is not None:
            transcript = visible.loc[visible["clip"].eq(selected), "transcript"].iloc[0]
            st.markdown(
                f'<div class="podcast-transcript" dir="rtl" lang="ur">{escape(transcript)}</div>',
                unsafe_allow_html=True,
            )
