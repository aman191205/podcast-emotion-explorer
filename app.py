from hashlib import sha256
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


st.title("Podcast Emotion Explorer")
st.caption("Upload one Urdu podcast episode CSV with `start_s` in seconds and `transcript`.")

uploaded = st.file_uploader("Episode CSV", type=["csv"])
if uploaded is None:
    st.stop()

file_bytes = uploaded.getvalue()
file_key = sha256(file_bytes).hexdigest()

try:
    clips = read_episode(file_bytes)
except ValueError as error:
    st.error(str(error))
    st.stop()

if st.session_state.get("result_key") != file_key:
    st.session_state.pop("prediction_result", None)

if st.button("Predict emotions", type="primary"):
    progress = st.progress(0.0, text="Loading the emotion model")
    try:
        st.session_state["prediction_result"] = predict_emotions(clips, progress)
        st.session_state["result_key"] = file_key
    except (OSError, RuntimeError) as error:
        st.error(f"Prediction failed. Check that the model and checkpoint are available. {error}")
    finally:
        progress.empty()

if "prediction_result" not in st.session_state:
    st.stop()

results, classes, elapsed = st.session_state["prediction_result"]
st.caption(f"{len(results):,} clips processed in {elapsed:.2f} seconds after model loading.")

plot_data = results.assign(
    start_min=results["start_s"] / 60,
    bin_start_min=(results["start_s"] // 300).astype(int) * 5,
)
counts = (
    plot_data.groupby(["bin_start_min", "predicted_emotion"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=classes, fill_value=0)
)
shares = counts.div(counts.sum(axis=1), axis=0).mul(100)
trend = shares.reset_index().melt(
    id_vars="bin_start_min", var_name="emotion", value_name="share_pct"
)
emotion_colors = alt.Scale(domain=classes, scheme="tableau10")

st.subheader("Emotion shares by five-minute bin")
trend_chart = alt.Chart(trend).mark_bar().encode(
    x=alt.X("bin_start_min:O", title="Bin start (minutes)", sort="ascending"),
    y=alt.Y("share_pct:Q", title="Share of clips (%)", stack="zero"),
    color=alt.Color("emotion:N", title="Predicted emotion", scale=emotion_colors),
    tooltip=[
        alt.Tooltip("bin_start_min:O", title="Bin start (minutes)"),
        alt.Tooltip("emotion:N", title="Emotion"),
        alt.Tooltip("share_pct:Q", title="Share (%)", format=".1f"),
    ],
)
st.altair_chart(trend_chart, use_container_width=True)

st.subheader("Clip timeline")
timeline = alt.Chart(plot_data[["clip", "start_min", "predicted_emotion"]]).mark_circle(
    size=65, opacity=0.75
).encode(
    x=alt.X("start_min:Q", title="Clip start (minutes)"),
    y=alt.Y("predicted_emotion:N", title="Predicted emotion", sort=classes),
    color=alt.Color("predicted_emotion:N", scale=emotion_colors, legend=None),
    tooltip=[
        alt.Tooltip("clip:Q", title="Input row"),
        alt.Tooltip("start_min:Q", title="Start (minutes)", format=".2f"),
        alt.Tooltip("predicted_emotion:N", title="Emotion"),
    ],
)
st.altair_chart(timeline, use_container_width=True)

st.subheader("Clip predictions")
st.dataframe(results, use_container_width=True, hide_index=True)
st.download_button(
    "Download predictions CSV",
    data=results.to_csv(index=False).encode("utf-8-sig"),
    file_name="emotion_predictions.csv",
    mime="text/csv",
)
