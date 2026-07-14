from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# `streamlit run app/ui.py` executes this file as a script, so the project root
# is not on sys.path by default. Add it so the `app` package is importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.video import BROWSER_MIME, prepare_preview


API_URL = os.getenv("API_URL", "http://localhost:8000")


@st.cache_data(max_entries=2, show_spinner="Preparing preview...")
def _prepare_preview(_name: str, data: bytes, suffix: str, mime: str | None):
    """Prepare a browser-playable preview for the uploaded clip.

    Browser-playable sources (e.g. H.264) are passed through unchanged; only
    incompatible codecs (e.g. MPEG-4 Part 2) are re-encoded to WebM/VP8.
    """
    return prepare_preview(data, suffix=suffix, source_mime=mime)

st.set_page_config(page_title="Motion MSK Prototype", layout="wide")
st.title("Motion MSK Analysis Prototype")
st.caption("Computer-vision movement screening for product demonstration—not medical diagnosis.")

with st.sidebar:
    st.header("Recording guidance")
    st.write(
        "Keep the full body and feet visible. Use a stationary camera, good lighting, "
        "and five controlled repetitions."
    )
    view = st.radio("Camera view", ["front", "side"], horizontal=True)
    st.info(
        "Front view is better for left/right comparison. Side view is better for "
        "sagittal knee, hip, and trunk angles."
    )

uploaded = st.file_uploader(
    "Upload a squat video",
    type=["mp4", "mov", "avi", "mkv", "webm"],
)

if uploaded:
    video_bytes = uploaded.getvalue()
    try:
        preview_bytes, preview_mime = _prepare_preview(
            uploaded.name, video_bytes, Path(uploaded.name).suffix or ".mp4", uploaded.type
        )
        st.video(preview_bytes, format=preview_mime)
    except ValueError:
        st.warning("Could not render an in-browser preview of this video, but it can still be analyzed.")
    if st.button("Analyze movement", type="primary"):
        with st.spinner("Extracting pose landmarks and movement metrics..."):
            try:
                response = requests.post(
                    f"{API_URL}/analyze/squat",
                    files={"file": (uploaded.name, video_bytes, uploaded.type)},
                    data={"view": view},
                    timeout=300,
                )
                response.raise_for_status()
                payload = response.json()
                detail = requests.get(
                    f"{API_URL}/analysis/{payload['analysis_id']}",
                    timeout=30,
                )
                detail.raise_for_status()
                full = detail.json()
            except requests.RequestException as exc:
                st.error(f"Analysis service error: {exc}")
                st.stop()

        summary = full["summary"]
        cols = st.columns(4)
        cols[0].metric("Repetitions", summary["repetitions"])
        cols[1].metric("Pose coverage", f"{summary['valid_pose_frame_percent']}%")
        cols[2].metric(
            "Avg. knee asymmetry",
            "N/A" if summary["average_knee_asymmetry_degrees"] is None
            else f"{summary['average_knee_asymmetry_degrees']}°",
        )
        cols[3].metric(
            "Avg. trunk tilt",
            "N/A" if summary["average_trunk_tilt_degrees"] is None
            else f"{summary['average_trunk_tilt_degrees']}°",
        )

        st.subheader("Automated observations")
        for flag in summary["flags"]:
            st.write(f"• {flag}")

        video_response = requests.get(
            f"{API_URL}{payload['annotated_video_url']}",
            timeout=120,
        )
        if video_response.ok:
            st.subheader("Annotated result")
            st.video(video_response.content, format=BROWSER_MIME)

        frames = pd.DataFrame(full["frames"])
        if not frames.empty:
            st.subheader("Angle trends")
            chart = frames.set_index("time_seconds")[
                ["left_knee_angle", "right_knee_angle", "trunk_tilt"]
            ]
            st.line_chart(chart)

            st.download_button(
                "Download frame metrics CSV",
                data=frames.to_csv(index=False).encode("utf-8"),
                file_name=f"{payload['analysis_id']}-metrics.csv",
                mime="text/csv",
            )

        st.warning(summary["disclaimer"])
else:
    st.write(
        "This MVP demonstrates the central technical claim: useful movement metrics "
        "can be extracted from ordinary video rather than a dedicated sports laboratory."
    )
