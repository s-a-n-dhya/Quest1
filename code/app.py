"""Minimal web UI for the dialogue-to-frame finder."""
import cv2
import streamlit as st

import state
from config import VIDEO_URL, TARGET_DIALOGUE
from media import fetch_frame, get_frame_number
from search import stream_and_find
from text_utils import set_target_dialogue


st.set_page_config(
    page_title="Dialogue Frame Finder",
    page_icon="🎬",
    layout="centered",
)

st.title("Dialogue Frame Finder")

url = st.text_input("Video URL", value=VIDEO_URL)
dialogue = st.text_input("Dialogue", value=TARGET_DIALOGUE)

if st.button("Find frame", type="primary", use_container_width=True):
    if not url.strip() or not dialogue.strip():
        st.error("Enter both the video URL and dialogue.")
        st.stop()

    set_target_dialogue(dialogue)

    with st.spinner("Searching video…"):
        try:
            timestamp = stream_and_find(url.strip(), dialogue.strip())

            if timestamp is None:
                st.warning("Dialogue not found.")
                st.stop()

            frame_number = get_frame_number(url.strip(), timestamp)
            frame = fetch_frame(url.strip(), timestamp)

            st.success("Frame found")

            c1, c2 = st.columns(2)
            with c1:
                st.metric("Timestamp", f"{timestamp:.3f}s")
            with c2:
                st.metric(
                    "Frame number",
                    str(frame_number) if frame_number is not None else "—",
                )

            st.subheader("Dialogue")
            st.write(state.FOUND_DIALOGUE_TEXT or dialogue.strip())

            st.subheader("Frame")
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            st.image(frame_rgb, use_container_width=True)

        except Exception as exc:
            st.error(f"Unable to process video: {type(exc).__name__}: {exc}")
