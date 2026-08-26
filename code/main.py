"""Application entry point."""
from config import VIDEO_URL
from search import stream_and_find
from media import get_frame_number, fetch_and_display_frame


def main():
    target_time = stream_and_find(VIDEO_URL)

    if target_time is not None:
        get_frame_number(VIDEO_URL, target_time)
        fetch_and_display_frame(VIDEO_URL, target_time)


if __name__ == "__main__":
    main()
