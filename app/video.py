from __future__ import annotations

import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import cv2

# VP8 in a WebM container. OpenCV's bundled FFmpeg ships a VP8 encoder but no
# H.264 encoder, and browsers can play WebM/VP8 natively in the HTML5 <video>
# element. MPEG-4 Part 2 ("mp4v"), OpenCV's usual mp4 default, is not playable
# in browsers, which is why it must be avoided for anything shown in the UI.
BROWSER_FOURCC = "VP80"
BROWSER_SUFFIX = ".webm"
BROWSER_MIME = "video/webm"

# Video codecs the HTML5 <video> element can decode directly. When an uploaded
# clip already uses one of these, we can preview it as-is and skip an expensive
# re-encode entirely. Compared lower-cased and stripped.
BROWSER_PLAYABLE_FOURCCS = {
    "avc1", "avc3", "h264", "x264",  # H.264
    "hev1", "hvc1", "hevc",          # H.265 (Safari / some Chromium)
    "vp08", "vp80", "vp8",           # VP8
    "vp09", "vp90", "vp9",           # VP9
    "av01",                          # AV1
}

# Long-side pixel cap applied before pose inference and encoding. Landmark
# metrics use normalized (0-1) coordinates, so downscaling does not change the
# computed angles, but it dramatically cuts encode time and memory for large
# (e.g. 4K) inputs.
MAX_PREVIEW_DIM = 720


def fit_dimensions(width: int, height: int, max_dim: int) -> tuple[int, int]:
    """Scale (width, height) so the longer side is at most max_dim."""
    longest = max(width, height)
    if longest <= max_dim or longest == 0:
        return max(width, 2), max(height, 2)
    scale = max_dim / longest
    return max(int(round(width * scale)), 2), max(int(round(height * scale)), 2)


def probe_fourcc(path: str | Path) -> str:
    """Return the lower-cased, stripped fourcc codec tag of a video file."""
    capture = cv2.VideoCapture(str(path))
    try:
        raw = int(capture.get(cv2.CAP_PROP_FOURCC))
    finally:
        capture.release()
    return "".join(chr((raw >> 8 * i) & 0xFF) for i in range(4)).strip().lower()


@contextmanager
def _suppressed_stderr():
    """Silence OpenCV's C-level stderr for the duration of the block.

    Muxing VP8 into a WebM container makes OpenCV's FFmpeg backend print a
    harmless "tag ... is not supported" warning directly to file descriptor 2.
    It cannot be silenced with log-level env vars, so we redirect the fd. If
    stderr has no real fd (e.g. captured by Streamlit), we do nothing.
    """
    try:
        stderr_fd = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):
        yield
        return

    saved = os.dup(stderr_fd)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, stderr_fd)
        yield
    finally:
        os.dup2(saved, stderr_fd)
        os.close(devnull)
        os.close(saved)


def open_browser_writer(
    path: str | Path, fps: float, frame_size: tuple[int, int]
) -> cv2.VideoWriter:
    """Create a VideoWriter that produces browser-playable WebM/VP8."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with _suppressed_stderr():
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*BROWSER_FOURCC),
            fps,
            frame_size,
        )
    if not writer.isOpened():
        raise ValueError("Could not initialize WebM writer.")
    return writer


def transcode_to_webm(
    src: str | Path, dst: str | Path, max_dim: int | None = MAX_PREVIEW_DIM
) -> str:
    """Re-encode any OpenCV-readable video to browser-playable WebM/VP8.

    When max_dim is set, frames are downscaled so the longer side is at most
    max_dim, which keeps encode time and file size manageable for large inputs.
    """
    src = str(src)
    dst = str(dst)

    capture = cv2.VideoCapture(src)
    if not capture.isOpened():
        raise ValueError("Could not open video for transcoding.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_w, out_h = (
        fit_dimensions(width, height, max_dim) if max_dim else (width, height)
    )
    resize = (out_w, out_h) != (width, height)

    try:
        writer = open_browser_writer(dst, fps, (out_w, out_h))
    except ValueError:
        capture.release()
        raise

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if resize:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            writer.write(frame)
    finally:
        capture.release()
        writer.release()

    return dst


def prepare_preview(
    data: bytes, suffix: str = ".mp4", source_mime: str | None = None
) -> tuple[bytes, str]:
    """Return (bytes, mime) that the browser can play for an uploaded clip.

    If the source codec is already browser-playable, the original bytes are
    returned unchanged (no re-encode). Otherwise the clip is transcoded to a
    downscaled WebM/VP8 preview.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        in_path = Path(tmp.name)
    try:
        if probe_fourcc(in_path) in BROWSER_PLAYABLE_FOURCCS:
            return data, source_mime or "video/mp4"

        out_path = in_path.with_suffix(BROWSER_SUFFIX)
        try:
            transcode_to_webm(in_path, out_path)
            return out_path.read_bytes(), BROWSER_MIME
        finally:
            out_path.unlink(missing_ok=True)
    finally:
        in_path.unlink(missing_ok=True)
