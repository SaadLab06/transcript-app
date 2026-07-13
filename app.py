import os
import tempfile
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from faster_whisper import WhisperModel
import yt_dlp

app = Flask(__name__)

MODEL_SIZE = os.environ.get("WHISPER_MODEL", "large-v3")
DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE", "int8")

print(f"Loading Whisper model: {MODEL_SIZE} ({DEVICE}/{COMPUTE_TYPE})...")
model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
print("Model ready.")

DOWNLOAD_DIR = Path(tempfile.gettempdir()) / "reel_transcripts"
DOWNLOAD_DIR.mkdir(exist_ok=True)


def download_audio(url: str) -> Path:
    out_id = uuid.uuid4().hex
    out_template = str(DOWNLOAD_DIR / f"{out_id}.%(ext)s")
    opts = {
        "format": "bestaudio/best",
        "outtmpl": out_template,
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [
            {"key": "FFmpegExtractAudio", "preferredcodec": "mp3", "preferredquality": "192"}
        ],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    mp3 = DOWNLOAD_DIR / f"{out_id}.mp3"
    if not mp3.exists():
        raise RuntimeError("Audio extraction failed")
    return mp3


def transcribe(path: Path) -> dict:
    segments, info = model.transcribe(
        str(path),
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=False,
        temperature=[0.0, 0.2, 0.4],
    )
    segs = []
    full = []
    for s in segments:
        segs.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()})
        full.append(s.text.strip())
    return {
        "language": info.language,
        "duration": round(info.duration, 2),
        "text": " ".join(full),
        "segments": segs,
    }


@app.route("/")
def index():
    return render_template("index.html", model=MODEL_SIZE)


@app.route("/transcribe", methods=["POST"])
def transcribe_endpoint():
    data = request.get_json(silent=True) or {}
    url = (data.get("url") or "").strip()
    if not url:
        return jsonify({"error": "Missing URL"}), 400

    audio_path = None
    try:
        audio_path = download_audio(url)
        result = transcribe(audio_path)
        return jsonify(result)
    except yt_dlp.utils.DownloadError as e:
        return jsonify({"error": f"Could not download reel: {e}"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if audio_path and audio_path.exists():
            try:
                audio_path.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
