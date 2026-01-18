"""
YOLO Video Annotator - Flask Backend
"""
import os
import shutil
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from ultralytics import YOLO

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = Path(__file__).parent / "static" / "uploads"
OUTPUT_FOLDER = Path(__file__).parent / "static" / "outputs"
ALLOWED_EXTENSIONS = {"mp4", "mov", "avi", "mkv", "webm"}

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB max


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def find_yolo_output(runs_dir: Path, original_name: str) -> Path | None:
    """Find the annotated video in YOLO's runs/detect/predict* folders."""
    if not runs_dir.exists():
        return None

    # YOLO creates predict, predict2, predict3... folders
    predict_dirs = sorted(runs_dir.glob("predict*"), key=os.path.getmtime, reverse=True)

    for predict_dir in predict_dirs:
        # Look for video file with same base name
        for video_file in predict_dir.glob("*"):
            if video_file.stem == Path(original_name).stem and video_file.suffix in [".mp4", ".avi", ".mov", ".mkv", ".webm"]:
                return video_file

    return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process_video():
    # Check file
    if "video" not in request.files:
        return jsonify({"error": "Aucun fichier vidéo envoyé"}), 400

    file = request.files["video"]
    if file.filename == "":
        return jsonify({"error": "Aucun fichier sélectionné"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": f"Format non supporté. Utilisez: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

    # Get confidence threshold
    try:
        conf = float(request.form.get("conf", 0.25))
        conf = max(0.01, min(1.0, conf))  # Clamp between 0.01 and 1.0
    except ValueError:
        conf = 0.25

    # Save uploaded file
    filename = secure_filename(file.filename)
    input_path = app.config["UPLOAD_FOLDER"] / filename
    file.save(input_path)

    try:
        # Run YOLO prediction
        model = YOLO("yolov8l.pt")
        model.predict(
            source=str(input_path),
            conf=conf,
            iou=0.45,
            save=True,
            verbose=True
        )

        # Find the output video in runs/detect/
        runs_dir = Path("runs") / "detect"
        output_video = find_yolo_output(runs_dir, filename)

        if output_video is None:
            return jsonify({"error": "Vidéo annotée introuvable dans les résultats YOLO"}), 500

        # Create output filename with _pov suffix
        stem = Path(filename).stem
        ext = output_video.suffix
        pov_filename = f"{stem}_pov{ext}"
        final_output = app.config["OUTPUT_FOLDER"] / pov_filename

        # Move and rename
        shutil.move(str(output_video), str(final_output))

        # Cleanup: remove uploaded file and empty predict folder
        input_path.unlink(missing_ok=True)

        return jsonify({
            "success": True,
            "message": "Traitement terminé !",
            "filename": pov_filename,
            "download_url": f"/download/{pov_filename}"
        })

    except Exception as e:
        # Cleanup on error
        input_path.unlink(missing_ok=True)
        return jsonify({"error": f"Erreur lors du traitement: {str(e)}"}), 500


@app.route("/download/<filename>")
def download_file(filename: str):
    file_path = app.config["OUTPUT_FOLDER"] / secure_filename(filename)
    if not file_path.exists():
        return jsonify({"error": "Fichier introuvable"}), 404
    return send_file(file_path, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5002)
