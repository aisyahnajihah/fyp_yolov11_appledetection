from flask import Flask, render_template, request, redirect, url_for, Response
import os
from ultralytics import YOLO
import uuid
import shutil
import cv2

app = Flask(__name__)

# --------------------
# Paths
# --------------------
UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
MODEL_PATH = "runs/weights/best.pt"   # your YOLOv11n model

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# --------------------
# Load YOLO model ONCE
# --------------------
model = YOLO(MODEL_PATH)

# --------------------
# Routes
# --------------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload")
def upload_page():
    return render_template("upload.html")


@app.route("/preview", methods=["POST"])
def preview():
    file = request.files.get("image")
    if not file:
        return redirect("/upload")

    # make unique filename
    filename = str(uuid.uuid4()) + os.path.splitext(file.filename)[1]
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    return render_template("preview.html", filename=filename)


@app.route("/detect", methods=["POST"])
def detect():
    filename = request.form.get("filename")
    if not filename:
        return redirect("/upload")

    image_path = os.path.join(UPLOAD_FOLDER, filename)

    # Run YOLOv11 detection
    results = model.predict(
        source=image_path,
        conf=0.50,
	imgsz=640,
        save=True,
        project=RESULT_FOLDER,
        name="predict",
        exist_ok=True,
    )

    # Find the saved result image automatically
    save_dir = results[0].save_dir
    saved_files = os.listdir(save_dir)

    # Take the first image file YOLO saved
    result_image_name = saved_files[0]

    # Move it to static/results root
    src = os.path.join(save_dir, result_image_name)
    dst = os.path.join(RESULT_FOLDER, result_image_name)
    shutil.move(src, dst)

    return render_template(
        "result.html",
        result_image=result_image_name
    )

@app.route("/realtime")
def realtime():
    return render_template("realtime.html")


def gen_frames():
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        results = model.predict(
            source=frame,
            conf=0.10,
            imgsz=640,
            stream=False
        )

        annotated_frame = results[0].plot()

        ret, buffer = cv2.imencode(".jpg", annotated_frame)
        frame = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")


@app.route("/video_feed")
def video_feed():
    return Response(
        gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    app.run(debug=True)
