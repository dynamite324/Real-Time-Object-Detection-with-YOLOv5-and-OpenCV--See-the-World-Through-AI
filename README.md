# See the World Through AI 👁️

A computer vision project built with **YOLOv8** (Ultralytics) for real-time object detection on images, videos, and live webcam captures — with a bonus **Streamlit web app** for interactive use, tunneled publicly via **ngrok**.

Originally built and run in Google Colab.

## Features

- **Image Detection** — Upload an image and get it annotated with bounding boxes and class labels.
- **Video Detection** — Upload a video, run frame-by-frame detection, and export an annotated `.mp4`.
- **Live Webcam Capture** — Capture a photo directly from your browser's webcam (in-Colab JS snippet) and run detection on it instantly.
- **Custom Training** — Fine-tune a YOLOv8n model on the COCO128 dataset (a small 128-image subset of COCO) for a specified number of epochs.
- **Streamlit Web App** — A polished UI (`app_streamlit.py`) supporting:
  - Custom `.pt` weight uploads
  - Adjustable confidence threshold and inference image size
  - Image and video upload modes with annotated output + a results table (class, confidence, bounding box)
- **Public Access via ngrok** — Exposes the local Streamlit app to a public URL for easy sharing/demoing.

## Tech Stack

| Component | Purpose |
|---|---|
| [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) | Object detection model |
| OpenCV (`opencv-python-headless`) | Image/video I/O and processing |
| Matplotlib / Pillow | Image display and manipulation |
| Streamlit | Web app UI |
| Pyngrok | Public tunnel for the Streamlit app |
| Pandas | Detection results table |

## Project Structure

```
├── see_the_world_through_ai.py   # Main notebook script (Colab export)
├── app_streamlit.py              # Streamlit web app (generated via %%writefile)
├── dataset/
│   └── coco128/                  # COCO128 dataset (downloaded + unzipped)
│       └── data.yaml             # Dataset config for training
└── output_detected.mp4           # Example annotated video output
```

## How It Works

1. **Setup** — Installs `ultralytics`, `opencv-python-headless`, `matplotlib`, and `pillow`.
2. **Image Inference** — Loads `yolov8n.pt` (the lightweight/nano YOLOv8 checkpoint), runs it on an uploaded image, and plots the annotated result.
3. **Video Inference** — Reads a video frame-by-frame with OpenCV, runs YOLO detection on each frame, writes annotated frames to `output_detected.mp4`, and triggers a download.
4. **Webcam Capture** — Uses a JavaScript snippet (via Colab's `output.eval_js`) to access the browser webcam, capture a still frame, and save it locally for detection.
5. **Custom Training** — Downloads the COCO128 dataset, defines a `data.yaml` with 80 class names, and fine-tunes `yolov8n.pt` for 10 epochs.
6. **Streamlit App** — A full web interface for uploading images/videos, tuning confidence and image size, and viewing annotated results with a detections table.
7. **Public Deployment** — Uses `pyngrok` to expose the local Streamlit server (port 8501) to a public URL.

## Getting Started

### Prerequisites
```bash
pip install ultralytics opencv-python-headless matplotlib pillow streamlit pyngrok pandas
```

### Run Detection on an Image or Video
Run the script in Google Colab (recommended, since it uses `google.colab.files` for uploads and `google.colab.output` for webcam access), or adapt the upload/webcam sections to use local file paths if running elsewhere.

### Run the Streamlit App Locally
```bash
streamlit run app_streamlit.py
```
Then open the local URL Streamlit prints (typically `http://localhost:8501`).

### Expose It Publicly (optional)
```python
from pyngrok import ngrok
import os

ngrok.set_auth_token(os.environ["NGROK_AUTH_TOKEN"])  # set this in your environment, never hardcode it
public_url = ngrok.connect(8501)
print("Public URL:", public_url)
```

> ⚠️ **Security note:** Never commit an ngrok auth token (or any API key) directly into your code. Store it as an environment variable or in a `.env` file that's excluded via `.gitignore`, and rotate any token that has already been exposed.

## Training on Custom / COCO128 Data

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data="dataset/coco128/data.yaml",
    epochs=10,
    imgsz=640,
    project="YOLO_Training",
    name="yolov8n_custom"
)
```

## Future Improvements

- Swap `yolov8n.pt` for a larger checkpoint (`yolov8s/m/l/x.pt`) for higher accuracy at the cost of speed.
- Add real-time webcam streaming (rather than single-frame capture) using `streamlit-webrtc`.
- Persist detection logs/history to a database instead of a session-only DataFrame.
- Containerize the Streamlit app with Docker for easier deployment beyond ngrok.
- Fix the video-processing loop so it doesn't release the writer/reader early inside the frame-count check (currently `cap.release()` and `out.release()` are called inside the `if frame_count % 100 == 0` block, which stops processing after the first 100 frames).

