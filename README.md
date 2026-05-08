# Tapo Stream

A simple local surveillance assistant that reads an RTSP camera feed, detects people with YOLOv8, filters motion with background subtraction, and sends Telegram alerts using Ollama image analysis.

## Features

- Live RTSP video capture
- Person detection with `ultralytics.YOLO`
- Motion filtering using OpenCV background subtraction
- Background AI narration via `ollama`
- Alert delivery through Telegram photo messages
- Low-CPU main loop with a background analysis thread

## Requirements

- Python 3.10+
- `opencv-python`
- `ultralytics`
- `requests`
- `pillow`
- Ollama CLI installed and configured locally
- A downloaded Ollama model such as `moondream`

## Setup

1. Clone or copy the repo into a single directory.
2. Install Ollama on your desktop and configure it according to the Ollama docs.
3. Pull the model used by the app:

```powershell
ollama pull moondream
```

4. Create a Python virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

5. Install Python dependencies:

```powershell
python -m pip install -U pip
python -m pip install .
```

6. Create `telegram.env` in the project root with:

```text
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
RTSP_URL=rtsp://your_camera_stream
```

7. Ensure the YOLO model file exists:

- `yolov8n.pt`

## Running

Run the app from the project root:

```powershell
uv run main.py
```

The program will open a preview window named `Tapo Stream`. Press `q` or `Esc` to exit.

## Notes

- Do not commit `telegram.env` or any secret tokens to source control.
- If the video window does not appear, make sure your environment supports OpenCV GUI windows.
- The application writes alerts only to Telegram and does not use a separate log file.

## Customization

- Change `PERSON_CONFIDENCE_THRESHOLD` and `MOTION_THRESHOLD` in `main.py` for sensitivity tuning.
- Modify `MODEL_NAME` if you want to switch Ollama models.
- Adjust the `DRIVEWAY_POLYGON` coordinates to match your ROI.
