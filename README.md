# Real-Time Object Detection

A Python app using OpenCV DNN, MobileNet SSD and Gradio. Inference runs on the server CPU. No GPU or API key is needed.

## Run locally

Use Python 3.12 with curl and FFmpeg on PATH. From the project directory on Linux or macOS, run

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python setup_assets.py
.venv/bin/python -m unittest -v
.venv/bin/python app.py
```

Open the address printed in the terminal on port 7860. The first setup downloads and checks the model and sample photo. Subsequent runs need only the last command.

- **Photo** — Select the sample or upload a picture, then click **Detect objects**.
- **Live camera** — Use localhost or a secure HTTPS connection and allow camera access. Frames are sent to the Python server for analysis. The app requests a frame every 100 ms. Actual throughput depends on CPU and network speed.
- **Video** — Upload a clip and click **Process video** to download an annotated, silent MP4. Processing takes place frame by frame.

Adjust minimum confidence to hide weaker predictions. The model recognizes 20 Pascal VOC classes listed in the app and may misclassify other objects. Counts apply to the current frame. The app does not track identities. Use trusted media on a private server. Temporary uploads and results may remain on disk.

## Sources

[MobileNet SSD model and network](https://github.com/chuanqi305/MobileNet-SSD) and [Darknet sample photo](https://github.com/pjreddie/darknet/blob/master/data/dog.jpg) are downloaded separately. See the source repositories for usage terms.
