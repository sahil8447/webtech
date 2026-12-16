# Real-Time Object Detection

A Python app using OpenCV DNN, MobileNet SSD and Gradio. Inference runs on the server CPU. No GPU or API key is needed.

## From input to prediction

Use the same detector to explore a single photo, inspect camera frames or annotate a saved clip. Lower the threshold to see more candidates and raise it to filter less confident predictions.

```mermaid
flowchart LR
  Input[Photo, camera or video] --> RGB[RGB frame]
  RGB --> Blob[300 × 300 input]
  Blob --> Net[MobileNet SSD]
  Net --> Filter[Confidence filter]
  Filter --> Output[Labels and boxes]
```

[The detector](detector.py) serializes access to a shared network, clips coordinates to frame bounds and draws on a copy. [The interface](app.py) converts OpenCV video frames between BGR and RGB and writes a silent MP4.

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

## Verify the result

Select the sample at 0.50 confidence. Look for the dog and bicycle in the table and check the corresponding boxes. [The test suite](test_detector.py) also checks a blank frame and the maximum threshold. Camera access and video playback need separate device checks.

## Next improvements

Add a video round-trip regression test, measure end-to-end camera latency on representative hardware and provide an option to retain the original audio.
