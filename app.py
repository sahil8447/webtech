import tempfile
from pathlib import Path

import cv2
import gradio as gr

from detector import Detector, LABELS
from setup_assets import ASSETS

cv2.setNumThreads(2)
model = Detector()


def detect(frame, confidence):
    if frame is None:
        return None, []
    return model.annotate(frame, confidence)


def video_detect(path, confidence):
    if not path:
        raise gr.Error("Choose a video first.")
    capture = cv2.VideoCapture(path)
    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 30
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if writer is None:
                output = str(Path(tempfile.mkdtemp()) / "detections.mp4")
                writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, frame.shape[1::-1])
                if not writer.isOpened():
                    raise gr.Error("Cannot create MP4 output.")
            annotated, _ = detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), confidence)
            writer.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
        if writer is None:
            raise gr.Error("Could not decode any frames.")
        return output
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def results():
    return [gr.Image(label="Detections", interactive=False, format="png"),
            gr.Dataframe(headers=["Object", "Confidence (%)"],
                         datatype=["str", "number"], interactive=False, label="Objects in frame")]


with gr.Blocks(title="Real-Time Object Detection", theme=gr.themes.Soft(
        primary_hue="teal"), analytics_enabled=False) as demo:
    gr.Markdown("# Real-Time Object Detection\nMobileNet SSD · 20 object classes · CPU inference")
    confidence = gr.Slider(0.1, 1, value=0.5, step=0.05, label="Minimum confidence")
    with gr.Tab("Photo"):
        with gr.Row():
            with gr.Column():
                photo = gr.Image(label="Source", type="numpy", sources=["upload", "clipboard"])
                gr.Examples([[str(ASSETS / "dog.jpg")]], inputs=[photo], label="Try a sample")
                run = gr.Button("Detect objects", variant="primary")
            with gr.Column():
                photo_outputs = results()
        run.click(detect, [photo, confidence], photo_outputs, api_name="detect")
    with gr.Tab("Live camera"):
        gr.Markdown("Allow camera access to stream frames to this server. Stop the camera when finished.")
        with gr.Row():
            camera = gr.Image(sources=["webcam"], type="numpy", streaming=True, label="Camera")
            with gr.Column():
                live_outputs = results()
        camera.stream(detect, [camera, confidence], live_outputs, stream_every=0.1,
                      time_limit=30, concurrency_id="camera", api_name="live")
    with gr.Tab("Video"):
        with gr.Row():
            clip = gr.Video(sources=["upload"], label="Source video")
            rendered = gr.Video(label="Annotated video · silent", format="mp4", interactive=False)
        gr.Button("Process video", variant="primary").click(
            video_detect, [clip, confidence], rendered, api_name="video")
    with gr.Accordion("Supported objects", open=False):
        gr.Markdown(", ".join(LABELS[1:]))


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
