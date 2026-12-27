# Common video pipeline

The shared base of the use cases. It reads a USB camera, runs the YOLOv5 model on the NPU of the Tachyon, draws a box around the objects and publishes the result as an H.264 video. The detections also go to a control thread, where a use case can drive its motors.

```mermaid
flowchart LR
    camera[USB camera] --> workers["Worker threads<br/>decode, NPU, draw"]
    workers --> output["Output thread<br/>hardware H.264 encoder"]
    output --> mediamtx[MediaMTX]
    mediamtx --> vlc[VLC, RTSP]
    mediamtx --> browser[Browser, WebRTC]
    workers -->|newest detections| control[Control thread]
    control -.-> motors[LEGO HAT, later]
```

Every stage drops pictures if the next one is slow, so the delay doesn't grow. A slow or broken video output doesn't block the control thread.

# Run it on the Tachyon

You need the [QNN image](../../azureml/arm-yolo-env-qnn/Dockerfile) in the local registry of the board, because it has the NPU libraries. The model directory shall contain `model.qdq.onnx`, `settings.json` and `labels.json`.

```bash
cd use-cases/common
export MODEL_DIR=/path/to/model
docker compose up --build
```

Watch the video:
- Browser: `http://<board IP>:8889/video`
- VLC: Media / Open Network Stream: `rtsp://<board IP>:8554/video`

Anybody on the network can watch the video without a password. Only the board itself can publish. Change [mediamtx.yml](mediamtx.yml) if this is not fine for you.

# Settings

Each setting is a command line option and an environment variable too (`--fps` is `EDGE_FPS`). `python -m edge_video --help` lists all of them. The compose file passes on only the variables which are listed in it. The most important ones:

| Variable | Default | Meaning |
|---|---|---|
| `EDGE_WIDTH`, `EDGE_HEIGHT` | 1280, 720 | Resolution, the camera shall support it |
| `EDGE_FPS` | 25 | Frame rate. If the camera doesn't have this mode then a faster one is used and the extra pictures are dropped |
| `EDGE_EXPOSURE_MS` | 0 | Fixed exposure time in ms, 0 is automatic. It shall be shorter than the time of one frame |
| `EDGE_GAIN` | -1 | Gain with fixed exposure (0-255), -1 leaves it unchanged |
| `EDGE_BITRATE` | 4000000 | Video bitrate in bit/s |
| `EDGE_WORKERS` | 3 | Number of pictures which are analysed in parallel |
| `EDGE_CONFIDENCE` | 0 | Minimum score, 0 takes it from the settings of the model |
| `EDGE_IOU` | 0.4 | Boxes with a bigger overlap than this are merged, 0 takes it from the settings of the model |

The Logitech C922 supports 5, 7.5, 10, 15, 20, 24, 30 and 60 fps in 720p MJPEG. Its automatic exposure lowers the frame rate in the dark by default (15 fps instead of 30), the pipeline turns this off.

The program changes the settings of the camera and they stay so after the exit.

# Add your own control

Inherit from `Controller` and start the pipeline with it:

```python
from edge_video.config import parse_args
from edge_video.control import Controller
from edge_video.pipeline import run


class MyController(Controller):
    def decide(self, result):
        for item in result.detections:
            print(item.label, item.score, item.center)

    def stop(self):
        print("stop the motors")


run(parse_args(), MyController())
```

- `decide()` always gets the newest result. Older ones are skipped if it is slow.
- `stop()` is called if the newest result is older than `--control-max-age` (0.5 s), if `decide()` fails and at the exit.
- It can't interrupt a running `decide()`, so don't wait in that for the motors.

# Tests

The tests need neither the board nor a camera:

```bash
pip install numpy opencv-python-headless pytest
python -m pytest
```

`--source` accepts a picture, a video file or `test` as well. With `--detector none --encoder software` the program runs on any machine which has FFmpeg.
