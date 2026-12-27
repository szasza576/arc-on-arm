# Common video pipeline

The shared base of the use cases. It reads a USB camera, sends the pictures to the Azure ML endpoint of the board over its REST API, draws a box around the objects and publishes the result as an H.264 video. The detections also go to a control thread, where a use case can drive its motors.

```mermaid
flowchart LR
    camera[USB camera] -->|numbered pictures| output["Output thread<br/>draw, hardware H.264 encoder"]
    camera --> workers["4 worker threads"]
    workers <-->|REST| endpoint["Azure ML endpoint<br/>4 instances on the NPU"]
    workers -->|boxes| output
    output --> mediamtx[MediaMTX]
    mediamtx --> vlc[VLC, RTSP]
    mediamtx --> browser[Browser, WebRTC]
    workers -->|newest detections| control[Control thread]
    control -.-> motors[LEGO HAT, later]
```

The requests run in parallel, so the answers can arrive late or in a different order. Hence:
- The pictures are numbered and leave in the original order, each one 250 ms after it was taken (`EDGE_VIDEO_DELAY`).
- If the answer is not there until then, or all instances were busy, then the picture gets the boxes of the newest known result (maximum 0.5 s old). The video doesn't wait for it.
- The control thread gets each result at once, without this delay. It never gets repeated boxes or a result which was overtaken by a newer one.

# Run it on the Tachyon

You need the [endpoint](../../azureml/azureml-readme.md) running on the board. Query its address and key from Azure ML and pass them to the board. This way the key isn't written into a file by you, but Docker stores it in the settings of the container.

```bash
# On the board, one time
git clone https://github.com/szasza576/arc-on-arm.git
cd arc-on-arm/use-cases/common
docker compose build

# On the machine where you use the Azure CLI
ENDPOINT="--resource-group arc-on-arm --workspace-name arconarm --name yolov5-qnn"
{
  az ml online-endpoint get-credentials $ENDPOINT --query primaryKey -o tsv
  az ml online-endpoint show $ENDPOINT --query scoring_uri -o tsv
} | ssh particle@<board IP> 'read -r EDGE_ENDPOINT_KEY; read -r EDGE_ENDPOINT_URL
  export EDGE_ENDPOINT_KEY EDGE_ENDPOINT_URL
  cd arc-on-arm/use-cases/common && docker compose up -d'
```

Use `docker compose stop` and `docker compose start` on the board to pause it, these keep the key. After `docker compose down` you have to pass the key again.

Watch the video:
- Browser: `http://<board IP>:8889/video`
- VLC: Media / Open Network Stream: `rtsp://<board IP>:8554/video`

Anybody on the network can watch the video without a password. Only the board itself can publish. Change [mediamtx.yml](mediamtx.yml) if this is not fine for you.

# Settings

Each setting is a command line option and an environment variable too (`--fps` is `EDGE_FPS`). `python -m edge_video --help` lists all of them. The compose file passes on only the variables which are listed in it. The most important ones:

| Variable | Default | Meaning |
|---|---|---|
| `EDGE_WIDTH`, `EDGE_HEIGHT` | 1280, 720 | Resolution, the camera shall support it |
| `EDGE_FPS` | 24 | Frame rate. If the camera doesn't have this mode then a faster one is used and the extra pictures are dropped |
| `EDGE_EXPOSURE_MS` | 0 | Fixed exposure time in ms, 0 is automatic. It shall be shorter than the time of one frame |
| `EDGE_GAIN` | -1 | Gain with fixed exposure (0-255), -1 leaves it unchanged |
| `EDGE_BITRATE` | 4000000 | Video bitrate in bit/s |
| `EDGE_WORKERS` | 4 | Number of parallel requests. It shall be the same as the number of the instances, more would be refused |
| `EDGE_VIDEO_DELAY` | 0.25 | Time between the capture and the output of a picture in seconds |
| `EDGE_CONFIDENCE` | 0 | Drops the objects below this score. The endpoint has its own limit too |
| `EDGE_IOU` | 0.4 | Boxes with a bigger overlap than this are merged, 0 turns it off |

The program changes the settings of the camera and they stay so after the exit.

# Frame rates

The Logitech C922 supports these frame rates in 720p (MJPEG): **5, 7.5, 10, 15, 20, 24, 30 and 60 fps**. You can set any other value too, then the camera runs in the next faster mode and the extra pictures are dropped. For example 25 fps is made from 30 fps. List the modes of your camera with this command:

```bash
v4l2-ctl -d /dev/video2 --list-frameintervals=width=1280,height=720,pixelformat=MJPG
```

The automatic exposure of the camera lowers the frame rate in the dark by default (15 fps instead of 30). The pipeline turns this off.

Measured on the Tachyon in 720p with 4 endpoint instances and 4 workers, 1 minute for each:

| | 15 fps | 24 fps | 25 fps | 30 fps |
|---|---|---|---|---|
| Video output | 15 fps | 24 fps | 25 fps | 30 fps |
| Pictures missing from the video | 0 | 0 | 0 | 0 |
| Analysed pictures per second | 15 | 23.7 | 23.6 | 26 |
| Pictures with their own answer | ~100% | 99% | 94% | 87% |
| Response time of the endpoint | 100-110 ms | 95-100 ms | 106-114 ms | 100-111 ms |
| CPU usage of the pipeline | 0.9 core | 1.15 cores | 1.35 cores | 1.4 cores |
| CPU usage of the whole board | 50% | 63% | 71% | 73% |
| Hottest sensor after 1 minute | 86 °C | 87 °C | 90 °C | 89 °C |

- 24 fps is the best choice with this setup. The 4 instances can analyse about 26 pictures per second, above that more and more pictures get the previous boxes.
- 25 fps is worse than 24 because the camera doesn't have this mode, so the pictures arrive unevenly.
- The temperatures are only informative, the tests didn't start from the same temperature (the 25 fps one started on a warm board). The board needs cooling for continuous use.

# Statistics

The program logs a line in every 10 seconds (`docker compose logs -f video`):
- `captured`, `streamed`: frame rate of the camera and of the video. `lost` is the number of the pictures which are missing from the video.
- `analysed`: how many pictures got an answer in a second, and the average response time.
- `pictures without own boxes`: `busy` had no free instance, `late` got the answer after the video delay, `failed` got an error.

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

# Build a use case on it

A use case is its own Python package which plugs into the pipeline, it never copies the common code. See [anomaly](../anomaly/README.md) for an example.

| Part | How |
|---|---|
| Settings | `parse_args(extra=f)`: `f(add)` adds options, `add("belt-speed", 30, "help", int)` is `--belt-speed` and `EDGE_BELT_SPEED` |
| Control | a `Controller`, see above |
| Drawing on the video | `run(args, controller, drawer=f)`: `f(frame, detections)` draws in place instead of the default boxes |
| Web page | `web.WebServer(port, html, status, actions)`: `GET /`, `GET /api/status`, `POST /api/<action>`. No authentication |
| LEGO conveyor belt | `legohat.Belt(driver, serial, speed)`: motors on port A and B of the Build HAT, needs `buildhat`. Drivers: `buildhat`, `fake`, `none` |

The container of a use case takes the common code from this directory, see its Dockerfile and compose file.

# Tests

The tests need neither the board nor a camera nor the endpoint:

```bash
pip install numpy opencv-python-headless pytest
python -m pytest
```

`--source` accepts a picture, a video file or `test` as well. With `--detector none --encoder software` the program runs on any machine which has FFmpeg.
