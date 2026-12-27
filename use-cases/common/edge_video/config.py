"""Settings of the pipeline. Every option can also come from an environment variable: --fps is EDGE_FPS."""

import argparse
import os


def parse_args(argv=None, extra=None) -> argparse.Namespace:
    """extra(add) adds the options of a use case, e.g. add("belt-speed", 30, "speed of the belt", int)."""
    parser = argparse.ArgumentParser(prog="edge_video", description=__doc__)

    def add(name, default, help_text, type_=str, **kwargs):
        env = "EDGE_" + name.replace("-", "_").upper()
        value = os.getenv(env)
        if value:
            # argparse checks the choices only on the command line, hence the variable is checked here
            try:
                default_value = type_(value)
            except ValueError:
                parser.error(f"{env}: invalid value '{value}'")
            if default_value not in kwargs.get("choices", [default_value]):
                parser.error(f"{env}: '{value}' is not one of {kwargs['choices']}")
        else:
            default_value = default
        parser.add_argument(f"--{name}", type=type_, default=default_value,
                            help=f"{help_text} (default: {default})", **kwargs)

    add("source", "/dev/video2", "camera device, picture or video file, or 'test' for a generated picture")
    add("width", 1280, "picture width", int)
    add("height", 720, "picture height", int)
    add("fps", 24.0, "frame rate of the output, any value up to what the camera can do", float)
    add("exposure-ms", 0.0, "fixed exposure time in ms, 0 is automatic", float)
    add("gain", -1, "camera gain with fixed exposure (0-255), -1 leaves it unchanged", int)
    add("power-line", 50, "mains frequency against flickering light, Hz", int, choices=[0, 50, 60])

    add("detector", "endpoint", "'endpoint' calls Azure ML, 'none' only streams the video", choices=["endpoint", "none"])
    add("endpoint-url", "http://127.0.0.1/api/v1/endpoint/yolov5-qnn/score",
        "scoring address of the endpoint, its key comes from the EDGE_ENDPOINT_KEY variable")
    add("endpoint-timeout", 1.0, "give up a request after this many seconds", float)
    add("endpoint-size", 640, "longer side of the picture that is sent, the input size of the model is enough", int)
    add("workers", 4, "parallel requests, not more than the instances of the deployment", int)
    add("confidence", 0.0, "drop the objects below this score, the endpoint has its own limit too", float)
    add("iou", 0.4, "boxes with a bigger overlap are merged, 0 turns it off", float)

    add("encoder", "hardware", "H.264 encoder", choices=["hardware", "software"])
    add("encoder-device", "/dev/video1", "device of the hardware encoder")
    add("bitrate", 4_000_000, "video bitrate, bit/s", int)
    add("url", "rtsp://127.0.0.1:8554/video", "RTSP address where the video is published")

    add("video-delay", 0.25, "time between the capture and the output of a picture, seconds; "
        "a picture whose answer is slower gets the previous boxes", float)
    add("control-max-age", 0.5, "stop the actuators if the newest result is older, seconds", float)
    add("stats-interval", 10.0, "seconds between two statistics lines", float)
    if extra:
        extra(add)

    args = parser.parse_args(argv)
    if args.width < 16 or args.height < 16 or args.width % 2 or args.height % 2:
        parser.error("width and height have to be even numbers, at least 16")
    if not 0 <= args.confidence < 1 or not 0 <= args.iou <= 1:
        parser.error("confidence and iou have to be between 0 and 1")
    if args.video_delay < 0:
        parser.error("video-delay can't be negative")
    for name in ("fps", "workers", "endpoint_timeout", "endpoint_size", "bitrate",
                 "control_max_age", "stats_interval"):
        if getattr(args, name) <= 0:
            parser.error(f"{name.replace('_', '-')} has to be positive")
    return args
