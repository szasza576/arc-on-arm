"""Draws the defects in red on the video, counts them, and serves the web page which also starts and stops the belt."""

from pathlib import Path

import cv2

from edge_video.config import parse_args
from edge_video.control import Controller
from edge_video.pipeline import run
from edge_video.web import WebServer
from legohat import Belt

from .tracker import DefectTracker

PAGE = Path(__file__).with_name("page.html")
RED = (0, 0, 255)


def add_settings(add):
    add("web-port", 8080, "port of the web page", int)
    add("belt-driver", "buildhat", "'fake' only records the commands, 'none' has no belt",
        choices=["buildhat", "fake", "none"])
    add("belt-serial", "/dev/legohat-serial", "serial device of the Build HAT")
    add("belt-speed", 30, "speed of the belt, -100..100, the sign is the direction", int)
    add("track-direction", -1, "movement of the belt in the picture, -1 right to left, 1 left to right", int,
        choices=[-1, 1])
    add("track-min-hits", 3, "number of pictures which are needed to count a defect", int)


class AnomalyController(Controller):
    """Gives the results to the tracker. It has no stop(): the belt does not depend on the inspection."""

    def __init__(self, tracker: DefectTracker, belt: Belt):
        self.tracker, self.belt = tracker, belt

    def decide(self, result):
        # Without a belt control the belt may move at any time
        moving = self.belt.status()["state"] in ("running", "off")
        self.tracker.update(result.detections, result.captured_at, moving)


def draw_defects(frame, detections) -> None:
    height, width = frame.shape[:2]
    thickness = max(2, round(height / 240))
    for item in detections:
        x1, y1 = round(item.left * width), round(item.top * height)
        x2, y2 = round(item.right * width), round(item.bottom * height)
        cv2.rectangle(frame, (x1, y1), (x2, y2), RED, thickness)
        cv2.putText(frame, f"{item.score:.0%}", (x1, max(y1 - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, height / 900, RED,
                    thickness)


def main(argv=None) -> None:
    args = parse_args(argv, add_settings)
    tracker = DefectTracker(args.track_direction, args.track_min_hits)
    belt = Belt(args.belt_driver, args.belt_serial, args.belt_speed)

    def status(_body=None):
        return {"defects": tracker.defects, "since": tracker.since.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "belt": belt.status()}

    def reset(_body):
        tracker.reset()
        return status()

    def start(body):
        belt.start(body.get("speed"))
        return status()

    def stop(_body):
        belt.stop()
        return status()

    web = WebServer(args.web_port, PAGE.read_text(encoding="utf-8"), status,
                    {"reset": reset, "start": start, "stop": stop})
    try:
        web.start()
        run(args, AnomalyController(tracker, belt), drawer=draw_defects)
    finally:
        web.close()
        belt.close()


if __name__ == "__main__":
    main()
