"""Sends pictures to the anomaly endpoint and prints the answers (standard library only).

EDGE_ENDPOINT_KEY=... python smoke_test.py --url URL --images DIR|FILE [--count N] [--expect-normal]
--expect-normal exits 1 if any picture has a defect box.
"""

import argparse
import base64
import json
import os
import sys
import time
import urllib.request
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True, help="scoring URI of the endpoint")
    parser.add_argument("--images", required=True, help="picture or folder of pictures")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--expect-normal", action="store_true", help="exit 1 if a picture has a box")
    args = parser.parse_args(argv)

    key = os.environ.get("EDGE_ENDPOINT_KEY")
    if not key:
        print("Set EDGE_ENDPOINT_KEY to the key of the endpoint", file=sys.stderr)
        return 2
    path = Path(args.images)
    pictures = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    totals, with_boxes = {"round_trip_ms": 0.0, "inference_ms": 0.0}, 0
    for picture in pictures[:args.count]:
        body = json.dumps({"input_data": {"data": [base64.b64encode(picture.read_bytes()).decode()]}}).encode()
        request = urllib.request.Request(args.url, body, {"Content-Type": "application/json",
                                                          "Authorization": f"Bearer {key}"})
        started = time.time()
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read())[0]
        round_trip = (time.time() - started) * 1000
        inference = result.get("timings", {}).get("inference_ms", 0.0)
        totals["round_trip_ms"] += round_trip
        totals["inference_ms"] += inference
        with_boxes += bool(result["boxes"])
        boxes = [{"score": round(b["score"], 3), **{k: round(v, 3) for k, v in b["box"].items()}} for b in result["boxes"]]
        print(f"{picture.name}: anomaly_score {result['anomaly_score']:.3f}, round trip {round_trip:.0f} ms, "
              f"inference {inference:.1f} ms, boxes {boxes}")
    n = min(len(pictures), args.count)
    print(f"{n} picture(s), {with_boxes} with boxes, average round trip {totals['round_trip_ms'] / max(n, 1):.0f} ms, "
          f"inference {totals['inference_ms'] / max(n, 1):.1f} ms")
    return 1 if args.expect_normal and with_boxes else 0


if __name__ == "__main__":
    raise SystemExit(main())
