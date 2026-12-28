"""Counts the defects: one defect is visible in many pictures, it is followed along the belt and counted once."""

import threading
from dataclasses import dataclass
from datetime import UTC, datetime

# Relative to the picture size. A box belongs to a track if it moved this far along the belt (negative is backwards,
# the noise of a standing box) and this far across it.
ALONG_MIN, ALONG_MAX = -0.03, 0.25
ACROSS_MAX = 0.08
LOST_SECONDS = 1.0  # a track which is not seen for this long is gone (a counted one only while the belt moves)


@dataclass
class Track:
    x: float
    y: float
    seen: float
    hits: int = 0


class DefectTracker:
    """direction is the movement of the belt in the picture: -1 right to left, 1 left to right.

    The belt is not treated as a loop: a defect which comes back is a new one.
    """

    def __init__(self, direction: int = -1, min_hits: int = 3):
        self.direction, self.min_hits = direction, max(1, min_hits)
        self.tracks: list[Track] = []
        self.lock = threading.Lock()  # update() and reset() come from different threads
        self.reset()

    def reset(self) -> None:
        """The tracks stay, so a defect in view is not counted again."""
        with self.lock:
            self.defects = 0
            self.since = datetime.now(UTC)

    def update(self, detections, t: float, moving: bool) -> None:
        """The boxes of one analysed picture, t is its capture time."""
        with self.lock:
            if not moving:  # a counted defect in view stays while the belt stands, flickers still expire
                for track in self.tracks:
                    if track.hits >= self.min_hits:
                        track.seen = t
            self.tracks = [track for track in self.tracks if t - track.seen <= LOST_SECONDS]

            pairs = []
            for i, track in enumerate(self.tracks):
                for j, item in enumerate(detections):
                    x, y = item.center
                    along, across = (x - track.x) * self.direction, abs(y - track.y)
                    if ALONG_MIN <= along <= ALONG_MAX and across <= ACROSS_MAX:
                        pairs.append((abs(x - track.x) + across, i, j))
            matched, used = {}, set()  # box -> track, the closest pairs first
            for _, i, j in sorted(pairs):
                if i not in used and j not in matched:
                    matched[j] = self.tracks[i]
                    used.add(i)

            for j, item in enumerate(detections):
                track = matched.get(j)
                if track is None:
                    track = Track(*item.center, t)
                    self.tracks.append(track)
                track.x, track.y = item.center
                track.seen = t
                track.hits += 1
                if track.hits == self.min_hits:
                    self.defects += 1
