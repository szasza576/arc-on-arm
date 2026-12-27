"""The small part of the Linux V4L2 API that the pipeline needs: camera settings and the hardware H.264 encoder.

FFmpeg 6.1 crashes with the encoder of the Tachyon (h264_v4l2m2m on the qcom-iris driver), hence it is driven directly.
The structures follow linux/videodev2.h on a 64-bit system.
"""

import ctypes as c
import errno
import fcntl
import mmap
import os
import select

import numpy as np

u8, u16, u32, s32 = c.c_uint8, c.c_uint16, c.c_uint32, c.c_int32


class PlaneFormat(c.Structure):
    _fields_ = [("sizeimage", u32), ("bytesperline", u32), ("reserved", u16 * 6)]


class PixFormatMplane(c.Structure):
    _fields_ = [("width", u32), ("height", u32), ("pixelformat", u32), ("field", u32), ("colorspace", u32),
                ("plane_fmt", PlaneFormat * 8), ("num_planes", u8), ("flags", u8), ("ycbcr_enc", u8),
                ("quantization", u8), ("xfer_func", u8), ("reserved", u8 * 7)]


class FormatUnion(c.Union):
    _fields_ = [("pix_mp", PixFormatMplane), ("raw", u8 * 200), ("align", c.c_uint64)]


class Format(c.Structure):
    _fields_ = [("type", u32), ("fmt", FormatUnion)]


class PlaneMem(c.Union):
    _fields_ = [("mem_offset", u32), ("userptr", c.c_ulong), ("fd", s32)]


class Plane(c.Structure):
    _fields_ = [("bytesused", u32), ("length", u32), ("m", PlaneMem), ("data_offset", u32), ("reserved", u32 * 11)]


class BufferMem(c.Union):
    _fields_ = [("offset", u32), ("userptr", c.c_ulong), ("planes", c.POINTER(Plane)), ("fd", s32)]


class Buffer(c.Structure):
    _fields_ = [("index", u32), ("type", u32), ("bytesused", u32), ("flags", u32), ("field", u32),
                ("tv_sec", c.c_long), ("tv_usec", c.c_long), ("timecode", u32 * 4), ("sequence", u32), ("memory", u32),
                ("m", BufferMem), ("length", u32), ("reserved2", u32), ("request_fd", s32)]


class RequestBuffers(c.Structure):
    _fields_ = [("count", u32), ("type", u32), ("memory", u32), ("capabilities", u32), ("flags", u32)]


class StreamParm(c.Structure):
    _fields_ = [("type", u32), ("capability", u32), ("mode", u32), ("numerator", u32), ("denominator", u32),
                ("rest", u8 * 184)]


class Selection(c.Structure):
    _fields_ = [("type", u32), ("target", u32), ("flags", u32), ("left", s32), ("top", s32), ("width", u32),
                ("height", u32), ("reserved", u32 * 9)]


class Control(c.Structure):
    _fields_ = [("id", u32), ("value", s32)]


class FrameInterval(c.Structure):
    _fields_ = [("index", u32), ("pixel_format", u32), ("width", u32), ("height", u32), ("type", u32),
                ("numerator", u32), ("denominator", u32), ("rest", u32 * 4), ("reserved", u32 * 2)]


def _ioc(direction, number, struct):
    return direction << 30 | c.sizeof(struct) << 16 | ord("V") << 8 | number


S_FMT = _ioc(3, 5, Format)
REQBUFS = _ioc(3, 8, RequestBuffers)
QUERYBUF = _ioc(3, 9, Buffer)
QBUF = _ioc(3, 15, Buffer)
DQBUF = _ioc(3, 17, Buffer)
STREAMON = _ioc(1, 18, s32)
STREAMOFF = _ioc(1, 19, s32)
S_PARM = _ioc(3, 22, StreamParm)
S_CTRL = _ioc(3, 28, Control)
ENUM_FRAMEINTERVALS = _ioc(3, 75, FrameInterval)
S_SELECTION = _ioc(3, 95, Selection)

CAPTURE, OUTPUT = 9, 10  # multiplanar queues; for an encoder OUTPUT takes the raw pictures, CAPTURE gives the H.264
MEMORY_MMAP = 1
FLAG_ERROR = 0x40

EXPOSURE_AUTO, EXPOSURE_ABSOLUTE, EXPOSURE_DYNAMIC_FRAMERATE = 0x9A0901, 0x9A0902, 0x9A0903
GAIN, POWER_LINE = 0x980913, 0x980918
GOP_SIZE, BITRATE_MODE, BITRATE, BITRATE_PEAK = 0x9909CB, 0x9909CE, 0x9909CF, 0x9909D0
H264_PROFILE, PROFILE_MAIN = 0x990A6B, 2


def fourcc(code: str) -> int:
    return int.from_bytes(code.encode(), "little")


def set_control(fd: int, control: int, value: int) -> None:
    fcntl.ioctl(fd, S_CTRL, Control(control, value))


def frame_rates(device: str, width: int, height: int, pixel_format: str) -> list[float]:
    """The frame rates that the camera offers at this resolution, empty if the resolution is not supported."""
    rates = []
    fd = os.open(device, os.O_RDWR)
    try:
        while True:
            item = FrameInterval(index=len(rates), pixel_format=fourcc(pixel_format), width=width, height=height)
            try:
                fcntl.ioctl(fd, ENUM_FRAMEINTERVALS, item)
            except OSError as error:
                if error.errno != errno.EINVAL:
                    raise
                return sorted(rates)
            if item.type != 1:  # only cameras with a discrete list
                return sorted(rates)
            rates.append(item.denominator / item.numerator)
    finally:
        os.close(fd)


class H264Encoder:
    """Synchronous encoder: one NV12 picture in, one H.264 access unit out. There are no B-frames, so no delay."""

    def __init__(self, device: str, width: int, height: int, fps: float, bitrate: int):
        self.width, self.height = width, height
        self.maps: dict[int, list[mmap.mmap]] = {OUTPUT: [], CAPTURE: []}
        self.count = 0
        self.fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
        try:
            self._setup(fps, bitrate)
        except BaseException:
            self.close()
            raise

    def _setup(self, fps, bitrate):
        self._set_format(CAPTURE, "H264", sizeimage=2 * 1024 * 1024)
        raw = self._set_format(OUTPUT, "NV12")
        self.stride, self.rows = raw.plane_fmt[0].bytesperline, raw.height
        if raw.pixelformat != fourcc("NV12") or self.stride < self.width or self.rows < self.height:
            raise RuntimeError(f"the encoder does not accept {self.width}x{self.height} NV12 pictures")
        # The driver rounds the height up (720 -> 736), the crop hides the extra rows from the viewer.
        # Selections use the single-plane buffer type also for multiplanar queues.
        crop = Selection(type=2, target=0, width=self.width, height=self.height)
        fcntl.ioctl(self.fd, S_SELECTION, crop)
        if (crop.width, crop.height) != (self.width, self.height):
            raise RuntimeError(f"the encoder can only crop to {crop.width}x{crop.height}")
        fcntl.ioctl(self.fd, S_PARM, StreamParm(type=OUTPUT, numerator=1000, denominator=round(fps * 1000)))
        for control, value in ((BITRATE_MODE, 0), (BITRATE_PEAK, bitrate * 3 // 2), (BITRATE, bitrate),
                               (GOP_SIZE, max(1, round(fps))), (H264_PROFILE, PROFILE_MAIN)):
            set_control(self.fd, control, value)
        self.free = self._allocate(OUTPUT)
        for index in self._allocate(CAPTURE):
            self._queue(CAPTURE, index)
        for queue in (OUTPUT, CAPTURE):
            fcntl.ioctl(self.fd, STREAMON, s32(queue))

    def _set_format(self, queue, code, sizeimage=0) -> PixFormatMplane:
        fmt = Format(type=queue)
        pix = fmt.fmt.pix_mp
        pix.width, pix.height, pix.pixelformat, pix.num_planes = self.width, self.height, fourcc(code), 1
        pix.field, pix.plane_fmt[0].sizeimage = 1, sizeimage
        fcntl.ioctl(self.fd, S_FMT, fmt)
        return pix

    def _allocate(self, queue) -> list[int]:
        request = RequestBuffers(count=4, type=queue, memory=MEMORY_MMAP)
        fcntl.ioctl(self.fd, REQBUFS, request)
        for index in range(request.count):
            buffer, plane = self._buffer(queue, index)
            fcntl.ioctl(self.fd, QUERYBUF, buffer)
            self.maps[queue].append(mmap.mmap(self.fd, plane.length, offset=plane.m.mem_offset))
        return list(range(request.count))

    @staticmethod
    def _buffer(queue, index=0):
        plane = Plane()
        buffer = Buffer(index=index, type=queue, memory=MEMORY_MMAP, length=1, field=1)
        buffer.m.planes = c.pointer(plane)
        return buffer, plane

    def _queue(self, queue, index, used=0):
        buffer, plane = self._buffer(queue, index)
        plane.bytesused, plane.length = used, len(self.maps[queue][index])
        buffer.tv_sec, buffer.tv_usec = divmod(self.count, 1_000_000)
        fcntl.ioctl(self.fd, QBUF, buffer)

    def _dequeue(self, queue, timeout=1.0):
        poll = select.poll()
        poll.register(self.fd, select.POLLIN if queue == CAPTURE else select.POLLOUT)
        if not poll.poll(timeout * 1000):
            raise TimeoutError("the hardware encoder does not answer")
        buffer, plane = self._buffer(queue)
        fcntl.ioctl(self.fd, DQBUF, buffer)
        return buffer, plane

    def encode(self, nv12: np.ndarray) -> bytes:
        """nv12: height * 3 / 2 rows of width bytes."""
        index = self.free.pop() if self.free else self._dequeue(OUTPUT)[0].index
        used = self.stride * self.rows * 3 // 2
        target = np.frombuffer(self.maps[OUTPUT][index], np.uint8, used).reshape(-1, self.stride)
        target[:self.height, :self.width] = nv12[:self.height]
        target[self.rows:self.rows + self.height // 2, :self.width] = nv12[self.height:]
        del target  # releases the memory map, otherwise it can't be closed
        self.count += 1
        self._queue(OUTPUT, index, used)

        buffer, plane = self._dequeue(CAPTURE)
        data = self.maps[CAPTURE][buffer.index][plane.data_offset:plane.bytesused]
        self._queue(CAPTURE, buffer.index)
        if buffer.flags & FLAG_ERROR or not data:
            raise RuntimeError("the hardware encoder reported an error")
        return data

    def close(self):
        if self.fd < 0:
            return
        for queue in (OUTPUT, CAPTURE):
            try:
                fcntl.ioctl(self.fd, STREAMOFF, s32(queue))
            except OSError:
                pass  # it was not started
            for item in self.maps[queue]:
                item.close()
        os.close(self.fd)
        self.fd = -1
