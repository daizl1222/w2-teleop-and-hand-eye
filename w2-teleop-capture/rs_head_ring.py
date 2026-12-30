#!/usr/bin/env python3
"""Stream head RealSense D435 RGB (640x480 @ 30fps) into /dev/shm/w2_rgb_head.npy."""
import fcntl
import signal
import sys
import time

import numpy as np
import pyrealsense2 as rs

from rgb_ring import RgbRing


def main():
    role = sys.argv[1] if len(sys.argv) > 1 else 'head'
    serial = sys.argv[2] if len(sys.argv) > 2 else '335222072372'
    running = True

    def _stop(_sig, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    pipeline = rs.pipeline()
    config = rs.config()
    if serial:
        config.enable_device(serial)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    pipeline.start(config)
    ring = RgbRing(role, (480, 640, 3), create=True)
    fd = ring.file.fileno()
    seq = 0
    print(f'[rs_head_ring] Streaming {role} (serial={serial}) 640x480@30fps -> {ring.path}', flush=True)
    try:
        while running:
            frames = pipeline.wait_for_frames(timeout_ms=2000)
            color = frames.get_color_frame()
            if not color:
                continue
            rgb = np.asanyarray(color.get_data())
            now_ns = time.time_ns()
            slot = seq % len(ring.slots)
            fcntl.lockf(fd, fcntl.LOCK_EX, 1, slot)
            try:
                ring.slots[slot]['stamp'] = now_ns
                ring.slots[slot]['number'] = color.get_frame_number()
                ring.slots[slot]['sequence'] = seq
                ring.slots[slot]['capture_ns'] = now_ns
                ring.slots[slot]['rgb'] = rgb
            finally:
                fcntl.lockf(fd, fcntl.LOCK_UN, 1, slot)
            seq += 1
            if seq == 1 or seq % 300 == 0:
                print(f'[rs_head_ring] {role} frames={seq} mean_rgb={rgb.mean():.1f}', flush=True)
    finally:
        pipeline.stop()
        ring.close()


if __name__ == '__main__':
    main()
