import os
import subprocess
import tempfile

import cv2

from main import get_obf_image

FPS = 60
DURATION_SEC = 15


def write_still_video(frame, path, fps=FPS, duration=DURATION_SEC):
    fd, tmp_png = tempfile.mkstemp(suffix='.png')
    os.close(fd)
    try:
        cv2.imwrite(tmp_png, frame)
        cmd = [
            'ffmpeg', '-y', '-loglevel', 'error',
            '-loop', '1', '-framerate', str(fps), '-i', tmp_png,
            '-t', str(duration),
            '-c:v', 'libx264', '-crf', '0', '-preset', 'medium',
            '-pix_fmt', 'yuv444p',
            '-movflags', '+faststart',
            path,
        ]
        subprocess.run(cmd, check=True)
    finally:
        os.unlink(tmp_png)


def main():
    img = cv2.imread('croc.jpg')

    res_hq = get_obf_image(img)
    res_lq = cv2.resize(res_hq, (640, 360), cv2.INTER_AREA)

    write_still_video(res_hq, 'result_hq.mp4')
    write_still_video(res_lq, 'result_lq.mp4')


if __name__ == '__main__':
    main()
