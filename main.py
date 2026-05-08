import math

import cv2
import numba
import numpy as np

UPSCALE = 2

C = 4 / 9  # optimal mean-square target
B = 2 / 3 - 0.0001  # optimal upper bound = sqrt(C)
if UPSCALE == 3:
    A = 4 / 9 + 0.0001  # optimal lower bound
elif UPSCALE == 2:
    A = math.sqrt(2) / 3 + 0.0001  # sqrt(2*C)/2
else:
    raise ValueError(f'unsupported UPSCALE={UPSCALE}')


@numba.njit(fastmath=True)
def _generate_3x(arr: np.ndarray) -> np.ndarray:
    res = np.empty((arr.size, 9), dtype=np.float64)
    tmp = np.empty(9, dtype=np.float64)
    for i, x in enumerate(arr):
        spread = math.sqrt(5 * (C - x * x))
        q = x - (2 / 5) * spread  # 5 copies
        p = x + spread / 2  # 4 copies
        tmp[:] = (q, p, q, p, q, p, q, p, q)
        res[i, :] = tmp
    return res


@numba.njit(fastmath=True)
def _generate_2x(arr: np.ndarray) -> np.ndarray:
    res = np.empty((arr.size, 4), dtype=np.float64)
    tmp = np.empty(4, dtype=np.float64)
    for i, x in enumerate(arr):
        spread = math.sqrt(C - x * x)
        q = x - spread  # 2 copies
        p = x + spread  # 2 copies
        tmp[:] = (q, p, p, q)
        res[i, :] = tmp
    return res


def get_obf_image(img):
    h, w, _ = img.shape
    k = UPSCALE
    arr_p = ((img / 256) * (B - A)) + A
    assert ((A <= arr_p) & (arr_p <= B)).all()
    flat = arr_p.reshape(-1, 3).T.reshape(-1)
    gen = _generate_3x if k == 3 else _generate_2x
    res = gen(flat).reshape(3, h, w, k, k)
    res = res.transpose(1, 3, 2, 4, 0).reshape(h * k, w * k, 3) ** 2
    return (res * 256).astype(np.uint8)


def main():
    img = cv2.imread('croc.jpg')

    res_hq = get_obf_image(img)
    h, w, _ = img.shape
    res_lq = cv2.resize(res_hq, (w // 3, h // 3), cv2.INTER_AREA)

    cv2.imwrite('result_hq.png', res_hq)
    cv2.imwrite('result_lq.png', res_lq)


if __name__ == '__main__':
    main()
