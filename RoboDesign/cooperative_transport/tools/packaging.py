"""Generate the two synthetic parcel textures in RGB order."""

from pathlib import Path

import cv2
import numpy as np


SIZE = 512
ROW, COL = np.indices((SIZE, SIZE))


def noise(random, grid):
    return cv2.resize(random.normal(size=(grid, grid)), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)


def carton(random):
    grain = 9 * noise(random, SIZE) + 4 * noise(random, 64) + 3 * noise(random, 8)
    grain += 1.6 * np.sin(COL * .9) - 12 * np.exp(-np.minimum(ROW, SIZE-ROW) / 6)
    image = [188, 137, 87] + grain[..., None]
    tape = np.abs(COL - 256 + .018 * ROW) < 48
    image[tape] = image[tape] * .74 + [37, 24, 5]
    image[:, 254:258] *= .54
    image[:, 258:260] *= 1.16
    for edge in (208, 304):
        cv2.line(image, (edge, 0), (edge-9, 511), (211, 166, 105), 2)
    return image


def mailer(random):
    folds = np.zeros_like(ROW, dtype=float)
    for _ in range(115):
        angle = random.uniform(-np.pi, np.pi)
        across, along = random.uniform(0, SIZE, 2)
        length = random.uniform(20, 135)
        width = random.uniform(2, 15)
        axial = ((COL-across)*np.cos(angle) + (ROW-along)*np.sin(angle)) / length
        radial = ((ROW-along)*np.cos(angle) - (COL-across)*np.sin(angle)) / width
        folds += width * np.exp(-axial**2 - (radial + .65*axial**2)**2)
    slope = np.gradient(folds, axis=1) + .45*np.gradient(folds, axis=0)
    shine = 28*slope + 36*np.maximum(slope, 0)**2 + 3*noise(random, SIZE)
    shine += 7*noise(random, 7)
    shine[ROW < 35] -= 18
    shine[32:36] += 36
    shine[:, ::SIZE-9] -= 20
    shine[:, 6:14] += 14 * np.sin(ROW[:, 6:14]*1.7)
    return [76, 80, 86] + shine[..., None]


def waybill(image, random, angle):
    label = np.full((190, 216, 3), (243, 242, 236), dtype=np.uint8)
    ink = (40, 39, 36)
    for row in (37, 101, 153):
        cv2.line(label, (0, row), (215, row), ink, 2)
    for text, row, scale in [('PARCEL / STD', 27, .72), ('D07  28-16', 85, .91), ('SORT  000  017', 178, .55)]:
        cv2.putText(label, text, (9, row), cv2.FONT_HERSHEY_SIMPLEX, scale, ink, 2, cv2.LINE_AA)
    for column in range(12, 203, 5):
        label[109:146, column:column+random.integers(1, 5)] = ink
    matrix = cv2.getRotationMatrix2D((108, 95), angle, 1)
    matrix[1] *= .62
    matrix[:, 2] += [72, 210]
    cv2.warpAffine(label, matrix, (SIZE, SIZE), dst=image, borderMode=cv2.BORDER_TRANSPARENT)


if __name__ == '__main__':
    assets = Path(__file__).resolve().parents[1] / 'assets'
    for generate, angle in [(carton, 3), (mailer, -9)]:
        random = np.random.default_rng(42)
        image = np.clip(generate(random), 0, 255).astype(np.uint8)
        waybill(image, random, angle)
        if not cv2.imwrite(str(assets / f'{generate.__name__}.png'), image[:, :, ::-1]):
            raise OSError('Cannot write texture')
