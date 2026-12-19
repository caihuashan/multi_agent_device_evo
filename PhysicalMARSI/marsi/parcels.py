"""Evaluator-owned rigid mailer distributions. Dimensions are in millimetres."""

from dataclasses import dataclass

import cv2
import numpy as np


PROFILES = ('flat', 'packed', 'puffy', 'offcenter', 'loose')
SUITES = {'train': 1000, 'holdout': 9000}


@dataclass(frozen=True)
class Parcel:
    profile: str
    seed: int
    length_mm: float
    width_mm: float
    center_thickness_mm: float
    edge_thickness_mm: float
    corner_radius_mm: float
    edge_irregularity_mm: float
    content_offset_mm: tuple[float, float]
    wrinkle_intensity: float
    mass_g: float


def sample(task, profile, seed):
    if task not in ('box', 'corridor', 'offset') or seed < 0:
        raise ValueError('Mailers require a rectangular task and a non-negative seed')
    length = 280 if task == 'offset' else 200
    if profile == 'standard':
        return Parcel(profile, seed, length, 100, 40, 2, 15, 2, (0, 0), .3, 100)
    if profile not in PROFILES:
        raise ValueError('Unknown parcel profile')
    random = np.random.default_rng([seed, PROFILES.index(profile)])

    def draw(low, high):
        return round(random.uniform(low, high), 2)

    thickness = {'flat': (22, 30), 'packed': (34, 46), 'puffy': (48, 60),
                 'offcenter': (34, 46), 'loose': (28, 42)}[profile]
    shift = draw(12, 22) if profile == 'offcenter' else draw(0, 5)
    offset = (draw(-6, 6), float(random.choice([-1, 1])) * shift)
    size = draw(length - 16, length + (4 if task == 'corridor' else 16))
    return Parcel(profile, seed, size, draw(90, 112), draw(*thickness), draw(1, 3),
                  draw(6, 10) if profile == 'packed' else draw(12, 23),
                  draw(4, 7) if profile == 'loose' else draw(1, 3), offset,
                  draw(.65, 1) if profile == 'loose' else draw(.15, .5), draw(85, 115))


def surfaces(parcel):
    rows, cols = 129, 65
    along, across = np.meshgrid(np.linspace(-1, 1, rows), np.linspace(-1, 1, cols), indexing='ij')
    random = np.random.default_rng([parcel.seed, 53])

    def field(height, width):
        values = random.uniform(-1, 1, (height, width))
        return cv2.resize(values, (cols, rows), interpolation=cv2.INTER_CUBIC).clip(-1, 1)

    corner = parcel.corner_radius_mm * (1 - np.sqrt(.5))
    irregularity = parcel.edge_irregularity_mm
    lateral = across * (parcel.width_mm/2 - corner*along**6 - irregularity*(1+field(8, 3))/2)
    longitudinal = along * (parcel.length_mm/2 - corner*across**6 - irregularity*(1+field(3, 5))/2)
    shift_x, shift_y = parcel.content_offset_mm
    local_x = across - (2*shift_x/parcel.width_mm)*(1-across**2)
    local_y = along - (2*shift_y/parcel.length_mm)*(1-along**2)
    power = {'packed': 10, 'puffy': 2}.get(parcel.profile, 4)
    fullness = ((1-local_x**power)*(1-local_y**power))**.65
    half = parcel.center_thickness_mm / 2
    edge = parcel.edge_thickness_mm / 2
    depth = edge + (half-edge)*fullness
    folds = parcel.wrinkle_intensity * (4*field(8, 6) + 1.5*field(22, 12))
    seam = (folds - half*.22)*(1-fullness)
    top = np.minimum(half, seam + depth + folds*fullness*(1-fullness))
    bottom = np.maximum(-half, seam - depth - 2*fullness)
    vertices = np.stack([np.stack((lateral, longitudinal, surface), axis=-1)
                         for surface in (top, bottom)]) / 1000
    uv = np.stack(((across+1)/2, (1-along)/2), axis=-1)
    if parcel.profile != 'standard':
        uv += random.uniform(-.14, .14, 2) * (4*uv*(1-uv))
        if random.integers(2):
            uv = 1 - uv
    return vertices, uv
