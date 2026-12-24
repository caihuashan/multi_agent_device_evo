from math import cos, radians, sin
from random import Random

import cv2
import mujoco as mj


def footprint(forward, lateral, angle):
    heading = radians(angle)
    center = (forward + 17.5*cos(heading), lateral + 17.5*sin(heading))
    return center, (117, 92), angle


def sample_cars(rng, level):
    if level == 'L1':
        cars = [[None, -55, 0], [None, 55, 0]]
        rng.shuffle(cars)
        return cars
    side = 100 if level == 'L2' else 200
    for _ in range(10000):
        cars = [[rng.uniform(-450-side, -450), rng.uniform(-side/2, side/2),
                 rng.uniform(-45, 45) if level == 'L2' else rng.random()*360] for _ in range(2)]
        overlap, _ = cv2.rotatedRectangleIntersection(*(footprint(*pose) for pose in cars))
        if overlap == cv2.INTERSECT_NONE:
            return cars
    raise ValueError('Could not sample two disjoint car envelopes')


def scenario(seed, level):
    if level not in ('L1', 'L2', 'L3'):
        raise ValueError('Invalid pose level')
    rng = Random(f'pose:{seed}')
    cargo_y = cargo_yaw = 0
    if level != 'L1':
        cargo_y = rng.uniform(-20, 20)
        angle = 8 if level == 'L2' else 15
        cargo_yaw = rng.uniform(-angle, angle)
    return dict(level=level, seed=seed, mass_g=round(Random(f'mass:{seed}').uniform(60, 150), 3),
                cargo_y_mm=cargo_y, cargo_yaw_deg=cargo_yaw, cars_xy_mm_yaw_deg=sample_cars(rng, level))


def initialize(model, data, setup):
    def move(name, forward, lateral, angle):
        start = model.jnt_qposadr[model.body(name).jntadr[0]]
        data.qpos[start:start+2] += [forward/1000, lateral/1000]
        half = radians(angle)/2
        data.qpos[start+3:start+7] = [cos(half), 0, 0, sin(half)]

    move('load', 0, setup['cargo_y_mm'], setup['cargo_yaw_deg'])
    if 'cars_xy_mm_yaw_deg' in setup:
        for index, (forward, lateral, angle) in enumerate(setup['cars_xy_mm_yaw_deg']):
            name = f'bot{index}'
            origin = model.body(name).pos * 1000
            move(name, 0 if forward is None else forward-origin[0], lateral-origin[1], angle)
    else:
        for index, (forward, lateral, angle) in enumerate(setup['cars_dx_dy_mm_yaw_deg']):
            move(f'bot{index}', 20 - setup['gap_mm'] + forward, lateral, angle)
    mj.mj_forward(model, data)
    for contact in data.contact:
        roots = model.body_rootid[model.geom_bodyid[contact.geom]]
        if contact.dist < 0 and 0 not in roots and roots[0] != roots[1]:
            raise ValueError(f'Overlapping initial bodies for seed {setup["seed"]}')
