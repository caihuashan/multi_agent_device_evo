import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .phase1 import vector
from .transfer import TransferFailure


TIP = np.array([.796676, -.281679, .663332])
AXIS = np.array([-.482457, -.875920, 0.])
AXIS /= np.linalg.norm(AXIS)
UP = np.array([0., 0., 1.])
SIDE = np.cross(UP, AXIS)
ORIGIN = TIP + .68 * AXIS + .39 * SIDE
BACK = ORIGIN - (TIP + .112 * AXIS)
BACK /= np.linalg.norm(BACK)
RIGHT = np.cross(UP, BACK)
CAMERA = np.stack([RIGHT, -UP, -BACK])
WIDTH, HEIGHT, FOV = 960, 720, 18
FOCAL = HEIGHT / (2 * np.tan(np.radians(FOV / 2)))
INTRINSICS = np.array([[FOCAL, 0, (WIDTH-1)/2], [0, FOCAL, (HEIGHT-1)/2], [0, 0, 1]])
ANGLES = np.arange(8) * np.pi / 4
RING = np.column_stack([np.cos(ANGLES), np.sin(ANGLES), np.zeros(8)])


def markers(scene):
    add = ET.SubElement
    world = scene.find('worldbody')
    add(world, 'camera', name='inspection', pos=vector(ORIGIN), xyaxes=vector([*RIGHT, *UP]), fovy=str(FOV))
    add(scene.find('asset'), 'material', name='dot', rgba='1 1 1 1', emission='0.6', specular='0')
    visual = dict(type='cylinder', contype='0', conaffinity='0', density='0', group='1')
    peg = world.find("body[@name='assembly_zone']/site[@name='assembly_peg_0']")
    mount = add(world.find("body[@name='assembly_zone']"), 'body', pos=peg.get('pos'), quat=peg.get('quat'))
    add(mount, 'geom', size='0.018 0.0001', material='black', **visual)
    for body in [mount, *[world.find(f"body[@name='energy_{index}']") for index in range(6)]]:
        radius, height, size = (.012, .0002, .0017) if body is mount else (.032, .0752, .0025)
        for point in RING * radius:
            add(body, 'geom', pos=vector(point + [0, 0, height]), size=f'{size} 0.00005', material='dot', **visual)


def locate(rgb, expected, peg=False):
    radius, height = (.012, .00025) if peg else (.032, .07525)
    guess = CAMERA @ (expected + height * AXIS - ORIGIN)
    pixel = (INTRINSICS @ guess)[:2] / guess[2]
    scale = FOCAL * radius / guess[2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    count, _, stats, centers = cv2.connectedComponentsWithStats((gray > 185).astype('uint8'))
    area = np.pi * (scale * (.0017/.012 if peg else .0025/.032))**2
    valid = (stats[:, 4] > area*.28) & (stats[:, 4] < area*1.6)
    filled = stats[:, 4] > .5*stats[:, 2]*stats[:, 3]
    radial = np.linalg.norm(centers-pixel, axis=1)/scale
    dots = centers[valid & filled & (radial > .45) & (radial < 1.35)]
    if len(dots) != 8:
        raise TransferFailure(f'RGB: expected 8 dots, found {len(dots)} of {count-1} blobs')
    local = dots - dots.mean(axis=0)
    order = np.argsort(np.arctan2(-local[:, 1], local[:, 0]))
    pixels = dots[order]
    ok, rot, translation = cv2.solvePnP(RING * radius, pixels, INTRINSICS, None)
    if not ok:
        raise TransferFailure('RGB pose fit failed')
    axis = CAMERA.T @ cv2.Rodrigues(rot)[0][:, 2]
    center = CAMERA.T @ translation.ravel() + ORIGIN - height * axis
    residual = cv2.projectPoints(RING*radius, rot, translation, INTRINSICS, None)[0][:, 0] - pixels
    if axis @ AXIS < .95 or np.linalg.norm(center - expected) > .02 or abs(residual).max() > 1.5:
        raise TransferFailure('RGB pose outside calibration bounds')
    return center, axis
