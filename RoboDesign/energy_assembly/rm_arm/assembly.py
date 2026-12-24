import xml.etree.ElementTree as ET

import numpy as np

from .phase1 import parts, vector


def box(body, name, center, half, mass, material='aluminum'):
    ET.SubElement(body, 'geom', name=name, type='box', pos=vector(center), size=vector(half),
                  material=material, mass=str(mass))


def cylinder(body, name, center, axis, radius, half, mass, material='steel'):
    ET.SubElement(body, 'geom', name=name, type='cylinder', zaxis=vector(axis), pos=vector(center),
                  size=vector([radius, half]), material=material, mass=str(mass))


def motor(body, key, spec, center, axis, plug):
    radius, half = np.array(spec['size_mm'])/2000
    center, axis = np.array(center), np.array(axis)
    cylinder(body, f'motor_{key}', center, axis, radius, half, spec['mass_g']/1000, 'black')
    cylinder(body, f'flange_{key}', center+axis*(half+.002), axis, radius+.002, .002, .024, 'aluminum')
    cylinder(body, f'coupler_{key}', center+axis*(half+.007), axis, .012, .003, .012)
    plug = np.array(plug)
    for index, direction in enumerate((plug, -plug, np.cross(axis, plug), np.cross(plug, axis))):
        seat = center+axis*(half+.0055)+direction*(radius-.005)
        cylinder(body, f'bolt{index}_{key}', seat, axis, .003, .0015, .0015, 'steel')
    box(body, f'plug_{key}', center-axis*(half-.009)+plug*(radius+.005),
        .008-.003*abs(plug), .004, 'black')


def fit_arm(scene, design):
    motors, _ = parts(design)
    base, turret, upper, fore, wrist = [scene.find(f".//body[@name='{name}']")
                                         for name in ('pedestal', 'turret', 'upper', 'fore', 'wrist')]
    for body in (turret, upper, fore, wrist):
        for geom in body.findall('geom'):
            body.remove(geom)
    fore.find('joint').set('range', vector([-np.pi, np.pi]))
    first, second = design['links_m']
    height = float(upper.get('pos').split()[2])
    if height != .09 or second < .36 or design['tool_m'] != .17:
        raise ValueError('Redesign yoke, belt spacing or gripper for these dimensions')
    motor(base, 'yaw', motors[0], [0, 0, .02665], [0, 0, 1], [1, 0, 0])
    box(turret, 'yoke', [0, -.014, .0673], [.017, .03, .004], .04)
    box(turret, 'neck', [0, -.04, .054], [.017, .004, .0093], .025)
    box(turret, 'saddle', [0, -.0935, .04], [.017, .0575, .0047], .05)
    box(turret, 'cheek', [0, -.14625, .079], [.019, .004, .0343], .035)
    motor(turret, 'shoulder', motors[1], [0, -.111, .09], [0, 1, 0], [1, 0, 0])
    box(upper, 'upper_rail', [first/2, -.062, 0], [first/2+.012, .00775, .018], first*.65)
    motor(upper, 'elbow', motors[2], [first, -.026, 0], [0, 1, 0], [1, 0, 0])
    cylinder(upper, 'elbow_spacer', [first, -.05345, 0], [0, 1, 0], .016, .0008, .004)
    box(fore, 'elbow_plate', [0, .01465, 0], [.012, .004, .042], .045)
    for sign in (-1, 1):
        box(fore, f'fore_rail_{sign}', [second/2-.022, .012, sign*.037],
            [second/2-.034, .014, .005], second*.32)
    for index, distance in enumerate((.105, .202, .299), 3):
        motor(fore, f'wrist_{index}', motors[index], [second-distance, .009, 0],
              [1, 0, 0], [0, -1, 0])
        box(fore, f'belt_plate_{index}', [second-distance+.035, .009, 0], [.002, .018, .032], .012)
    box(fore, 'wrist_support', [second-.051, .009, 0], [.005, .017, .042], .03)
    cylinder(fore, 'wrist_input', [second-.0325, 0, 0], [1, 0, 0], .007, .0135, .012)
    ET.SubElement(wrist, 'geom', name='wrist_joint', type='sphere', size='.019', material='steel', mass='.07')
    cylinder(wrist, 'wrist_output', [.0235, 0, 0], [1, 0, 0], .010, .0045, .008)
    motor(wrist, 'grip', motors[6], [.051, 0, 0], [1, 0, 0], [0, 0, 1])
    cylinder(wrist, 'grip_spacer', [.085, 0, 0], [1, 0, 0], .012, .001, .005)
    box(wrist, 'jaw_guide', [design['tool_m']-.067, 0, 0], [.017, .057, .021], .095, 'steel')
