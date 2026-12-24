import math

import numpy as np


def projected_bounds(part, other):
    axes = part['axes']
    delta = other['center'] - part['center']
    center = np.r_[axes @ delta[:2], delta[2]]
    half = np.r_[abs(axes @ other['axes'].T) @ other['size'][:2], other['size'][2]] / 2
    return center - half, center + half


def bracket_limits(part, low, high, policy):
    spec = policy['mount']
    kit = spec['kits'][part['mount']]
    spacing = spec['half_spacing_mm']
    thick, width, height = part['size']
    center = part['center']
    if part['yaw'] != 0 or abs(center[0] - thick/2 - 40) > .01:
        raise ValueError('Mount root must have yaw 0 and rear face at x=40 mm')
    limits = {}
    tube = part['wall_mm'] is not None
    margin = width/2 - abs(center[1]) - spacing
    if tube:
        if margin < spec['bracket_width_mm']/2:
            raise ValueError('Tube must span both saddle clamps at y=±16 mm with 5 mm end clearance')
        rows = [float(center[2])]
        radius = spec['bracket_width_mm']/2
    else:
        rows = kit['rows_z_mm']
        radius = kit['washer_mm']/2
        margin = min(margin, rows[0]-center[2]+height/2, center[2]+height/2-rows[-1])
        if margin < kit['edge_mm'] or thick > spec['max_grip_mm']:
            raise ValueError(f"{part['mount']} M3 holes at y=±{spacing}, z={rows} need "
                             f"{kit['edge_mm']} mm edge distance and ≤{spec['max_grip_mm']} mm thickness")
    bottom, top = rows[0], rows[-1]
    mount_low = np.array([-thick/2, -spacing-radius-center[1], bottom-radius-center[2]])
    mount_high = np.array([-thick/2, spacing+radius-center[1], top+radius-center[2]])
    start, end = low+center, high+center
    lateral = max(abs(start[1]), abs(end[1]))
    share = (1 + lateral/spacing)/2
    anchor_z = spec['anchor_z_mm']
    arm = math.hypot(end[0]-spec['anchor_x_mm'], max(abs(start[2]-anchor_z), abs(end[2]-anchor_z)))
    section = spec['bracket_width_mm'] * kit['bracket_mm']**2 / 6
    limits['bracket_yield'] = policy['properties']['al6061']['stress_mpa'] * section / (share * arm)
    limits['chassis_anchor'] = spec['pcb_limit_per_anchor_n'] / share
    if tube:
        limits['tube_clamp'] = spec['clamp_limit_n'] / share
    else:
        mid = (bottom+top)/2
        offset = math.hypot(end[0]-40, max(abs(start[2]-mid), abs(end[2]-mid)))
        peak_share = (share + offset / (2*max(radius, (top-bottom)/2))) / len(rows)
        props = spec['assumed_mpa'][part['kind']]
        limits['hole_bearing'] = props['bearing'] * spec['screw_mm'] * thick / peak_share
        limits['edge_tear'] = 2 * props['shear'] * (margin-spec['hole_mm']/2) * thick / peak_share
        limits['pull_through'] = math.pi * kit['washer_mm'] * thick * props['punch'] / peak_share
        limits['screw'] = spec['screw_limit_n'] / peak_share
    return mount_low, mount_high, {name: float(value) for name, value in limits.items()}


def rate_assembly(parts, policy):
    for number, part in enumerate(parts):
        path = part['load_path']
        parent = path[1] if len(path) > 1 else None
        half = part['size'] / 2
        low, high = -half, half
        for child in parts:
            if number in child['load_path'][1:]:
                start, end = projected_bounds(part, child)
                low, high = np.minimum(low, start), np.maximum(high, end)
        if parent is None:
            mount_low, mount_high, limits = bracket_limits(part, low, high, policy)
        else:
            start, end = projected_bounds(part, parts[parent])
            mount_low = np.clip(start, -half, half)
            mount_high = np.clip(end, -half, half)
            limits = {'secondary_joint': policy['secondary_joint_limit_n']}
        spans = np.maximum(mount_low - low, high - mount_high)
        props = policy['properties'][part['kind']]
        material_limit = math.inf
        compliance = 0.
        critical_axis = None
        for axis, span in enumerate(spans):
            if span <= 1e-9:
                continue
            if part['wall_mm'] is not None:
                if axis != 1:
                    continue
                diameter = part['size'][0]
                bore = diameter - 2 * part['wall_mm']
                inertia = math.pi * (diameter**4 - bore**4) / 64
                depth = diameter
            else:
                depth, width = sorted(np.delete(part['size'], axis))
                inertia = min(width, policy['strip_width_mm']) * depth**3 / 12
            limit = props['stress_mpa'] * 2 * inertia / (depth * span)
            if limit < material_limit:
                material_limit = float(limit)
                critical_axis = axis
            compliance = max(compliance, float(span**3 / (3 * props['modulus_mpa'] * inertia)))
        joint_mode = min(limits, key=limits.get)
        joint = limits[joint_mode]
        capacity = min(joint, material_limit)
        mode = 'yield' if part['kind'] == 'al6061' else 'bending'
        part['strength'] = dict(
            material=part['kind'], parent_part=parent,
            span_axis='xyz'[critical_axis] if critical_axis is not None else None,
            lever_mm=float(spans[critical_axis]) if critical_axis is not None else 0.,
            material_limit_n=material_limit if critical_axis is not None else None,
            mount=part.get('mount'), joint_limits_n=limits, joint_limit_n=joint,
            limiting_mode=joint_mode if joint <= material_limit else mode,
            estimated_break_force_n=capacity, allowable_force_n=capacity / policy['safety_factor'],
            compliance_mm_per_n=compliance)


class DamageMonitor:
    def __init__(self, assemblies):
        self.assemblies = assemblies
        self.failure = None
        self.records = [[dict(peak_n=0., peak_ms=None, estimated_deflection_mm=0., damaged=False,
                              allowable_force_n=part['strength']['allowable_force_n'])
                         for part in parts] for parts in assemblies]

    def update(self, loads, step):
        for index, forces in enumerate(loads):
            for number, force in enumerate(forces):
                record = self.records[index][number]
                if force <= record['peak_n']:
                    continue
                rating = self.assemblies[index][number]['strength']
                record.update(peak_n=force, peak_ms=step,
                              estimated_deflection_mm=force * rating['compliance_mm_per_n'])
                if force > rating['allowable_force_n']:
                    record['damaged'] = True
                    if self.failure is None:
                        self.failure = dict(car=index, part=number, step_start_ms=step, force_n=force,
                                            mount=rating['mount'], material=rating['material'],
                                            allowable_force_n=rating['allowable_force_n'],
                                            limiting_mode=rating['limiting_mode'])
