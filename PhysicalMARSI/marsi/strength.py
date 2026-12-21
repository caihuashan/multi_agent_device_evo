import math

import numpy as np


def projected_bounds(part, other):
    axes = part['axes']
    delta = other['center'] - part['center']
    center = np.r_[axes @ delta[:2], delta[2]]
    half = np.r_[abs(axes @ other['axes'].T) @ other['size'][:2], other['size'][2]] / 2
    return center - half, center + half


def rate_assembly(parts, chassis, policy):
    for number, part in enumerate(parts):
        path = part['load_path']
        parent = path[1] if len(path) > 1 else None
        support = chassis if parent is None else parts[parent]
        half = part['size'] / 2
        low, high = projected_bounds(part, support)
        mount_low = np.clip(low, -half, half)
        mount_high = np.clip(high, -half, half)
        low, high = -half, half
        for child in parts:
            if number in child['load_path'][1:]:
                start, end = projected_bounds(part, child)
                low, high = np.minimum(low, start), np.maximum(high, end)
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
        joint = policy['assumed_joint_limit_n']
        capacity = min(joint, material_limit)
        mode = 'yield' if part['kind'] == 'al6061' else 'bending'
        part['strength'] = dict(
            material=part['kind'], parent_part=parent,
            span_axis='xyz'[critical_axis] if critical_axis is not None else None,
            lever_mm=float(spans[critical_axis]) if critical_axis is not None else 0.,
            material_limit_n=material_limit if critical_axis is not None else None,
            joint_limit_n=joint, limiting_mode='joint' if joint <= material_limit else mode,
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
                                            allowable_force_n=rating['allowable_force_n'],
                                            limiting_mode=rating['limiting_mode'])
