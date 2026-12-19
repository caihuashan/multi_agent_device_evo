import argparse
import csv
import json
import os
from collections import deque
from dataclasses import asdict
from pathlib import Path
from random import Random

os.environ.setdefault('MUJOCO_GL', 'egl')
import cv2
import mujoco as mj
import numpy as np

from marsi.baseline import Vision, controller
from marsi.design import CAT, ROOT, compile_design
from marsi.parcels import PROFILES, SUITES, sample
from marsi.scene import PACKAGING, build


class ContactLog:
    def __init__(self, model, assemblies, writer):
        self.writer = writer
        self.pads = {}
        self.peaks = [0., 0.]
        self.by_target = [{}, {}]
        self.sensor_values = [None, None]
        self.samples = 0
        for index, parts in enumerate(assemblies):
            for number, part in enumerate(parts):
                self.pads[model.geom(f'pad{index}_{number}').id] = index, False
                if part['sensor']:
                    self.pads[model.geom(f'fsr{index}').id] = index, True
        writer.writerow(['step_start_ms', 'car', 'part', 'other_geom_id', 'other_name', 'contact_id', 'x_m', 'y_m', 'z_m',
                         'normal_n', 'tangent1_n', 'tangent2_n', 'fx_world_n', 'fy_world_n', 'fz_world_n', 'norm_n'])

    def record(self, model, data, step):
        sensor = CAT['sensor']
        measure = step % (1000 // sensor['sample_hz']) == 0
        pressure = [None, None]
        totals = [0., 0.]
        per_target = [{}, {}]
        wrench = np.empty(6)
        for number, contact in enumerate(data.contact):
            for side, geom in enumerate(contact.geom):
                if geom not in self.pads:
                    continue
                index, is_sensor = self.pads[geom]
                mj.mj_contactForce(model, data, number, wrench)
                world = (2*side-1) * contact.frame.reshape(3, 3).T @ wrench[:3]
                magnitude = float(np.linalg.norm(world))
                totals[index] += magnitude
                self.samples += 1
                other = contact.geom[1-side]
                target = model.geom(other).name or f'geom_{other}'
                per_target[index][target] = per_target[index].get(target, 0.) + magnitude
                self.writer.writerow([step, index, model.geom(geom).name, other, target, number,
                                      *contact.pos, *wrench[:3], *world, magnitude])
                if measure and is_sensor:
                    rotation = data.geom_xmat[geom].reshape(3, 3)
                    pressure[index] = (pressure[index] or 0.) + max(0., -world @ rotation[:, 2])
        for index, targets in enumerate(per_target):
            self.peaks[index] = max(self.peaks[index], totals[index])
            for target, load in targets.items():
                if load > 0:
                    record = self.by_target[index].setdefault(target, dict(first_ms=step, peak_n=0.))
                    if load > record['peak_n']:
                        record.update(peak_n=load, peak_ms=step)
        for index, is_sensor in self.pads.values():
            if measure and is_sensor:
                minimum, maximum = np.multiply(sensor['range_gf'], .00980665)
                value = pressure[index] or 0.
                self.sensor_values[index] = min(value, maximum) if value >= minimum else 0.
        return totals


def simulate(args, camera, assemblies, directory, parcel):
    model = build(camera, assemblies, args.task, args.packaging, parcel)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    vision = Vision(camera, args.task)
    width, height = camera['render_px']
    random = Random(args.seed)
    pending, latest = [deque(), deque()], [None, None]
    missing = stable = step = 0
    with (directory/'contacts.csv').open('w', newline='') as raw, (directory/'steps.csv').open('w', newline='') as stream, \
         (directory/'trajectory.csv').open('w', newline='') as trace, mj.Renderer(model, height, width) as renderer:
        contacts = ContactLog(model, assemblies, csv.writer(raw))
        steps, trajectory = csv.writer(stream), csv.writer(trace)
        steps.writerow(['step_start_ms','sum_norm_a_n','sum_norm_b_n','sensor_a_n','sensor_b_n'])
        trajectory.writerow(['ms','load_x_m','load_y_m','error_mm','yaw_deg','detected','vision_ax','vision_bx','vision_load_x','cmd_a','cmd_b'])
        for tick in range(1201):
            load = data.body('load')
            error = np.linalg.norm(load.xpos[:2] - [.25, 0])
            yaw = np.rad2deg(np.arctan2(load.xmat[3], load.xmat[0]))
            ok = error <= .03 and (args.task == 'cylinder' or abs(yaw) <= 10) and np.linalg.norm(data.qvel[:3]) < .01
            stable = stable + 1 if ok else 0
            status = 'tipped' if load.xmat[8] < .5 else 'success' if stable >= 21 else 'timeout' if tick == 1200 else None
            renderer.update_scene(data, camera='overhead')
            rgb = renderer.render()
            if tick == 0 or status:
                cv2.imwrite(str(directory/('start.png' if tick == 0 else 'end.png')), rgb[:, :, ::-1])
            frame = vision.locate(rgb)
            missing += frame is None
            for index in range(2):
                if random.random() >= args.loss and frame:
                    pending[index].append((step, frame))
                while pending[index] and pending[index][0][0]+args.delay_ms <= step:
                    latest[index] = pending[index].popleft()
                packet = latest[index]
                valid = packet and step - packet[0] <= 250 and tick >= 6 and not status
                data.ctrl[2*index:2*index+2] = controller(index, packet[1] if valid else None, contacts.sensor_values[index])
            observed = [*frame[0], frame[1]] if frame else [None]*3
            trajectory.writerow([step,*load.xpos[:2],1000*error,yaw,int(frame is not None),*observed,*data.ctrl[::2]])
            if status:
                break
            for _ in range(50):
                mj.mj_step(model, data)
                totals = contacts.record(model, data, step)
                steps.writerow([step,*totals,*contacts.sensor_values])
                step += 1
            if data.warning.number.any() or not np.isfinite(data.qpos).all():
                raise RuntimeError('Invalid simulation state')
            mj.mj_forward(model, data)
    return dict(status=status, time_s=step/1000, missed_frames=missing, error_mm=float(error*1000),
                peak_sum_norm_n=contacts.peaks, by_target=contacts.by_target, contact_rows=contacts.samples)


def run_case(args, camera, assemblies, directory, parcel, metadata):
    directory.mkdir(parents=True, exist_ok=False)
    report = dict(metadata, parcel=asdict(parcel) if parcel else None)
    report['collision'] = 'convex_hull' if parcel and parcel.profile != 'standard' else (
        'cylinder' if args.task == 'cylinder' else 'box')
    report['result'] = simulate(args, camera, assemblies, directory, parcel)
    (directory/'report.json').write_text(json.dumps(report, indent=2))
    return report['result']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--design', type=Path, default=ROOT/'examples'/'example.json')
    parser.add_argument('--packaging', choices=PACKAGING)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--profile', choices=PROFILES)
    mode.add_argument('--suite', choices=SUITES)
    parser.add_argument('--parcel-seed', type=int)
    parser.add_argument('--render-scale', type=int, choices=(1, 2, 4), default=2)
    parser.add_argument('--camera', choices=CAT['cameras'])
    parser.add_argument('--task', choices=['box','offset','cylinder','corridor'], default='box')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--loss', type=float, default=.05)
    parser.add_argument('--delay-ms', type=int, default=100)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.suite and args.parcel_seed is not None:
        parser.error('Suite parcel seeds are fixed')
    if args.parcel_seed is not None and args.parcel_seed < 0:
        parser.error('Parcel seed must be non-negative')
    if args.profile or args.suite or args.parcel_seed is not None:
        if args.packaging == 'carton' or args.task == 'cylinder':
            parser.error('Generated parcels require a mailer and a rectangular task')
        args.packaging = 'mailer'
    args.packaging = args.packaging or 'carton'
    if not 0 <= args.loss <= 1 or args.delay_ms < 0:
        parser.error('Invalid communication parameters')
    design = json.loads(args.design.read_text())
    if args.camera:
        design['camera'] = args.camera
    camera, assemblies, bill = compile_design(design)
    camera = dict(camera, render_px=[size * args.render_scale for size in camera['render_px']])
    report = dict(design=design, bill=bill, task=args.task, seed=args.seed, loss=args.loss, delay_ms=args.delay_ms,
                  packaging=args.packaging, render_scale=args.render_scale, render_px=camera['render_px'],
                  suite=args.suite, catalog=CAT, mujoco=mj.__version__)
    if not args.suite:
        parcel = None
        if args.packaging == 'mailer' and args.task != 'cylinder':
            seed = 42 if args.parcel_seed is None else args.parcel_seed
            parcel = sample(args.task, args.profile or 'standard', seed)
        result = run_case(args, camera, assemblies, args.out, parcel, report)
        print(json.dumps([bill, result]))
        return

    parcels = [sample(args.task, profile, SUITES[args.suite]+index) for index, profile in enumerate(PROFILES)]
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(report, parcels=[asdict(parcel) for parcel in parcels])
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    results = {}
    for parcel in parcels:
        result = run_case(args, camera, assemblies, args.out/parcel.profile, parcel, report)
        results[parcel.profile] = result
        print(parcel.profile, result['status'], result['time_s'], flush=True)
    successes = sum(result['status'] == 'success' for result in results.values())
    summary = dict(suite=args.suite, total_cny=bill['total_cny'], successes=successes, trials=len(results),
                   success_rate=successes/len(results), results=results)
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps([bill, summary['success_rate']]))


if __name__ == '__main__':
    main()
