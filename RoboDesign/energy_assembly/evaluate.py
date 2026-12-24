import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

from .benchmark import CONFIG, HOME, ROOT, build, evaluate


def expert():
    upper, fore = json.loads((ROOT/'design.json').read_text())['links_m']
    deck_x, deck_y, _ = CONFIG['deck_offset_m']
    return dict(upper_mm=1000*upper, fore_mm=1000*fore, deck_x_mm=1000*deck_x,
                deck_y_mm=1000*deck_y, wheelbase_mm=1000*CONFIG['wheelbase_m'],
                fold_yaw_deg=CONFIG['low_joints_deg'][0], drive_time_scale=1.)


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--expert', action='store_true')
    source.add_argument('--submission', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.submission:
        design = json.loads(args.submission.read_text())['design']
    elif args.expert:
        design = expert()
    else:
        design = json.loads((HOME/'initial.json').read_text())
    cost = build(design)[2]
    tasks = json.loads((HOME/'tasks.json').read_text())
    if cost > tasks['pareto'][0]['budget_cny']:
        parser.error('Over hardware budget')
    used = {seed for phase in ('stream', 'pareto') for task in tasks[phase]
            for split in ('dev', 'grade') for _, seed in task[split]}
    cases = json.loads((HOME/'holdout.json').read_text())
    if used.intersection(seed for _, seed in cases):
        parser.error('Holdout overlaps development or selection')
    report = evaluate(design, cases)
    args.report.write_text(json.dumps(dict(design=design, cost_cny=cost, cases=cases, **report),
                                      allow_nan=False, indent=2))
    print(f"{report['completed']}/{len(cases)} score={report['score']:.4f} cost={cost} CNY")
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
