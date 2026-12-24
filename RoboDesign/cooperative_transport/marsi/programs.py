"""Interpret bounded scalar assignments; never import or execute submitted modules."""

import ast
import math
import operator

from .baseline import Vision
from .design import CAT


class ProgramError(ValueError):
    pass


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
       ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.USub: operator.neg, ast.Not: operator.not_}
FUNCTIONS = {'min': min, 'max': max, 'abs': abs}
STATE = ('s0', 's1', 's2', 's3')
MESSAGE = ('ax', 'bx', 'cargo', 'aux')


def expression(node, names):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool) and abs(node.value) <= 1e6:
        return lambda env: float(node.value)
    if isinstance(node, ast.Name) and node.id in names:
        return lambda env: env[node.id]
    if isinstance(node, ast.IfExp):
        test, yes, no = [expression(item, names) for item in (node.test, node.body, node.orelse)]
        return lambda env: yes(env) if test(env) else no(env)
    if isinstance(node, ast.BinOp):
        operation, args = OPS.get(type(node.op)), [node.left, node.right]
    elif isinstance(node, ast.UnaryOp):
        operation, args = OPS.get(type(node.op)), [node.operand]
    elif isinstance(node, ast.Compare) and len(node.ops) == 1:
        operation, args = OPS.get(type(node.ops[0])), [node.left, node.comparators[0]]
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        operation, args = FUNCTIONS.get(node.func.id), node.args
    else:
        raise ProgramError(f'Unknown input or unsupported expression at line {node.lineno}')
    if not operation:
        raise ProgramError(f'Unsupported operator at line {node.lineno}')
    values = [expression(arg, names) for arg in args]
    return lambda env: operation(*(value(env) for value in values))


class Program:
    def __init__(self, source, inputs, outputs):
        if not isinstance(source, str) or len(source) > 4096:
            raise ProgramError('Expected program text <= 4096 characters')
        tree = ast.parse(source)
        if sum(1 for _ in ast.walk(tree)) > 512:
            raise ProgramError('Program exceeds 512 AST nodes')
        names = set(inputs) | set(STATE) | {'time_s'}
        self.steps = []
        self.state = dict.fromkeys(STATE, 0.)
        for line in tree.body:
            if not isinstance(line, ast.Assign) or len(line.targets) != 1 or not isinstance(line.targets[0], ast.Name):
                raise ProgramError('Only scalar assignments are supported')
            key = line.targets[0].id
            self.steps.append((key, expression(line.value, names)))
            names.add(key)
        missing = set(outputs) - {key for key, _ in self.steps}
        if missing:
            raise ProgramError(f'Missing outputs: {sorted(missing)}')

    def run(self, **inputs):
        env = {**self.state, **inputs}
        for name, compute in self.steps:
            try:
                value = float(compute(env))
                if not math.isfinite(value) or abs(value) > 1e6:
                    raise ProgramError(f'Out-of-range value for {name}')
                env[name] = value
            except (ArithmeticError, TypeError) as exc:
                raise ProgramError(f'{name}: {exc}') from exc
        self.state = {key: env[key] for key in STATE}
        return env


def validate_detector(detector):
    limits = {'threshold': (0, 1), 'kernel': (1, 15), 'min_area': (.0001, .05),
              'kraft_min': (0, 255), 'plastic_min': (0, 255)}
    if not isinstance(detector, dict) or set(detector) != set(limits):
        raise ProgramError(f'Expected detector fields: {list(limits)}')
    for key, (low, high) in limits.items():
        value = detector[key]
        if type(value) not in (float, int) or not low <= value <= high or (key == 'kernel' and type(value) != int):
            raise ProgramError(f'Invalid detector {key}')


class Devices:
    def __init__(self, camera, task, design):
        self.vision = Vision(camera, task)
        self.detector = design['detector']
        validate_detector(self.detector)
        self.camera = Program(design['camera.py'], ('found', 'xa', 'xb', 'xc', 'ya', 'yb', 'yc'), ('send', *MESSAGE))
        self.cars = [Program(design[name], (*MESSAGE, 'valid', 'age_s', 'force_n', 'sensor'), ('left', 'right'))
                     for name in ('car_a.py', 'car_b.py')]

    def observe(self, rgb, step):
        frame = self.vision.locate(rgb, **self.detector)
        positions, cargo = frame or ((0., 0.), 0.)
        lateral = self.vision.lateral if frame else (0., 0.)
        result = self.camera.run(time_s=step/1000, found=bool(frame), xa=positions[0], xb=positions[1],
                                 xc=cargo, ya=lateral[0], yb=lateral[1], yc=self.vision.cargo_y if frame else 0.)
        return frame, tuple(result[key] for key in MESSAGE) if result['send'] else None

    def drive(self, index, packet, force, step):
        message = packet[1] if packet else (0.,)*len(MESSAGE)
        result = self.cars[index].run(**dict(zip(MESSAGE, message)), time_s=step/1000, valid=bool(packet),
                                      age_s=(step-packet[0])/1000 if packet else -1., sensor=force is not None,
                                      force_n=force or 0.)
        limit = CAT['base']['unmeasured']['command_limit_rad_s']
        return tuple(min(limit, max(-limit, result[key])) for key in ('left', 'right'))
