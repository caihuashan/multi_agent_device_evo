"""Host-side device protocol. Only bounded numeric messages cross into the simulator."""

from contextlib import ExitStack
import json
from pathlib import Path
import socket
import subprocess
import sys

from .baseline import Vision
from .design import CAT
from .programs import ProgramError, validate_detector


class Worker:
    def __init__(self, stack, name, source, **config):
        self.name = name
        if not isinstance(source, str) or len(source.encode()) > 24576:
            raise ProgramError(f'{name}: expected <= 24 KiB of Python')
        parent, child = socket.socketpair()
        self.channel = stack.enter_context(parent)
        env = dict(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   OPENCV_FOR_THREADS_NUM='1', OPENCV_OPENCL_RUNTIME='disabled')
        with child:
            process = subprocess.Popen([sys.executable, '-I', '-B', Path(__file__).with_name('device_worker.py'), name],
                                       stdin=child, stdout=child, stderr=subprocess.DEVNULL, cwd='/', env=env)
        stack.callback(process.wait)
        stack.callback(process.kill)
        if self.exchange(dict(source=source, **config), 5) is not True:
            raise ProgramError(f'{name}: failed to initialize')

    def exchange(self, data, timeout, rgb=None):
        self.channel.settimeout(timeout)
        try:
            self.channel.sendall(json.dumps(data, allow_nan=False).encode()+b'\n')
            if rgb is not None:
                self.channel.sendall(rgb.tobytes())
            reply = self.channel.recv(2048)
            if not reply.endswith(b'\n'):
                raise ValueError('worker stopped or invalid response')
            result = json.loads(reply)
        except (OSError, ValueError, RecursionError) as error:
            raise ProgramError(f'{self.name}: {error}') from error
        if isinstance(result, str):
            raise ProgramError(f'{self.name}: {result}')
        return result

    def step(self, args, rgb=None):
        result = self.exchange(args, .5 if rgb is not None else .05, rgb)
        if rgb is not None and result is None:
            return None
        count = 4 if rgb is not None else 2
        if not isinstance(result, list) or len(result) != count or not all(
                type(value) in (int, float) and -1e6 <= value <= 1e6 for value in result):
            raise ProgramError(f'{self.name}: expected {count} finite values within ±1e6')
        return tuple(result)


class PythonDevices(ExitStack):
    def __init__(self, camera, task, design):
        super().__init__()
        if design['detector'] != {}:
            validate_detector(design['detector'])
        vision = Vision(camera, task)
        width, height = camera['render_px']
        try:
            self.camera = Worker(self, 'camera.py', design['camera.py'], shape=[height, width, 3],
                                 template=vision.pattern.tolist(), detector=design['detector'],
                                 calibration=dict(scale=vision.scale, load_scale=vision.load_scale))
            self.cars = [Worker(self, name, design[name]) for name in ('car_a.py', 'car_b.py')]
        except BaseException:
            self.close()
            raise

    def observe(self, rgb, step):
        message = self.camera.step([step/1000], rgb)
        return None, message

    def drive(self, index, packet, force, step):
        message = packet[1] if packet else None
        age = (step-packet[0])/1000 if packet else None
        command = self.cars[index].step([step/1000, message, age, force])
        limit = CAT['base']['unmeasured']['command_limit_rad_s']
        return tuple(min(limit, max(-limit, value)) for value in command)
