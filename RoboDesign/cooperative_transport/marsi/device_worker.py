"""One Linux process per device. Install the syscall filter before loading any submission."""

import collections
import ctypes
import dataclasses
import errno
import functools
import heapq
import inspect
import itertools
import json
import math
import random
import resource
import statistics
import sys
import traceback


def restrict(camera):
    with open('/proc/self/status') as status:
        current = next(int(line.split()[1])*1024 for line in status if line.startswith('VmSize:'))
    ceiling = current + (384 if camera else 8)*1024**2
    resource.setrlimit(resource.RLIMIT_AS, (ceiling, ceiling))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    seconds = 90 if camera else 8
    resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds))
    library = ctypes.CDLL('libseccomp.so.2')
    library.seccomp_init.restype = ctypes.c_void_p
    context = ctypes.c_void_p(library.seccomp_init(0x00050000 | errno.EPERM))
    if not context.value or library.seccomp_attr_set(context, 4, 1):
        raise RuntimeError('Cannot initialize seccomp')
    for name in ('read', 'write', 'close', 'exit', 'exit_group', 'brk', 'mmap', 'munmap', 'mremap',
                 'madvise', 'mprotect', 'futex', 'clock_gettime', 'rt_sigreturn', 'rt_sigprocmask',
                 'rt_sigaction', 'getpid', 'gettid', 'sched_yield'):
        number = library.seccomp_syscall_resolve_name(name.encode())
        if number < 0 or library.seccomp_rule_add(context, 0x7fff0000, number, 0):
            raise RuntimeError(f'Cannot configure seccomp: {name}')
    if library.seccomp_load(context):
        raise RuntimeError('Cannot enable seccomp')


def main():
    camera = sys.argv[1] == 'camera.py'
    if camera:
        import cv2
        import numpy as np
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        np.random.seed(42)
    random.seed(42)
    stream, output = sys.stdin.buffer, sys.stdout
    sys.stdout = sys.stderr
    restrict(camera)
    spec = json.loads(stream.readline())
    namespace = {'__name__': '__main__'}
    if camera:
        shape = spec['shape']
        namespace.update(template=np.array(spec['template'], dtype=np.uint8),
                         calibration=spec['calibration'], detector=spec['detector'])
    exec(compile(spec['source'], sys.argv[1], 'exec'), namespace)
    callback = namespace.get('step')
    if not callable(callback):
        raise TypeError('Expected callable step')
    inspect.signature(callback).bind(*([None] * (2 if camera else 4)))
    print('true', file=output, flush=True)
    for line in stream:
        args = json.loads(line)
        if camera:
            raw = stream.read(math.prod(shape))
            args.insert(0, np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy())
        result = callback(*args)
        values = None if result is None else [float(value) for value in result]
        print(json.dumps(values, allow_nan=False), file=output, flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        frame = traceback.extract_tb(error.__traceback__)[-1]
        print(json.dumps(f'{frame.filename}:{frame.lineno}: {type(error).__name__}: {error}'[:400]),
              file=sys.__stdout__, flush=True)
