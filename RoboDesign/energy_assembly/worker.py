import ctypes
import json
import math
import resource
import sys


def isolate():
    library = ctypes.CDLL('libseccomp.so.2')
    library.seccomp_init.restype = ctypes.c_void_p
    policy = ctypes.c_void_p(library.seccomp_init(0x80000000))
    if not policy:
        raise RuntimeError('seccomp unavailable')
    for syscall in 'read write exit exit_group brk mmap munmap mremap madvise futex clock_gettime rt_sigreturn'.split():
        number = library.seccomp_syscall_resolve_name(syscall.encode())
        if number < 0 or library.seccomp_rule_add(policy, 0x7fff0000, number, 0):
            raise RuntimeError('seccomp setup failed')
    for key, limit in [(resource.RLIMIT_AS, 128 << 20), (resource.RLIMIT_CPU, 4),
                       (resource.RLIMIT_CORE, 0), (resource.RLIMIT_FSIZE, 0)]:
        resource.setrlimit(key, (limit, limit))
    if library.seccomp_load(policy):
        raise RuntimeError('seccomp load failed')


if __name__ == '__main__':
    isolate()
    namespace = {'math': math}
    try:
        config = json.loads(sys.stdin.readline())
        program = compile(config['source'], '<designer>', 'exec')
        if config['entry'] == 'syntax':
            function = lambda packet: True
        else:
            exec(program, namespace)
            function = namespace[config['entry']]
        for line in sys.stdin:
            packet = json.loads(line)
            if config['entry'] == 'step':
                for frame in packet.get('cameras', {}).values():
                    frame['rgb'] = bytes.fromhex(frame['rgb'])
            result = function(packet)
            print(json.dumps({'result': result}, allow_nan=False), flush=True)
    except BaseException as error:
        print(json.dumps({'error': type(error).__name__ + ': ' + str(error)[:300]}), flush=True)
