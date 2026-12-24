import json
import os
import re
import select
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def isolated(source, entry):
    worker = Path(__file__).with_name('worker.py').resolve()
    process = subprocess.Popen([sys.executable, '-I', '-S', '-B', str(worker)], cwd='/', env={},
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               bufsize=0, close_fds=True)
    os.set_blocking(process.stdin.fileno(), False)

    def exchange(packet, receive=True):
        deadline = time.monotonic()+2
        pending = json.dumps(packet, allow_nan=False).encode()+b'\n'
        response = bytearray()
        while pending or receive:
            timeout = deadline-time.monotonic()
            if timeout <= 0:
                raise ValueError('Program timed out')
            readable, writable, _ = select.select([process.stdout], [process.stdin] if pending else [], [], timeout)
            if writable:
                pending = pending[os.write(process.stdin.fileno(), pending):]
            if readable:
                data = process.stdout.read(4096)
                if not data:
                    raise ValueError('Worker terminated: sandbox or resource limit')
                response.extend(data)
                if len(response) > 16384:
                    raise ValueError('Program output exceeds 16 KiB')
                if b'\n' in response:
                    message = json.loads(response.decode())
                    if not isinstance(message, dict) or 'result' not in message or pending:
                        raise ValueError(str(message)[:400])
                    return message['result']

    try:
        exchange(dict(source=source, entry=entry), False)
        yield exchange
    except (OSError, RecursionError) as error:
        raise ValueError('Worker communication failed') from error
    finally:
        process.kill()
        process.wait()
        process.stdin.close()
        process.stdout.close()


def validate_source(source):
    if not isinstance(source, str) or not 0 < len(source) <= 24000:
        raise ValueError('Expected 1..24000 characters of Python')
    with isolated(source, 'syntax') as check:
        check(None)


def workspace(files, payload, public):
    request = json.loads(payload)
    action = request['action']
    if action == 'list':
        return sorted(files)
    name = request['name']
    if not re.fullmatch(r'[a-z][a-z0-9_]{0,30}\.py', name):
        raise ValueError('Expected a simple .py filename')
    if action == 'write':
        source = request['source']
        if name not in files and len(files) >= 12:
            raise ValueError('File limit')
        validate_source(source)
        files[name] = source
        return dict(saved=name)
    if action == 'read':
        return files[name]
    if action == 'run':
        with isolated(files[name], 'analyze') as analyze:
            result = analyze(dict(public, args=request.get('args')))
            json.dumps(result, allow_nan=False)
            return result
    raise ValueError('Unknown workspace action')
