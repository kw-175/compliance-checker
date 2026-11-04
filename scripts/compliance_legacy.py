"""Linux-only proof and exact-PID shutdown of this project's legacy launchers.

No model imports. A shared UID, port, process name, PGID or PID file alone is
never authority to signal. Legacy groups can contain unrelated sibling services.
"""
from __future__ import annotations

import errno
import ctypes
import hashlib
import os
from pathlib import Path
import re
import signal
import socket
import stat
import subprocess
import time


class LegacyError(RuntimeError):
    pass


def listener_view(protected_ports):
    """ss exposes PID ownership only where the current user can inspect it."""
    view = {'tcp': {}, 'unix': {}, 'protected': set()}
    try:
        tcp = subprocess.check_output(['ss', '-H', '-ltnp'], text=True, timeout=10)
        unix = subprocess.check_output(['ss', '-H', '-lxnp'], text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        raise LegacyError('Cannot establish endpoint ownership with ss') from exc
    for line in tcp.splitlines():
        fields = line.split()
        match = re.search(r':(\d+)$', fields[3]) if len(fields) >= 4 else None
        if not match:
            continue
        port = int(match[1])
        pids = {int(pid) for pid in re.findall(r'pid=(\d+)', line)}
        view['tcp'].setdefault(port, set()).update(pids)
        if port in protected_ports:
            view['protected'].update(pids)
    for line in unix.splitlines():
        fields = line.split()
        pids = {int(pid) for pid in re.findall(r'pid=(\d+)', line)}
        for field in fields:
            if field.startswith('/'):
                view['unix'].setdefault(field, set()).update(pids)
    return view


def endpoint_pids(item, view):
    if item.get('socket'):
        return view['unix'].get(item['socket'], set())
    return view['tcp'].get(item.get('port'), set())


def process_table():
    """Only stat/UID inventory; command/environment reads stay target-specific."""
    table = {}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            if fields[0] != 'Z':
                table[int(path.name)] = {'ppid': int(fields[1]), 'uid': path.stat().st_uid}
        except (OSError, ValueError, IndexError):
            continue
    return table


def basic_identity(pid):
    path = Path('/proc') / str(int(pid))
    try:
        fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return {'pid': int(pid), 'uid': path.stat().st_uid, 'start_ticks': fields[19]}
    except FileNotFoundError:
        return None
    except (OSError, ValueError, IndexError) as exc:
        raise LegacyError('Cannot inspect process lifetime; refusing to assume it exited') from exc


def details(pid):
    try:
        path = Path('/proc') / str(int(pid))
        fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        uid = path.stat().st_uid
        if uid != os.getuid():
            return {'pid': int(pid), 'uid': uid, 'start_ticks': fields[19]}
        raw = (path / 'cmdline').read_bytes()
        env = dict(x.split('=', 1) for x in (path / 'environ').read_text().split('\0') if '=' in x)
        return {'pid': int(pid), 'uid': uid, 'start_ticks': fields[19],
                'ppid': int(fields[1]), 'cwd': os.readlink(path / 'cwd'),
                'exe': os.readlink(path / 'exe'),
                'argv': raw.decode().rstrip('\0').split('\0'),
                'argv_sha256': hashlib.sha256(raw).hexdigest(),
                'gpu': env.get('CUDA_VISIBLE_DEVICES')}
    except (OSError, ValueError, IndexError, UnicodeError):
        return None


def proof(detail):
    # Never persist command lines/environment: they might contain credentials.
    return {key: detail[key] for key in ('pid', 'uid', 'start_ticks', 'cwd', 'exe', 'argv_sha256')}


def matches(saved):
    current = details(saved.get('pid', 0))
    return bool(current and current.get('uid') == os.getuid()
                and all(current.get(key) == saved.get(key) for key in
                        ('pid', 'uid', 'start_ticks', 'cwd', 'exe', 'argv_sha256')))


def option(argv, key):
    values = []
    for index, arg in enumerate(argv):
        if arg == key and index + 1 < len(argv):
            values.append(argv[index + 1])
        elif arg.startswith(key + '='):
            values.append(arg[len(key) + 1:])
    return values[0] if len(values) == 1 else None


def identity_key(item):
    import json
    expected = {key: item.get(key) for key in ('name', 'module', 'kind', 'port', 'socket', 'venv', 'cwd')}
    return hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()


def verify_root(item, root):
    if not root or root.get('uid') != os.getuid():
        raise LegacyError(item['name'] + ': endpoint owner is not this account or cannot be inspected')
    runtime = Path(item['cwd']).resolve()
    binary = runtime / item['venv'] / 'bin'
    if Path(root.get('cwd', '')).resolve() != runtime:
        raise LegacyError(item['name'] + ': process cwd is not this runtime project')
    if root.get('exe') != str((binary / 'python').resolve()):
        raise LegacyError(item['name'] + ': process interpreter does not match its project venv')
    argv = root['argv']
    if item.get('socket'):
        endpoint_ok = option(argv, '--uds') == item['socket']
    else:
        endpoint_ok = option(argv, '--port') == str(item['port'])
    if not endpoint_ok:
        raise LegacyError(item['name'] + ': command does not match the configured endpoint')
    if item.get('gpu') is not None and root.get('gpu') != item['gpu']:
        raise LegacyError(item['name'] + ': physical GPU does not match the project registry')
    module = item.get('module')
    if module:
        tail = argv[3:]
        if tail[:1] == ['--app-dir']:
            tail = tail[2:]
        elif tail and tail[0].startswith('--app-dir='):
            tail = tail[1:]
        launch_ok = (len(argv) >= 4 and argv[1:3] == ['-m', 'uvicorn'] and tail[:1] == [module])
        app_dir = option(argv, '--app-dir')
        # Old launchers import from cwd; explicitly selected source must be in
        # this project or its current configured source, never an arbitrary tree.
        allowed_sources = {str(runtime), str(Path(option(item['command'], '--app-dir') or runtime).resolve())}
        if app_dir and str(Path(app_dir).resolve()) not in allowed_sources:
            launch_ok = False
    elif item.get('kind') == 'guard':
        model = str(runtime / 'models/Qwen/Qwen3Guard-Gen-0.6B')
        launch_ok = str(binary / 'vllm') in argv and 'serve' in argv and model in argv
    elif item.get('kind') == 'ocr-vllm':
        launch_ok = (str(binary / 'paddleocr') in argv and 'genai_server' in argv
                     and option(argv, '--model_dir') == str(runtime / 'models/paddleocr_vl/PaddleOCR-VL-1.5')
                     and option(argv, '--backend_config') == str(runtime / 'ops/paddleocr_vl_vllm_config.yaml'))
    elif item.get('kind') == 'ocr-api':
        launch_ok = (str(binary / 'paddlex') in argv and '--serve' in argv
                     and option(argv, '--pipeline') == str(runtime / 'ops/PaddleOCR-VL-serving.yaml'))
    else:
        launch_ok = False
    if not launch_ok:
        raise LegacyError(item['name'] + ': command is not the configured project component')


def snapshot(item, view, table):
    pids = endpoint_pids(item, view)
    if len(pids) != 1:
        raise LegacyError(item['name'] + ': endpoint PID is unknown or ambiguous; no lifecycle actions taken')
    return snapshot_root(item, next(iter(pids)), view, table)


def snapshot_root(item, pid, view, table):
    # The caller must prove root ownership via its listener or the launch nonce.
    root = details(pid)
    verify_root(item, root)
    selected = {pid}
    while True:
        expanded = selected | {child for child, row in table.items() if row['ppid'] in selected}
        if expanded == selected:
            break
        selected = expanded
    if selected & view['protected']:
        raise LegacyError(item['name'] + ': process tree overlaps a protected service')
    members = []
    for child in sorted(selected):
        detail = details(child)
        if detail is None:
            if basic_identity(child) is not None:
                raise LegacyError(item['name'] + ': cannot inspect a live descendant; no lifecycle actions taken')
            continue
        if (detail.get('uid') != os.getuid() or detail.get('cwd') != root['cwd']
                or detail.get('exe') != root['exe']):
            raise LegacyError(item['name'] + ': descendant identity is outside the verified project tree')
        members.append(proof(detail))
    if not matches(proof(root)) or not any(member['pid'] == pid for member in members):
        raise LegacyError(item['name'] + ': endpoint identity changed during inspection')
    result = {'kind': 'verified-project', 'identity_key': identity_key(item),
              'component': item['name'], 'root': proof(root), 'members': members,
              'source_root': option(root['argv'], '--app-dir') or root['cwd'],
              'gpu': root.get('gpu') if item.get('gpu') is not None else None}
    if item.get('socket'):
        path = Path(item['socket'])
        info = path.lstat()
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
            raise LegacyError(item['name'] + ': Unix socket is not owned by this account')
        result['socket_identity'] = [info.st_dev, info.st_ino, info.st_uid]
    return result


def surviving_members(saved):
    result = []
    for member in saved.get('members', []):
        current = basic_identity(member.get('pid', 0))
        if not current or current.get('start_ticks') != member.get('start_ticks'):
            continue  # Exited or PID reused: never signal its replacement.
        if not matches(member):
            # /proc/cwd or cmdline may disappear just before stat becomes Z.
            # Recheck the lifetime, rather than treating an exiting process as
            # an identity change or silently ignoring a genuinely live one.
            time.sleep(.01)
            current = basic_identity(member['pid'])
            if not current or current.get('start_ticks') != member.get('start_ticks'):
                continue
            if not matches(member):
                raise LegacyError('Previously verified project process changed identity; refuse to signal')
        result.append(member)
    return result


def refresh_members(saved, protected_pids):
    """Capture model workers spawned after the global preflight, before signals."""
    members = {row['pid']: row for row in surviving_members(saved)}
    root = saved['root']
    if matches(root):
        table = process_table()
        selected = {root['pid']}
        while True:
            expanded = selected | {pid for pid, row in table.items() if row['ppid'] in selected}
            if expanded == selected:
                break
            selected = expanded
        for pid in selected:
            current = details(pid)
            if current is None:
                if basic_identity(pid) is not None:
                    raise LegacyError('Cannot inspect a newly spawned project descendant')
                continue
            if (current.get('uid') != root['uid'] or current.get('cwd') != root['cwd']
                    or current.get('exe') != root['exe']):
                raise LegacyError('New descendant is outside the verified project identity')
            members[pid] = proof(current)
    if set(members) & protected_pids:
        raise LegacyError('Refuse shutdown: refreshed process tree overlaps a protected service')
    return {**saved, 'members': [members[pid] for pid in sorted(members)]}


def clean_socket(item, saved):
    if not item.get('socket') or not saved.get('socket_identity'):
        return
    path = Path(item['socket'])
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if ([info.st_dev, info.st_ino, info.st_uid] != saved['socket_identity']
            or not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid()):
        return
    if surviving_members(saved):
        return
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(.4)
        try:
            probe.connect(str(path))
            return
        except OSError as exc:
            if exc.errno not in (errno.ENOENT, errno.ECONNREFUSED):
                return
    # Do not unlink a replacement inode created since the inspection/probe.
    try:
        current = path.lstat()
    except FileNotFoundError:
        return
    if [current.st_dev, current.st_ino, current.st_uid] == saved['socket_identity']:
        path.unlink()


def pidfd_syscall(name, *arguments):
    """Use the host's installed syscall definitions when Python lacks wrappers."""
    machine = os.uname().machine
    if machine == 'x86_64' and ctypes.sizeof(ctypes.c_void_p) == 8:
        headers = [Path('/usr/include/x86_64-linux-gnu/asm/unistd_64.h')]
    elif machine in ('aarch64', 'arm64', 'riscv64') and ctypes.sizeof(ctypes.c_void_p) == 8:
        headers = [Path('/usr/include/asm-generic/unistd.h')]
    else:
        raise LegacyError('No audited pidfd syscall fallback for this architecture')
    number = None
    for header in headers:
        try:
            match = re.search(r'^#define __NR_' + re.escape(name) + r'\s+(\d+)\b', header.read_text(), re.M)
        except OSError:
            continue
        if match:
            number = int(match[1])
            break
    if number is None:
        raise LegacyError('Python lacks pidfd support and the local syscall header is unavailable; no unsafe PID fallback')
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(ctypes.c_long(number), *(ctypes.c_long(int(arg)) for arg in arguments))
    if result == -1:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def pidfd_open(pid):
    if hasattr(os, 'pidfd_open'):
        return os.pidfd_open(pid)
    return pidfd_syscall('pidfd_open', pid, 0)


def pidfd_send(fd, sig):
    if hasattr(signal, 'pidfd_send_signal'):
        return signal.pidfd_send_signal(fd, sig)
    return pidfd_syscall('pidfd_send_signal', fd, sig, 0, 0)


def check_pidfd_support():
    # Signal 0 is a permission/existence query, not a delivered process signal.
    # Only the launcher itself is probed, before any project services are stopped.
    try:
        fd = pidfd_open(os.getpid())
        try:
            pidfd_send(fd, 0)
        finally:
            os.close(fd)
    except OSError as exc:
        raise LegacyError('Kernel pidfd support is unavailable; no project services have been stopped') from exc


def terminate(saved, protected_pids, timeout=15.):
    """Never killpg: legacy OCR services demonstrably share a PGID."""
    survivors = surviving_members(saved)
    if {member['pid'] for member in survivors} & protected_pids:
        raise LegacyError('Refuse shutdown: target overlaps a protected service')
    handles = {}
    try:
        for member in survivors:
            try:
                fd = pidfd_open(member['pid'])
            except ProcessLookupError:
                continue
            if not matches(member):
                os.close(fd)
                raise LegacyError('PID identity changed while opening pidfd; no signals sent')
            handles[member['pid']] = (member, fd)
        def alive(pid):
            # All descriptors above were opened only after strict project,
            # command, UID and start-tick validation. After SIGTERM, proc
            # argv/cwd/exe can change or disappear while the same process is
            # still cleaning up. The held pidfd cannot retarget a reused PID.
            member, _ = handles[pid]
            current = basic_identity(pid)
            if not current or current.get('start_ticks') != member['start_ticks']:
                return False
            if current.get('uid') != member['uid'] or current.get('uid') != os.getuid():
                raise LegacyError('Authorized shutdown process changed UID; refuse further signals')
            return True

        def remaining():
            return [pid for pid in handles if alive(pid)]

        def send(pid, sig):
            if not alive(pid):
                return
            try:
                pidfd_send(handles[pid][1], sig)
            except ProcessLookupError:
                pass
        root = saved['root']['pid']
        deadline = time.monotonic() + timeout
        if root in handles:
            send(root, signal.SIGTERM)
            grace = min(deadline, time.monotonic() + 3.)
            while alive(root) and time.monotonic() < grace:
                time.sleep(.1)
        for pid in handles:
            if pid != root:
                send(pid, signal.SIGTERM)
        while remaining() and time.monotonic() < deadline:
            time.sleep(.1)
        for pid in remaining():
            send(pid, signal.SIGKILL)
        deadline = time.monotonic() + 5.
        while remaining() and time.monotonic() < deadline:
            time.sleep(.1)
        if remaining():
            raise LegacyError('Verified legacy process tree did not exit completely')
    finally:
        for _, fd in handles.values():
            os.close(fd)
