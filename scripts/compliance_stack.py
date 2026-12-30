#!/usr/bin/env python3
"""KW stack lifecycle. Standard library only; no inference or side effects on import."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import stat
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

PROTECTED_PORTS = {8200, 23000, 8081, 8300}
ACTIONS = ('plan', 'check', 'status', 'start', 'stop', 'restart', 'logs')
GPU_ENV_ALIASES = {'guard-vllm': 'QWEN3GUARD_GPU', 'sam3': 'SAM3_GPU', 'picture': 'PICTURE_GPU'}
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compliance_legacy as legacy



class StackError(RuntimeError):
    pass


def message(text):
    print(text, flush=True)


def expand(value, runtime, code):
    return str(value).replace('${RUNTIME_ROOT}', str(runtime)).replace('${CODE_ROOT}', str(code))


def safe_environment(env):
    return {k: ('<redacted>' if re.search(r'key|secret|password|authorization|credential', k, re.I)
                     or ('TOKEN' in k.upper() and 'TOKENS' not in k.upper()) or ('://' in v and ('@' in v or '?' in v)) else v) for k, v in env.items()}


def gpu_index(value):
    """One physical GPU per service; never interpret CUDA logical IDs or lists."""
    if isinstance(value, bool) or not re.fullmatch(r'[0-9]+', str(value)):
        raise StackError('GPU must be one non-negative physical index, e.g. 0 or 3 (not cuda:0, cpu or a list)')
    return str(int(value))


def select_gpus(config, overrides, names):
    """CLI overrides are invocation-local; explicit services always beat all=."""
    config = deepcopy(config)
    eligible = {name for name in names if config['services'][name].get('gpu') is not None}
    requested = {}
    for assignment in overrides:
        if assignment.count('=') != 1:
            raise StackError('--gpu expects SERVICE=INDEX; repeat the flag for each service')
        name, value = (part.strip() for part in assignment.split('='))
        if name != 'all' and name not in eligible:
            raise StackError('--gpu target must be a GPU service in this profile: ' + ', '.join(sorted(eligible)))
        if name in requested:
            raise StackError('Duplicate --gpu target: ' + name)
        requested[name] = gpu_index(value)
    if 'all' in requested and not eligible:
        raise StackError('This profile has no GPU services')
    for name in eligible:
        item = config['services'][name]
        item['gpu'] = requested.get(name, requested.get('all', item['gpu']))
    # Physical selectors and informational aliases must never contradict CUDA.
    # Logical device strings (cuda:0 / gpu:0) remain relative to this one GPU.
    for name, key in GPU_ENV_ALIASES.items():
        if name in config['services']:
            item = config['services'][name]
            item['env'][key] = item['gpu']
    if 'guard-api' in config['services'] and 'guard-vllm' in config['services']:
        config['services']['guard-api']['env']['QWEN3GUARD_GPU'] = config['services']['guard-vllm']['gpu']
    return config


def check_gpu_devices(specs):
    """Read-only hardware inventory, before any restart signals or launches."""
    wanted = {item['gpu'] for item in specs if item.get('gpu') is not None}
    if not wanted:
        return
    try:
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader,nounits'],
                                         text=True, timeout=10, stderr=subprocess.DEVNULL)
        available = {gpu_index(line.strip()) for line in output.splitlines() if line.strip()}
    except (OSError, subprocess.SubprocessError, StackError) as exc:
        raise StackError('Cannot verify physical GPUs with nvidia-smi; no services started/stopped') from exc
    missing = wanted - available
    if missing:
        raise StackError('Physical GPU(s) not present: ' + ', '.join(sorted(missing))
                         + '; available: ' + ', '.join(sorted(available)) + '; no services started/stopped')


def load_config(path, runtime, code):
    data = json.loads(Path(path).read_text())
    if data.get('schema') != 1:
        raise StackError('Unsupported stack config schema')
    data = deepcopy(data)
    for item in data['services'].values():
        item['env'] = {k: expand(os.environ.get(k, v), runtime, code) for k,v in item.get('env', {}).items()}
        for key in ('socket',):
            if key in item:item[key] = expand(item[key], runtime, code)
        if 'port' in item:
            port = item['port']
            if type(port) is not int or not 1 <= port <= 65535 or port in PROTECTED_PORTS:
                raise StackError('Managed port is invalid or protected: ' + str(port))
        if item.get('gpu') is not None:
            item['gpu'] = gpu_index(item['gpu'])
    data['global_env'] = {k: expand(os.environ.get(k, v), runtime, code) for k,v in data['global_env'].items()}
    return data


def specification(name, config, runtime, code):
    item = deepcopy(config['services'][name])
    binary = runtime / item['venv'] / 'bin'
    env = {**config['global_env'], **item['env'], 'CUDA_VISIBLE_DEVICES':item.get('gpu','')}
    if item.get('gpu') is not None:
        env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    if name == 'picture' and env.get('PICTURE_VISION_PROVIDER') in {'qwen_sam3_api_fusion', 'qwen35_sam3_api_fusion'}:
        # CPU MediaPipe probes EGL on first use. Avoid initializing the NVIDIA
        # graphics context in this API worker when a local Mesa vendor exists.
        mesa = Path('/usr/share/glvnd/egl_vendor.d/50_mesa.json')
        egl_keys = ('__EGL_VENDOR_LIBRARY_FILENAMES', '__EGL_VENDOR_LIBRARY_DIRS')
        if mesa.is_file() and not any(key in env or key in os.environ for key in egl_keys):
            env['__EGL_VENDOR_LIBRARY_FILENAMES'] = str(mesa)
    if name == 'asr':
        aligner = env.get('QWEN3ASR_RISK_ALIGNER', '').strip()
        if aligner:
            # Use the effective NAS path (including operator overrides) for plan and check.
            required = item.setdefault('required_paths', [])
            required.extend(str(Path(aligner) / file) for file in (
                'config.json', 'preprocessor_config.json', 'tokenizer_config.json',
                'vocab.json', 'merges.txt', 'model.safetensors',
            ))
    module = item.get('module')
    if module:
        command = [str(binary/'python'), '-m', 'uvicorn', '--app-dir', str(code), module]
        if item.get('socket'):
            command += ['--uds', item['socket'], '--workers','1','--no-access-log']
        else:
            command += ['--host', item['host'], '--port', str(item['port'])]
    elif item['kind'] == 'guard':
        command = [str(binary/'vllm'),'serve',str(runtime/'models/Qwen/Qwen3Guard-Gen-0.6B'),
            '--served-model-name','Qwen3Guard-Gen-0.6B','--host',item['host'],'--port',str(item['port']),
            '--dtype','auto','--max-model-len','1536','--max-num-seqs',env.get('QWEN3GUARD_MAX_NUM_SEQS','8'),
            '--gpu-memory-utilization',env.get('QWEN3GUARD_GPU_MEMORY_UTILIZATION','0.08'),'--trust-remote-code']
    elif item['kind'] == 'ocr-vllm':
        command = [str(binary/'paddleocr'),'genai_server','--model_name','PaddleOCR-VL-1.5-0.9B',
            '--model_dir',str(runtime/'models/paddleocr_vl/PaddleOCR-VL-1.5'),'--host',item['host'],
            '--port',str(item['port']),'--backend','vllm','--backend_config',str(runtime/'ops/paddleocr_vl_vllm_config.yaml')]
    else:
        command = [str(binary/'paddlex'),'--serve','--pipeline',str(runtime/'ops/PaddleOCR-VL-serving.yaml'),
            '--host',item['host'],'--port',str(item['port'])]
    if name == 'finebox':
        command = ['/usr/bin/nice','-n','10',*command]
    env['PATH'] = str(binary)+os.pathsep+os.environ.get('PATH','')
    # uvicorn --app-dir selects the requested source; cwd retains runtime .env.
    item.update(name=name,command=command,environment=env,cwd=str(runtime))
    return item


def process_identity(pid):
    try:
        proc=Path('/proc')/str(int(pid))
        fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
        if fields[0]=='Z':return None
        env=dict(x.split('=',1) for x in (proc/'environ').read_bytes().decode().split('\0') if '=' in x)
        return {'uid':proc.stat().st_uid,'pid':int(pid),'start_ticks':fields[19],
                'pgid':int(fields[2]),'session':int(fields[3]),'instance':env.get('COMPLIANCE_STACK_INSTANCE'),
                'gpu':env.get('CUDA_VISIBLE_DEVICES')}
    except (OSError,ValueError,IndexError,UnicodeError):
        return None


def owned(record):
    if not record or record.get('uid') != os.getuid():return False
    current=process_identity(record.get('pid',0))
    return bool(current and current['uid']==os.getuid() and current['pgid']==record['pid']
        and current['session']==record['pid'] and current['start_ticks']==record.get('start_ticks')
        and current['instance']==record.get('instance') and record.get('instance'))


def group_members(record):
    members=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:
            fields=(path/'stat').read_text().rsplit(')',1)[1].split()
            if fields[0]=='Z' or int(fields[2])!=record['pid']:continue
            uid=path.stat().st_uid
            # Read identity/environment only for members of this exact group.
            identity=process_identity(int(path.name)) if uid==os.getuid() else None
            members.append(identity or {'pid':int(path.name),'uid':uid,'pgid':int(fields[2]),
                'session':int(fields[3]),'start_ticks':fields[19],'instance':None})
        except (OSError,ValueError,IndexError):continue
    return members


def safe_group(record):
    members=group_members(record)
    return bool(members) and all(p['uid']==os.getuid() and p['instance']==record['instance']
        and p['session']==record['pid'] for p in members)


def terminate(record, timeout=15.):
    if not (owned(record) or safe_group(record)) or not safe_group(record):
        raise StackError('Refuse to signal a process without matching UID/PID/start-time/instance and group ownership')
    os.killpg(record['pid'],signal.SIGTERM)
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if not group_members(record):return
        time.sleep(.2)
    if safe_group(record):
        os.killpg(record['pid'],signal.SIGKILL)
        deadline=time.monotonic()+5.
        while group_members(record) and time.monotonic()<deadline:time.sleep(.1)
        if group_members(record):raise StackError('Owned process group did not exit after SIGKILL')
    elif group_members(record):
        raise StackError('Refuse SIGKILL: process-group ownership could not be proved')


def http_probe(item, path=None, *, timeout=3., method="GET"):
    path=path or item['health']
    try:
        if item.get('socket'):
            connection=http.client.HTTPConnection('localhost',timeout=timeout)
            connection.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
            connection.sock.settimeout(timeout)
            connection.sock.connect(item['socket'])
            try:
                connection.request(method,path)
                response=connection.getresponse(); body=response.read(2_000_000)
                if not 200 <= response.status < 300:return False, 'http_'+str(response.status)
            finally:connection.close()
        else:
            url='http://127.0.0.1:'+str(item['port'])+path
            request=urllib.request.Request(url,data=b'{}' if method=='POST' else None,method=method,headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(request,timeout=timeout) as response:
                body=response.read(2_000_000)
        if path=='/openapi.json':
            paths=json.loads(body).get('paths',{})
            required=item.get('required_api_paths', ['/v1/sam3/box-detect'] if item.get('name')=='sam3' else [])
            return all(api_path in paths for api_path in required), 'api capability (inference unverified)'
        if path in ('/ready','/api/v1/readiness'):
            payload=json.loads(body)
            if payload.get('status') != 'ready':return False,'not_ready'
            if item.get('name') == 'asr':
                aligner = item['environment'].get('QWEN3ASR_RISK_ALIGNER', '').strip()
                if aligner and (payload.get('risk_aligner') != aligner or payload.get('risk_aligner_loaded') is not True):
                    return False, 'risk_aligner_not_ready'
        return True,'http_ok'
    except (OSError,ValueError,http.client.HTTPException) as exc:
        return False,type(exc).__name__


def endpoint_busy(item):
    if item.get('socket'):return Path(item['socket']).exists()
    try:
        with socket.create_connection(('127.0.0.1',item['port']),timeout=.4):return True
    except OSError:return False


def check_files(specs, code, runtime):
    errors=[]
    for item in specs:
        command=item['command']; binary=command[3] if item['name']=='finebox' else command[0]
        if not os.access(binary,os.X_OK):errors.append(item['name']+': missing executable '+binary)
        for rel in item.get('required_paths',[]):
            if not (runtime/rel).exists():errors.append(item['name']+': missing resource '+str(runtime/rel))
        module=item.get('module')
        if module:
            module_file=code/(module.split(':')[0].replace('.','/')+'.py')
            module_package=code/module.split(':')[0].replace('.','/')/'__init__.py'
            if not module_file.exists() and not module_package.exists():errors.append('Missing source: '+str(module_file))
        for argument in command:
            if argument.startswith(str(runtime)) and any(argument.endswith(s) for s in ('.yaml',)) and not Path(argument).is_file():
                errors.append('Missing config: '+argument)
        if item['name']=='finebox':
            directory=Path(item['environment']['OCR_FINEBOX_MODEL_DIR'])
            for path in (directory/'inference.pdiparams', directory.parent/'PP-OCRv5_mobile_rec_infer.tar'):
                if not path.is_file():errors.append('Missing local finebox weight/archive: '+str(path))
    if any(x['name']=='picture' for x in specs):
        for rel in ('picture/domain/visual_safety.py','picture/providers/safety/visual_localization.py'):
            if not (code/rel).is_file():errors.append('CODE_ROOT lacks current visual fix: '+rel+'; choose the saved fixed source explicitly')
    if errors:raise StackError('\n'.join(errors))


def read_record(path):
    if not path.exists():return None
    if path.is_symlink() or path.stat().st_uid!=os.getuid():raise StackError('Foreign or symlink state file: '+str(path))
    try:return json.loads(path.read_text())
    except (ValueError,OSError) as exc:raise StackError('Invalid state file: '+str(path)) from exc


def write_record(path, record):
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temporary.open('x') as output:
        os.chmod(temporary,0o600);json.dump(record,output,indent=2);output.write('\n')
    temporary.replace(path)


@contextmanager
def state_lock(directory):
    directory.mkdir(parents=True,exist_ok=True,mode=0o700)
    if directory.stat().st_uid!=os.getuid():raise StackError('State directory belongs to another user')
    directory.chmod(0o700)
    with (directory/'lifecycle.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield


def wait_ready(item, record, timeout):
    deadline=time.monotonic()+timeout
    warmed=False
    while time.monotonic()<deadline:
        if not owned(record):raise StackError(item['name']+' exited before readiness; see '+record['log'])
        if item.get('warmup') and not warmed:
            warmed=http_probe(item,item['warmup'],method='POST',timeout=min(180.,max(.1,deadline-time.monotonic())))[0]
            if not warmed:
                time.sleep(1.);continue
        ok,_=http_probe(item,item.get('ready'))
        if ok and (item['name']!='sam3' or http_probe(item,'/openapi.json')[0]):return
        time.sleep(1.)
    raise StackError(item['name']+' readiness timeout; see '+record['log'])



def source_revision(code):
    try:
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=code,stderr=subprocess.DEVNULL,timeout=5).strip()
        diff=subprocess.check_output(['git','diff','HEAD','--'],cwd=code,stderr=subprocess.DEVNULL,timeout=5)
        return head.decode()+(':'+hashlib.sha256(diff).hexdigest() if diff else '')
    except (OSError,subprocess.SubprocessError):return 'unversioned'


def fingerprint(item,code):
    return hashlib.sha256(json.dumps([item['command'],item['environment'],str(code),source_revision(code)],
        sort_keys=True).encode()).hexdigest()


def owned_stale_socket(item,record):
    path=Path(item.get('socket','/nonexistent'))
    expected=record.get('socket_identity') if record else None
    if not expected or not path.exists() or path.is_symlink() or group_members(record):return False
    info=path.stat()
    return (stat.S_ISSOCK(info.st_mode) and [info.st_dev,info.st_ino,info.st_uid] == expected
            and info.st_uid==os.getuid())


def clean_owned_socket(item,record):
    if owned_stale_socket(item,record):
        Path(item['socket']).unlink()  # Proven inactive IPC socket only, never data/history.


def legacy_state_path(directory, item):
    return directory / (item['name'] + '.legacy.json')


def inspection_spec(item, *, record=None, saved=None):
    """A proven prior instance is inspected on its actual, not requested, GPU.

    No GPU override grants ownership. Only a live controller nonce or a matching
    previously verified root permits reading its old selector. Unknown legacy
    processes still have to match the requested registry, including GPU.
    """
    if item.get('gpu') is None:
        return item
    pid = None
    if record and owned(record):
        pid = record['pid']
    elif saved and legacy.matches(saved.get('root', {})):
        pid = saved['root']['pid']
    if pid is None:
        return item
    root = legacy.details(pid)
    if not root or root.get('uid') != os.getuid():
        raise StackError(item['name'] + ': cannot verify the previous instance GPU')
    return {**item, 'gpu': gpu_index(root.get('gpu'))}


def require_gpu_match(specs, targets):
    """start never migrates/reuses a running instance on a different GPU."""
    for item in specs:
        target = targets[item['name']]
        if item.get('gpu') is None or target['mode'] in ('absent', 'stale-socket'):
            continue
        if target.get('gpu') != item['gpu']:
            raise StackError(item['name'] + ': running GPU=' + str(target.get('gpu'))
                             + ', requested GPU=' + item['gpu']
                             + '; use explicit restart or stop then start; this instance was not migrated')


def inspect_targets(specs, directory):
    """Read-only inventory of the entire selected scope, before any signals."""
    view = legacy.listener_view(PROTECTED_PORTS)
    table = None
    result = {}
    for item in specs:
        name = item['name']
        record = read_record(directory / (name + '.json'))
        members = group_members(record) if record else []
        if record and (owned(record) or safe_group(record)):
            if {row['pid'] for row in members} & view['protected']:
                raise StackError(name + ': managed group overlaps a protected service')
            current_item = inspection_spec(item, record=record)
            if owned(record) and not safe_group(record):
                # vLLM setproctitle can erase child /proc/environ. A trusted
                # root still proves ancestry, but never authorizes killpg.
                if table is None:
                    table = legacy.process_table()
                saved = legacy.snapshot_root(current_item, record['pid'], view, table)
                saved['launched_by_controller'] = True
                result[name] = {'mode': 'managed-tree', 'record': saved, 'gpu': saved.get('gpu')}
            else:
                result[name] = {'mode': 'managed' if owned(record) else 'managed-orphans', 'record': record,
                                'gpu': current_item.get('gpu') if owned(record) else record.get('gpu')}
            continue
        stored = read_record(legacy_state_path(directory, item))
        if stored and stored.get('identity_key') != legacy.identity_key(item):
            stored = None  # A different component/config is never authority.
        pids = legacy.endpoint_pids(item, view)
        present = (item.get('socket') in view['unix'] or Path(item['socket']).exists()) if item.get('socket') else item.get('port') in view['tcp']
        if pids:
            if table is None:
                table = legacy.process_table()
            previous = stored if stored and pids == {stored.get('root', {}).get('pid')} else None
            current_item = inspection_spec(item, saved=previous)
            try:
                saved = legacy.snapshot(current_item, view, table)
            except (legacy.LegacyError, OSError) as exc:
                raise StackError(name + ': unmanaged endpoint cannot be verified: ' + str(exc)) from exc
            result[name] = {'mode': 'verified-project', 'record': saved, 'gpu': saved.get('gpu')}
            continue
        if stored:
            live = legacy.surviving_members(stored)
            if live:
                if {row['pid'] for row in live} & view['protected']:
                    raise StackError(name + ': legacy survivors overlap a protected service')
                result[name] = {'mode': 'legacy-orphans', 'record': stored, 'gpu': stored.get('gpu')}
                continue
        if members:
            raise StackError(name + ': unverified orphan process group remains; refusing to assume it exited')
        known_stale = owned_stale_socket(item, record)
        legacy_stale = False
        if stored and item.get('socket') and stored.get('socket_identity'):
            try:
                info = Path(item['socket']).lstat()
                legacy_stale = (stat.S_ISSOCK(info.st_mode) and info.st_uid == os.getuid()
                    and [info.st_dev, info.st_ino, info.st_uid] == stored['socket_identity'])
            except FileNotFoundError:
                pass
        if present and not known_stale and not legacy_stale:
            raise StackError(name + ': unmanaged endpoint owner is unknown; no service has been started/stopped')
        result[name] = {'mode': 'stale-socket' if known_stale or legacy_stale else 'absent',
                        'record': stored if legacy_stale else record}
    return result


def endpoint_preflight(specs, directory, reuse=None):
    # reuse is a backwards-compatible no-op. Unverified endpoints are NEVER reused.
    return inspect_targets(specs, directory)


def pending_tasks(config):
    path = Path(config['global_env']['COMPLIANCE_TASK_DB'])
    if not path.exists():
        return []
    try:
        with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=5) as db:
            return db.execute("SELECT namespace,state,count(*) FROM runtime_tasks WHERE state IN ('queued','running') GROUP BY namespace,state").fetchall()
    except sqlite3.Error as exc:
        raise StackError('Cannot verify an idle task queue; refusing stop/restart') from exc


def ensure_idle(config):
    pending = pending_tasks(config)
    if pending:
        raise StackError('Tasks are queued/running; wait before full stop/restart: ' + repr(pending))


def stop_scope(specs, args):
    full = args.with_dependencies or args.profile in ('all', 'video', 'sam3', 'ocr', 'finebox')
    selected = [item for item in specs if full or item['role'] == 'application']
    reverse = list(reversed(selected))
    return [item for item in reverse if item['role'] == 'application'] + [item for item in reverse if item['role'] != 'application']


def target_summary(target):
    record = target.get('record') or {}
    if target['mode'] in ('verified-project', 'legacy-orphans', 'managed-tree'):
        return {'mode': target['mode'], 'pid': record['root']['pid'],
                'member_pids': [row['pid'] for row in record['members']],
                'source_root': record.get('source_root'), 'source_version_verified': False, 'gpu': target.get('gpu')}
    return {'mode': target['mode'], 'pid': record.get('pid'), 'gpu': target.get('gpu')}


def start_one(item, directory, code, *, timeout, reuse=None, target=None):
    state=directory/(item['name']+'.json');old=read_record(state)
    if target is not None:
        require_gpu_match([item], {item['name']: target})
    signature=fingerprint(item,code)
    if old and owned(old):
        if old.get('code_root')!=str(code) or old.get('launch_fingerprint')!=signature:
            raise StackError(item['name']+' code/config changed; schedule explicit restart (with dependencies when needed)')
        wait_ready(item,old,timeout);message(item['name']+': already managed and ready');return
    if old and safe_group(old):
        raise StackError(item['name'] + ': orphan managed workers remain; use restart')
    if target is None:
        target = inspect_targets([item], directory)[item['name']]
    if target['mode'] in ('managed-orphans', 'legacy-orphans'):
        raise StackError(item['name'] + ': verified orphan workers remain; use restart')
    if old:
        clean_owned_socket(item, old)
    if target['mode'] == 'stale-socket' and target.get('record', {}).get('kind') == 'verified-project':
        legacy.clean_socket(item, target['record'])
    if endpoint_busy(item):
        # Recheck live ownership after the global preflight to close PID races.
        current = inspect_targets([item], directory)[item['name']]
        require_gpu_match([item], {item['name']: current})
        if current['mode'] != 'verified-project':
            raise StackError(item['name'] + ': unowned endpoint could not be verified')
        saved = current['record']
        if item['role'] == 'application' and Path(saved['source_root']).resolve() != code:
            raise StackError(item['name'] + ': existing application uses different source; use restart')
        if not http_probe(item, item.get('ready'))[0]:
            raise StackError(item['name'] + ': verified existing endpoint is not ready; use restart')
        if item['name'] == 'sam3' and not http_probe(item, '/openapi.json')[0]:
            raise StackError('Existing SAM3 lacks box-detect; use restart for the current visual flow')
        write_record(legacy_state_path(directory, item), saved)
        message(item['name'] + ': reused verified project process; legacy PID=' + str(saved['root']['pid'])
                + '; source version UNVERIFIED; full stop/restart can safely migrate it')
        return
    logdir=directory/'logs';logdir.mkdir(exist_ok=True,mode=0o700)
    if item.get('socket'):
        socket_dir=Path(item['socket']).parent
        socket_dir.mkdir(parents=True,exist_ok=True,mode=0o700)
        if socket_dir.stat().st_uid!=os.getuid():raise StackError('Foreign Unix socket directory')
        socket_dir.chmod(0o700)
    instance=uuid.uuid4().hex
    env={**os.environ,**item['environment'],'COMPLIANCE_STACK_INSTANCE':instance}
    log=logdir/(item['name']+'-'+str(time.time_ns())+'.log')
    message(item['name']+': starting; GPU='+item.get('gpu','CPU')+'; log='+str(log))
    with log.open('xb') as output:
        process=subprocess.Popen(item['command'],cwd=item['cwd'],env=env,stdin=subprocess.DEVNULL,
            stdout=output,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True,umask=0o077)
    deadline=time.monotonic()+5.;identity=None
    while time.monotonic()<deadline:
        identity=process_identity(process.pid)
        if identity and identity['instance']==instance:break
        if process.poll() is not None:break
        time.sleep(.02)
    if not identity or identity['instance']!=instance:
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
        raise StackError(item['name']+': child did not establish identity; see '+str(log))
    record={**identity,'instance':instance,'log':str(log),'code_root':str(code),'command':item['command'],'launch_fingerprint':signature}
    try:
        write_record(state,record)
        wait_ready(item,record,timeout)
        if item.get('port') or item.get('socket'):
            view = legacy.listener_view(PROTECTED_PORTS)
            if legacy.endpoint_pids(item, view) != {record['pid']}:
                raise StackError(item['name'] + ': ready endpoint does not belong to the newly launched PID')
            saved = legacy.snapshot_root(item, record['pid'], view, legacy.process_table())
            saved['launched_by_controller'] = True
            write_record(legacy_state_path(directory, item), saved)
    except BaseException:
        if owned(record) or safe_group(record):
            if group_members(record) and not safe_group(record):
                terminate_managed(item, record)
            else:
                terminate(record)
        process.poll()
        raise
    if item.get('socket'):
        stat=Path(item['socket']).stat();record['socket_identity']=[stat.st_dev,stat.st_ino,stat.st_uid]
        write_record(state,record)
    message(item['name']+': ready (endpoint checks, not accuracy/redaction acceptance)')


def terminate_managed(item, record):
    if safe_group(record):
        terminate(record)
        return
    if not owned(record):
        raise StackError(item['name'] + ': no trusted root or fully owned group for cleanup')
    view = legacy.listener_view(PROTECTED_PORTS)
    saved = legacy.snapshot_root(inspection_spec(item, record=record), record['pid'], view, legacy.process_table())
    legacy.terminate(legacy.refresh_members(saved, view['protected']), view['protected'])


def stop_one(item, directory, target=None):
    if target and target['mode'] in ('verified-project', 'legacy-orphans', 'managed-tree'):
        saved = target['record']
        if saved.get('identity_key') != legacy.identity_key(item):
            raise StackError(item['name'] + ': component identity changed before stop')
        view = legacy.listener_view(PROTECTED_PORTS)
        pids = legacy.endpoint_pids(item, view)
        if pids and pids != {saved['root']['pid']}:
            raise StackError(item['name'] + ': endpoint identity changed since preflight; refusing stop')
        saved = legacy.refresh_members(saved, view['protected'])
        write_record(legacy_state_path(directory, item), saved)
        legacy.terminate(saved, view['protected'])
        legacy.clean_socket(item, saved)
        saved['stopped_at'] = time.time()
        write_record(legacy_state_path(directory, item), saved)
        message(item['name'] + ': stopped verified project legacy PID tree (never its shared process group)')
        return
    path=directory/(item['name']+'.json');record=read_record(path)
    if not record or not (owned(record) or safe_group(record)):
        if target and target['mode'] == 'stale-socket' and target.get('record', {}).get('kind') == 'verified-project':
            legacy.clean_socket(item, target['record'])
        message(item['name']+': no matching live project process; untouched');return
    view = legacy.listener_view(PROTECTED_PORTS)
    if {row['pid'] for row in group_members(record)} & view['protected']:
        raise StackError(item['name'] + ': group now overlaps a protected service')
    terminate(record)
    record['stopped_at']=time.time();write_record(path,record)
    clean_owned_socket(item,record)
    message(item['name']+': stopped owned process group')


def qwen_check(config, *, inference=False):
    url=os.environ.get('QWEN35_HEALTH_URL',config['external_qwen']['health_url'])
    try:
        with urllib.request.urlopen(url,timeout=5) as response:
            if not 200<=response.status<300:raise StackError('Qwen gateway HTTP failure')
    except OSError as exc:raise StackError('External Qwen gateway unavailable; not managed by this script ('+type(exc).__name__+')') from exc
    message('Qwen: gateway reachable; downstream inference UNVERIFIED')
    if inference:
        payload={'model':os.environ.get('QWEN35_MODEL',config['external_qwen']['model']),
            'messages':[{'role':'user','content':'Reply exactly ok'}],'temperature':0,'max_tokens':8}
        headers={'Content-Type':'application/json'}
        key=os.environ.get('QWEN35_API_KEY') or os.environ.get('COMPLIANCE_LOCAL_COMPLIANCE_API_KEY')
        if key:headers['Authorization']='Bearer '+key
        request=urllib.request.Request(config['external_qwen']['chat_url'],json.dumps(payload).encode(),headers)
        try:
            with urllib.request.urlopen(request,timeout=60) as response:body=json.load(response)
            if not body.get('choices',[{}])[0].get('message',{}).get('content'):raise ValueError('empty completion')
        except (OSError,ValueError,IndexError) as exc:raise StackError('Explicit Qwen inference probe failed ('+type(exc).__name__+'); check upstream/auth') from exc
        message('Qwen: explicit tiny inference succeeded (not visual/redaction acceptance)')


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',default='plan',choices=ACTIONS)
    p.add_argument('--profile',default='all',choices=('all','text','audio','picture','video','ocr','sam3','finebox'))
    p.add_argument('--runtime-root',default=os.environ.get('RUNTIME_ROOT') or os.environ.get('PROJECT'))
    p.add_argument('--code-root',default=os.environ.get('CODE_ROOT'))
    p.add_argument('--config',default=str(Path(__file__).with_name('compliance_stack_config.json')))
    p.add_argument('--state-dir',default=os.environ.get('COMPLIANCE_STACK_STATE_DIR'))
    p.add_argument('--timeout',type=float,default=900.,help='per-service readiness timeout, seconds')
    p.add_argument('--reuse-existing',action='store_true',help='compatibility flag; verified project instances are reused automatically')
    p.add_argument('--with-dependencies',action='store_true',help='compatibility flag; all/video stop and restart already include the whole stack')
    p.add_argument('--operation',choices=('start','stop','restart'),help='with plan: read-only PID/ownership plan for this operation')
    p.add_argument('--probe-qwen',action='store_true',help='explicit opt-in: sends one tiny inference (not default)')
    p.add_argument('--service',help='select a service for logs')
    p.add_argument('--gpu',action='append',default=[],metavar='SERVICE=INDEX',
                   help='physical GPU override; repeat per service (guard-vllm, ocr-vllm, ocr-api, sam3, picture, asr); all=INDEX sets a fallback, explicit services win')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    home=Path(__file__).resolve().parents[1]
    runtime=Path(args.runtime_root or home).resolve();code=Path(args.code_root or home).resolve()
    directory=Path(args.state_dir or runtime/'tmp/compliance-stack-v2').resolve()
    config=load_config(args.config,runtime,code)
    config=select_gpus(config,args.gpu,config['profiles'][args.profile])
    specs=[specification(n,config,runtime,code) for n in config['profiles'][args.profile]]
    if args.operation and args.action != 'plan':
        raise StackError('--operation is only valid with plan')
    if args.action=='plan':
        plan = {'runtime_root':str(runtime),'code_root':str(code),'state_dir':str(directory),
          'code_revision':source_revision(code),'external_unmanaged_ports':sorted(PROTECTED_PORTS),
          'qwen_inference_default':'not_performed', 'full_stack_default':args.profile in ('all','video'),
          'gpu_assignments':{item['name']:item['gpu'] for item in specs if item.get('gpu') is not None},
          'services':[{**i,'environment':safe_environment(i['environment'])} for i in specs]}
        if args.operation:
            selected = stop_scope(specs, args) if args.operation == 'stop' else specs
            targets = inspect_targets(selected, directory)
            plan['operation'] = args.operation
            plan['stop_order'] = [item['name'] for item in stop_scope(specs, args)] if args.operation != 'start' else []
            plan['start_order'] = [item['name'] for item in specs] if args.operation != 'stop' else []
            plan['targets'] = {name:target_summary(t) for name,t in targets.items()}
            plan['pending_tasks'] = pending_tasks(config) if args.operation != 'start' else []
            plan['no_lifecycle_actions_performed'] = True
        message(json.dumps(plan,indent=2));return 0
    if args.action=='check':
        check_files(specs,code,runtime);message('Local files/configs checked. No model imports, startup, network, or inference performed.');return 0
    if args.action=='status':
        targets = inspect_targets(specs, directory)
        for item in specs:
            ok,detail=http_probe(item)
            target = targets[item['name']]
            message(item['name']+': '+target['mode']+' GPU='+str(target.get('gpu') if item.get('gpu') is not None else 'CPU')
                    +' health='+str(ok)+' '+detail+'; inference/accuracy unverified')
        return 0
    if args.action=='logs':
        for item in specs:
            if args.service and args.service!=item['name']:continue
            record=read_record(directory/(item['name']+'.json'))
            message(item['name']+': '+str(record.get('log') if record else 'no managed log'))
        return 0
    if args.timeout<=0:raise StackError('--timeout must be positive')
    if args.action in ('start','restart'):
        check_gpu_devices(specs)
        check_files(specs,code,runtime)
        if args.profile not in ('ocr','sam3','finebox'):
            try:
                qwen_check(config,inference=args.probe_qwen)
            except StackError:
                if args.probe_qwen:
                    raise
                message('WARNING: external Qwen gateway unavailable; excluded from lifecycle. Own-stack startup continues; dependent business inference is unavailable/unverified.')
    with state_lock(directory):
        selected = stop_scope(specs, args) if args.action == 'stop' else specs
        targets = endpoint_preflight(selected,directory)
        if args.action == 'start':
            require_gpu_match(specs, targets)
        needs_pidfd = any(target['mode'] in ('verified-project', 'legacy-orphans', 'managed-tree') for target in targets.values())
        if args.action in ('start', 'restart'):
            needs_pidfd = needs_pidfd or any(item.get('kind') in ('guard', 'ocr-vllm') or item['name'] == 'asr' for item in specs)
        if needs_pidfd:
            legacy.check_pidfd_support()
        if args.action in ('stop','restart'):
            ensure_idle(config)
            for item in stop_scope(specs, args):
                stop_one(item,directory,targets[item['name']])
        if args.action in ('start','restart'):
            targets = endpoint_preflight(specs,directory)
            require_gpu_match(specs, targets)
            for item in specs:
                start_one(item,directory,code,timeout=args.timeout,target=targets[item['name']])
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (StackError, legacy.LegacyError) as exc:
        print('ERROR: '+str(exc),file=sys.stderr);raise SystemExit(1)
    except KeyboardInterrupt:
        print('Interrupted; only this launcher owns its recorded child groups. See status/logs.',file=sys.stderr);raise SystemExit(130)
