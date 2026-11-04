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


class StackError(RuntimeError):
    pass


def message(text):
    print(text, flush=True)


def expand(value, runtime, code):
    return str(value).replace('${RUNTIME_ROOT}', str(runtime)).replace('${CODE_ROOT}', str(code))


def safe_environment(env):
    return {k: ('<redacted>' if re.search(r'key|secret|password|authorization|credential', k, re.I)
                     or ('TOKEN' in k.upper() and 'TOKENS' not in k.upper()) or ('://' in v and ('@' in v or '?' in v)) else v) for k, v in env.items()}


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
        if item.get('gpu') not in (None, '2', '3'):
            raise StackError('Unexpected physical GPU in config')
    if data['services']['sam3'].get('gpu') != '2' or any(
            v.get('gpu') not in (None,'3') for k,v in data['services'].items() if k != 'sam3'):
        raise StackError('Required GPU mapping: SAM3=physical GPU2; other GPU services=GPU3')
    data['global_env'] = {k: expand(os.environ.get(k, v), runtime, code) for k,v in data['global_env'].items()}
    return data


def specification(name, config, runtime, code):
    item = deepcopy(config['services'][name])
    binary = runtime / item['venv'] / 'bin'
    env = {**config['global_env'], **item['env'], 'CUDA_VISIBLE_DEVICES':item.get('gpu','')}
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
            '--dtype','auto','--max-model-len','1536','--max-num-seqs','1',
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
                'pgid':int(fields[2]),'session':int(fields[3]),'instance':env.get('COMPLIANCE_STACK_INSTANCE')}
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


def endpoint_preflight(specs,directory,reuse):
    for item in specs:
        record=read_record(directory/(item['name']+'.json'))
        if owned(record):continue
        # A recorded stale socket may only be removed by a subsequent owned lifecycle operation.
        known_stale=owned_stale_socket(item,record)
        if endpoint_busy(item) and not reuse and not known_stale:
            raise StackError(item['name']+': unmanaged endpoint occupied; no service has been started/stopped. Schedule a cutover or explicitly --reuse-existing.')


def start_one(item, directory, code, *, timeout, reuse):
    state=directory/(item['name']+'.json');old=read_record(state)
    signature=fingerprint(item,code)
    if old and owned(old):
        if old.get('code_root')!=str(code) or old.get('launch_fingerprint')!=signature:
            raise StackError(item['name']+' code/config changed; schedule explicit restart (with dependencies when needed)')
        wait_ready(item,old,timeout);message(item['name']+': already managed and ready');return
    if old:clean_owned_socket(item,old)
    if endpoint_busy(item):
        if not reuse:raise StackError(item['name']+': unowned endpoint occupied; no adoption/kill. Use status and plan a cutover (or explicit --reuse-existing).')
        if not http_probe(item,item.get('ready'))[0]:raise StackError(item['name']+': existing endpoint is not ready')
        if item['name']=='sam3' and not http_probe(item,'/openapi.json')[0]:raise StackError('Existing SAM3 lacks box-detect; cannot run current visual flow')
        message(item['name']+': reused external/unmanaged endpoint; serving CODE_ROOT NOT VERIFIED; will never stop it')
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
    except BaseException:
        if owned(record) or safe_group(record):terminate(record)
        process.poll()
        raise
    if item.get('socket'):
        stat=Path(item['socket']).stat();record['socket_identity']=[stat.st_dev,stat.st_ino,stat.st_uid]
        write_record(state,record)
    message(item['name']+': ready (endpoint checks, not accuracy/redaction acceptance)')


def stop_one(item, directory):
    path=directory/(item['name']+'.json');record=read_record(path)
    if not record or not (owned(record) or safe_group(record)):
        message(item['name']+': no matching managed process; untouched');return
    terminate(record)
    record['stopped_at']=time.time();write_record(path,record)
    clean_owned_socket(item,record)
    # Never unlink data, histories, unowned sockets, or legacy PID files.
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
    p.add_argument('--reuse-existing',action='store_true',help='explicitly reuse healthy unmanaged endpoints; never adopt/stop them')
    p.add_argument('--with-dependencies',action='store_true',help='stop/restart also owned model/dependency groups')
    p.add_argument('--probe-qwen',action='store_true',help='explicit opt-in: sends one tiny inference (not default)')
    p.add_argument('--service',help='select a service for logs')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    home=Path(__file__).resolve().parents[1]
    runtime=Path(args.runtime_root or home).resolve();code=Path(args.code_root or home).resolve()
    directory=Path(args.state_dir or runtime/'tmp/compliance-stack-v2').resolve()
    config=load_config(args.config,runtime,code)
    specs=[specification(n,config,runtime,code) for n in config['profiles'][args.profile]]
    if args.action=='plan':
        message(json.dumps({'runtime_root':str(runtime),'code_root':str(code),'state_dir':str(directory),
          'code_revision':source_revision(code),'external_unmanaged_ports':sorted(PROTECTED_PORTS),'qwen_inference_default':'not_performed',
          'services':[{**i,'environment':safe_environment(i['environment'])} for i in specs]},indent=2));return 0
    if args.action=='check':
        check_files(specs,code,runtime);message('Local files/configs checked. No model imports, startup, network, or inference performed.');return 0
    if args.action=='status':
        for item in specs:
            record=read_record(directory/(item['name']+'.json'))
            ok,detail=http_probe(item)
            ownership='managed' if owned(record) else 'unmanaged/absent'
            message(item['name']+': '+ownership+' health='+str(ok)+' '+detail+'; inference/accuracy unverified')
        return 0
    if args.action=='logs':
        for item in specs:
            if args.service and args.service!=item['name']:continue
            record=read_record(directory/(item['name']+'.json'))
            message(item['name']+': '+str(record.get('log') if record else 'no managed log'))
        return 0
    if args.timeout<=0:raise StackError('--timeout must be positive')
    if args.action in ('start','restart'):
        check_files(specs,code,runtime)
        if args.profile not in ('ocr','sam3','finebox'):qwen_check(config,inference=args.probe_qwen)
    with state_lock(directory):
        if args.action in ('start','restart'):endpoint_preflight(specs,directory,args.reuse_existing)
        if args.action in ('stop','restart'):
            for item in reversed(specs):
                if args.with_dependencies or args.profile in ('sam3','ocr','finebox') or item['role']=='application':stop_one(item,directory)
        if args.action in ('start','restart'):
            for item in specs:start_one(item,directory,code,timeout=args.timeout,reuse=args.reuse_existing)
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except StackError as exc:
        print('ERROR: '+str(exc),file=sys.stderr);raise SystemExit(1)
    except KeyboardInterrupt:
        print('Interrupted; only this launcher owns its recorded child groups. See status/logs.',file=sys.stderr);raise SystemExit(130)
