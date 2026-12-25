"""Only mocked processes or this test's tiny CPU workers; never production signals."""
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('full_stack', ROOT/'scripts/compliance_stack.py')
stack = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stack)
legacy = stack.legacy
REAL_LISTENERS = legacy.listener_view
REAL_TABLE = legacy.process_table
REAL_GPU_CHECK = stack.check_gpu_devices


@pytest.fixture(autouse=True)
def isolate_inventory(monkeypatch):
    monkeypatch.setattr(stack, 'check_gpu_devices', lambda specs: None)
    monkeypatch.setattr(legacy, 'listener_view', lambda ports: {'tcp': {}, 'unix': {}, 'protected': set()})
    monkeypatch.setattr(legacy, 'process_table', lambda: {})


@pytest.fixture
def config(tmp_path):
    return stack.load_config(ROOT/'scripts/compliance_stack_config.json', tmp_path, ROOT)


def fake_root(item, pid=101):
    argv = [str(Path(item['cwd'])/item['venv']/'bin/python'), '-m', 'uvicorn',
            item['module'], '--host', '127.0.0.1', '--port', str(item['port'])]
    return {'pid': pid, 'uid': os.getuid(), 'start_ticks': '17', 'ppid': 1,
            'cwd': item['cwd'], 'exe': str((Path(item['cwd'])/item['venv']/'bin/python').resolve()),
            'argv': argv, 'argv_sha256': 'digest', 'gpu': item.get('gpu')}


@pytest.mark.parametrize('delta', [
    {'uid': -1}, {'cwd': '/not/this/project'}, {'exe': '/foreign/python'},
    {'argv': ['python', '-m', 'uvicorn', 'other.app:app', '--port', '19012']},
    {'argv': ['python', '-m', 'uvicorn', 'other.app:app', '--port', '19012', '--log-config', 'picture.api.app:app']},
    {'argv': ['python', '-m', 'uvicorn', 'picture.api.app:app', '--port', '23000']},
    {'gpu': '2'},
])
def test_a_shared_uid_or_port_is_not_legacy_shutdown_authority(config,tmp_path,delta):
    item=stack.specification('picture',config,tmp_path,ROOT)
    root={**fake_root(item),**delta}
    with pytest.raises(legacy.LegacyError):legacy.verify_root(item,root)


def test_verified_same_project_module_is_accepted(config,tmp_path):
    item=stack.specification('picture',config,tmp_path,ROOT)
    legacy.verify_root(item,fake_root(item))


def test_ambiguous_endpoint_and_protected_descendant_are_refused(config,tmp_path,monkeypatch):
    item=stack.specification('picture',config,tmp_path,ROOT);root=fake_root(item)
    monkeypatch.setattr(legacy,'details',lambda pid:root)
    view={'tcp': {19012:{101,102}},'unix':{},'protected':set()}
    with pytest.raises(legacy.LegacyError,match='ambiguous'):legacy.snapshot(item,view,{})
    view['tcp'][19012]={101};view['protected']={101}
    with pytest.raises(legacy.LegacyError,match='protected'):legacy.snapshot(item,view,{})


def test_listener_parser_tracks_protected_ports_and_exact_uds_paths(monkeypatch):
    tcp='LISTEN 0 8 127.0.0.1:8218 0.0.0.0:* users:(("python",pid=31,fd=4))\nLISTEN 0 8 [::1]:8200 *:* users:(("python",pid=99,fd=4))\n'
    unix='u_str LISTEN 0 8 /tmp/worker.sock 123 * 0 users:(("python",pid=32,fd=4))\n'
    monkeypatch.setattr(legacy.subprocess,'check_output',lambda argv,**kw:unix if '-lxnp' in argv else tcp)
    view=REAL_LISTENERS(stack.PROTECTED_PORTS)
    assert view['tcp'][8218]=={31} and view['protected']=={99}
    assert view['unix']['/tmp/worker.sock']=={32}
    assert '/tmp/worker.sock-extra' not in view['unix']


def test_identity_inventory_never_signals_or_connects(config,tmp_path,monkeypatch):
    item=stack.specification('picture',config,tmp_path,ROOT);root=fake_root(item)
    monkeypatch.setattr(legacy,'details',lambda pid:root)
    monkeypatch.setattr(legacy,'process_table',lambda:{101:{'uid':os.getuid(),'ppid':1}})
    monkeypatch.setattr(legacy,'listener_view',lambda p:{'tcp':{19012:{101}},'unix':{},'protected':set()})
    monkeypatch.setattr(legacy.os,'kill',lambda *a:pytest.fail('inventory signalled'))
    monkeypatch.setattr(legacy.os,'killpg',lambda *a:pytest.fail('inventory signalled group'))
    monkeypatch.setattr(stack,'http_probe',lambda *a,**k:pytest.fail('inventory probed model'))
    result=stack.inspect_targets([item],tmp_path)
    assert result['picture']['mode']=='verified-project'
    assert not list(tmp_path.glob('*.json'))


def test_unknown_occupied_endpoint_prevents_the_entire_restart_before_any_stop(config,tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(stack,'check_files',lambda *a:None)
    monkeypatch.setattr(stack,'qwen_check',lambda *a,**kw:None)
    monkeypatch.setattr(legacy,'listener_view',lambda p:{'tcp':{19003:set()},'unix':{},'protected':set()})
    monkeypatch.setattr(stack,'stop_one',lambda *a:calls.append('stop'))
    monkeypatch.setattr(stack,'start_one',lambda *a,**kw:calls.append('start'))
    with pytest.raises(stack.StackError,match='unknown'):
        stack.main(['restart','--runtime-root',str(tmp_path)])
    assert calls==[]


@pytest.mark.parametrize('action', ['stop','restart'])
def test_normal_full_stack_lifecycle_includes_all_thirteen_components_without_flags(config,tmp_path,monkeypatch,action):
    calls=[]
    monkeypatch.setattr(stack,'check_files',lambda *a:None)
    monkeypatch.setattr(stack,'qwen_check',lambda *a,**kw:None)
    monkeypatch.setattr(stack,'stop_one',lambda i,*a:calls.append(('stop',i['name'])))
    monkeypatch.setattr(stack,'start_one',lambda i,*a,**kw:calls.append(('start',i['name'])))
    assert stack.main([action,'--runtime-root',str(tmp_path)])==0
    names=config['profiles']['all'];assert len(names)==13
    expected=[n for n in reversed(names) if config['services'][n]['role']=='application'] + [n for n in reversed(names) if config['services'][n]['role']!='application']
    assert [n for a,n in calls if a=='stop']==expected
    assert expected[:4]==['video','audio','picture','text']
    assert [n for a,n in calls if a=='start']==(names if action=='restart' else [])
    assert not {s.get('port') for s in config['services'].values()} & stack.PROTECTED_PORTS


def test_busy_task_queue_blocks_full_stop_before_any_signal(config,tmp_path,monkeypatch):
    path=Path(config['global_env']['COMPLIANCE_TASK_DB']);path.parent.mkdir(parents=True)
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE runtime_tasks(namespace TEXT,state TEXT)')
        db.execute("INSERT INTO runtime_tasks VALUES ('picture','running')")
    monkeypatch.setattr(stack,'stop_one',lambda *a:pytest.fail('busy task interrupted'))
    with pytest.raises(stack.StackError,match='queued/running'):
        stack.main(['stop','--runtime-root',str(tmp_path)])


def test_plan_operation_is_read_only_and_never_creates_state(config,tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(stack,'source_revision',lambda *a:'revision')
    monkeypatch.setattr(stack,'http_probe',lambda *a,**kw:pytest.fail('plan probed endpoint'))
    monkeypatch.setattr(stack,'state_lock',lambda *a:pytest.fail('plan wrote state'))
    monkeypatch.setattr(stack,'stop_one',lambda *a:pytest.fail('plan stopped service'))
    monkeypatch.setattr(stack,'start_one',lambda *a,**kw:pytest.fail('plan started service'))
    stack.main(['plan','--operation','restart','--runtime-root',str(tmp_path)])
    plan=json.loads(capsys.readouterr().out)
    assert len(plan['targets'])==13 and plan['no_lifecycle_actions_performed']
    assert not (tmp_path/'tmp/compliance-stack-v2').exists()


def test_external_qwen_does_not_block_own_stack_start_unless_inference_probe_is_explicit(config,tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(stack,'check_files',lambda *a:None)
    def missing(*a,**kw):raise stack.StackError('external unavailable')
    monkeypatch.setattr(stack,'qwen_check',missing)
    monkeypatch.setattr(stack,'start_one',lambda i,*a,**kw:calls.append(i['name']))
    stack.main(['start','--runtime-root',str(tmp_path)])
    assert calls==config['profiles']['all']
    calls.clear()
    with pytest.raises(stack.StackError):
        stack.main(['start','--runtime-root',str(tmp_path),'--probe-qwen'])
    assert not calls


def test_pid_reuse_never_authorizes_legacy_signal(monkeypatch):
    saved={'root':{'pid':123},'members':[{'pid':123,'uid':os.getuid(),'start_ticks':'old'}]}
    monkeypatch.setattr(legacy,'details',lambda pid:{'pid':pid,'uid':os.getuid(),'start_ticks':'new'})
    monkeypatch.setattr(legacy,'basic_identity',lambda pid:{'pid':pid,'uid':os.getuid(),'start_ticks':'new'})
    monkeypatch.setattr(legacy,'pidfd_send',lambda *a:pytest.fail('reused PID signalled'))
    legacy.terminate(saved,set(),timeout=.01)


def test_unknown_or_replaced_socket_is_not_removed(tmp_path):
    p=tmp_path/'worker.sock'
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:sock.bind(str(p))
    info=p.stat();saved={'members':[],'socket_identity':[info.st_dev,info.st_ino,info.st_uid]}
    p.unlink();p.write_text('historical user file')
    legacy.clean_socket({'socket':str(p)},saved)
    assert p.read_text()=='historical user file'


def test_recorded_inactive_legacy_socket_can_be_cleaned(tmp_path):
    p=tmp_path/'worker.sock'
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:sock.bind(str(p))
    info=p.stat();saved={'members':[],'socket_identity':[info.st_dev,info.st_ino,info.st_uid]}
    legacy.clean_socket({'socket':str(p)},saved)
    assert not p.exists()


def test_exact_pidfd_legacy_shutdown_leaves_a_same_group_sibling_alive(tmp_path,monkeypatch):
    if sys.platform!='linux':pytest.skip('Linux pidfd required')
    package=tmp_path/'uvicorn';package.mkdir();(package/'__init__.py').write_text('')
    (package/'__main__.py').write_text('''import json,os,pathlib,socket,subprocess,sys,time
port=int(sys.argv[sys.argv.index('--port')+1])
child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])
s=socket.socket();s.bind(('127.0.0.1',port));s.listen()
pathlib.Path('worker-ready.json').write_text(json.dumps({'child':child.pid}))
time.sleep(60)
''')
    with socket.socket() as reserve:
        reserve.bind(('127.0.0.1',0));port=reserve.getsockname()[1]
    item={'name':'test-legacy','cwd':str(tmp_path),'venv':'.','module':'stub.app:app',
          'port':port,'command':[str(tmp_path/'bin/python'),'-m','uvicorn','--app-dir',str(tmp_path),'stub.app:app']}
    (tmp_path/'bin').mkdir();(tmp_path/'bin/python').symlink_to(sys.executable)
    root=subprocess.Popen([sys.executable,'-m','uvicorn','stub.app:app','--port',str(port)],cwd=tmp_path,
                          env={**os.environ,'PYTHONPATH':str(tmp_path)},stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    sibling=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])
    child=None
    try:
        deadline=time.monotonic()+10
        while not (tmp_path/'worker-ready.json').exists() and root.poll() is None and time.monotonic()<deadline:time.sleep(.05)
        assert (tmp_path/'worker-ready.json').exists()
        child=json.loads((tmp_path/'worker-ready.json').read_text())['child']
        saved=legacy.snapshot(item,REAL_LISTENERS(stack.PROTECTED_PORTS),REAL_TABLE())
        assert {r['pid'] for r in saved['members']}=={root.pid,child}
        assert os.getpgid(root.pid)==os.getpgid(sibling.pid)
        monkeypatch.setattr(legacy.os,'killpg',lambda *a:pytest.fail('legacy shutdown killed a shared group'))
        legacy.terminate(saved,set(),timeout=3.)
        root.wait(timeout=5)
        assert sibling.poll() is None
        assert not legacy.surviving_members(saved)
    finally:
        if root.poll() is None:root.terminate()
        root.wait(timeout=5)
        sibling.terminate();sibling.wait(timeout=5)
        if child and legacy.details(child):
            os.kill(child,signal.SIGTERM)


@pytest.mark.parametrize('script,profile',[('start_compliance_stack.sh','all'),('start_video_compliance_stack.sh','video')])
def test_no_argument_whole_stack_wrapper_defaults_to_start_without_touching_services(tmp_path,script,profile):
    recorder=tmp_path/'fake-python'
    recorder.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    recorder.chmod(0o700)
    result=subprocess.run(['bash',str(ROOT/'scripts'/script)],env={**os.environ,'STACK_PYTHON':str(recorder)},capture_output=True,text=True,check=True)
    args=result.stdout.splitlines()
    assert args[1:]==['start','--profile',profile]


def test_unreadable_live_descendant_blocks_legacy_stop_before_any_signal(config,tmp_path,monkeypatch):
    item=stack.specification('picture',config,tmp_path,ROOT);root=fake_root(item)
    monkeypatch.setattr(legacy,'details',lambda pid:root if pid==101 else None)
    monkeypatch.setattr(legacy,'basic_identity',lambda pid:{'pid':pid,'uid':os.getuid(),'start_ticks':'live'})
    view={'tcp':{19012:{101}},'unix':{},'protected':set()}
    table={102:{'ppid':101,'uid':os.getuid()}}
    with pytest.raises(legacy.LegacyError,match='cannot inspect a live descendant'):
        legacy.snapshot(item,view,table)


def test_unreadable_same_lifetime_is_not_misreported_as_stopped(monkeypatch):
    saved={'members':[{'pid':101,'uid':os.getuid(),'start_ticks':'live'}]}
    monkeypatch.setattr(legacy,'basic_identity',lambda pid:{'pid':pid,'uid':os.getuid(),'start_ticks':'live'})
    monkeypatch.setattr(legacy,'details',lambda pid:None)
    with pytest.raises(legacy.LegacyError,match='changed identity'):
        legacy.surviving_members(saved)


def test_even_managed_group_cannot_overlap_protected_endpoint(config,tmp_path,monkeypatch):
    item=stack.specification('picture',config,tmp_path,ROOT)
    (tmp_path/'picture.json').write_text(json.dumps({'pid':101,'uid':os.getuid()}))
    monkeypatch.setattr(stack,'owned',lambda r:bool(r))
    monkeypatch.setattr(stack,'group_members',lambda r:[{'pid':101}])
    monkeypatch.setattr(legacy,'listener_view',lambda p:{'tcp':{},'unix':{},'protected':{101}})
    with pytest.raises(stack.StackError,match='protected'):
        stack.inspect_targets([item],tmp_path)


def test_pidfd_fallback_uses_local_headers_when_python_wrappers_are_missing(monkeypatch):
    if sys.platform!='linux':pytest.skip('Linux pidfd required')
    monkeypatch.delattr(legacy.os,'pidfd_open',raising=False)
    monkeypatch.delattr(legacy.signal,'pidfd_send_signal',raising=False)
    legacy.check_pidfd_support()


def test_pidfd_backend_failure_precedes_every_stop(config,tmp_path,monkeypatch):
    targets={n:{'mode':'verified-project','record':{}} for n in config['profiles']['all']}
    monkeypatch.setattr(stack,'endpoint_preflight',lambda *a:targets)
    monkeypatch.setattr(stack,'stop_one',lambda *a:pytest.fail('stopped a service before checking pidfd'))
    def unsupported():raise legacy.LegacyError('kernel unsupported')
    monkeypatch.setattr(legacy,'check_pidfd_support',unsupported)
    with pytest.raises(legacy.LegacyError,match='unsupported'):
        stack.main(['stop','--runtime-root',str(tmp_path)])


def test_new_model_descendants_are_refreshed_before_the_first_signal(config,tmp_path,monkeypatch):
    item=stack.specification('picture',config,tmp_path,ROOT);root=fake_root(item)
    child={**root,'pid':102,'ppid':101,'start_ticks':'child','argv_sha256':'child-digest'}
    lookup={101:root,102:child}
    monkeypatch.setattr(legacy,'details',lambda pid:lookup.get(pid))
    monkeypatch.setattr(legacy,'basic_identity',lambda pid:lookup.get(pid))
    monkeypatch.setattr(legacy,'process_table',lambda:{101:{'ppid':1},102:{'ppid':101},999:{'ppid':1}})
    saved={'root':legacy.proof(root),'members':[legacy.proof(root)]}
    refreshed=legacy.refresh_members(saved,set())
    assert [row['pid'] for row in refreshed['members']]==[101,102]
    with pytest.raises(legacy.LegacyError,match='protected'):
        legacy.refresh_members(saved,{102})


def test_managed_vllm_child_without_visible_nonce_uses_an_exact_pid_tree(config,tmp_path,monkeypatch):
    item=stack.specification('picture',config,tmp_path,ROOT)
    (tmp_path/'picture.json').write_text(json.dumps({'pid':101,'uid':os.getuid()}))
    monkeypatch.setattr(stack,'owned',lambda r:bool(r))
    monkeypatch.setattr(stack,'safe_group',lambda r:False)
    monkeypatch.setattr(legacy,'details',lambda pid:fake_root(item,pid))
    monkeypatch.setattr(stack,'group_members',lambda r:[{'pid':101},{'pid':102}])
    saved={'root':{'pid':101},'members':[{'pid':101},{'pid':102}],'source_root':str(tmp_path)}
    monkeypatch.setattr(legacy,'snapshot_root',lambda *a:dict(saved))
    result=stack.inspect_targets([item],tmp_path)
    assert result['picture']['mode']=='managed-tree'
    assert result['picture']['record']['launched_by_controller']


def test_unverifiable_managed_orphans_are_not_assumed_absent(config,tmp_path,monkeypatch):
    item=stack.specification('picture',config,tmp_path,ROOT)
    (tmp_path/'picture.json').write_text(json.dumps({'pid':101,'uid':os.getuid()}))
    monkeypatch.setattr(stack,'owned',lambda r:False)
    monkeypatch.setattr(stack,'safe_group',lambda r:False)
    monkeypatch.setattr(stack,'group_members',lambda r:[{'pid':102}])
    with pytest.raises(stack.StackError,match='unverified orphan'):
        stack.inspect_targets([item],tmp_path)


def test_managed_tree_stop_never_uses_the_shared_group(config,tmp_path,monkeypatch):
    item=stack.specification('picture',config,tmp_path,ROOT)
    saved={'kind':'verified-project','identity_key':legacy.identity_key(item),'root':{'pid':101},'members':[]}
    monkeypatch.setattr(legacy,'refresh_members',lambda saved,p:saved)
    monkeypatch.setattr(legacy,'clean_socket',lambda *a:None)
    calls=[]
    monkeypatch.setattr(legacy,'terminate',lambda saved,p:calls.append('exact-tree'))
    monkeypatch.setattr(stack,'terminate',lambda *a:pytest.fail('unmarked workers signalled via group'))
    stack.stop_one(item,tmp_path,{'mode':'managed-tree','record':saved})
    assert calls==['exact-tree']


def test_authorized_pidfd_shutdown_tolerates_cleanup_reexec(tmp_path):
    ready=tmp_path/'cleanup-ready'
    code="""import os,pathlib,signal,sys,time
signal.signal(signal.SIGTERM,lambda *a:os.execv(sys.executable,[sys.executable,'-c','import time;time.sleep(.3)']))
pathlib.Path(sys.argv[1]).write_text('ready')
time.sleep(60)
"""
    proc=subprocess.Popen([sys.executable,'-c',code,str(ready)],cwd=tmp_path)
    try:
        deadline=time.monotonic()+5
        while not ready.exists() and proc.poll() is None and time.monotonic()<deadline:time.sleep(.01)
        assert ready.exists()
        root=legacy.proof(legacy.details(proc.pid));saved={'root':root,'members':[root]}
        legacy.terminate(saved,set(),timeout=3.)
        assert proc.wait(timeout=3)==0
    finally:
        if proc.poll() is None:proc.terminate()
        proc.wait(timeout=5)


def test_held_pidfd_still_refuses_a_uid_change_after_term(monkeypatch):
    root={'pid':123,'uid':os.getuid(),'start_ticks':'same','cwd':'/project','exe':'/python','argv_sha256':'old'}
    changed=[];signals=[]
    monkeypatch.setattr(legacy,'details',lambda pid:dict(root))
    monkeypatch.setattr(legacy,'basic_identity',lambda pid:{**root,'uid':-1 if changed else os.getuid()})
    monkeypatch.setattr(legacy,'pidfd_open',lambda pid:os.open('/dev/null',os.O_RDONLY))
    def send(fd,sig):signals.append(sig);changed.append(True)
    monkeypatch.setattr(legacy,'pidfd_send',send)
    with pytest.raises(legacy.LegacyError,match='changed UID'):
        legacy.terminate({'root':root,'members':[root]},set(),timeout=.1)
    assert signals==[signal.SIGTERM]


GPU_SERVICES = ('guard-vllm', 'ocr-vllm', 'ocr-api', 'sam3', 'picture', 'asr')


def gpu_config(config, *overrides, profile='all'):
    return stack.select_gpus(config, list(overrides), config['profiles'][profile])


def test_default_gpu_selection_fits_kw_inventory_and_keeps_cpu_services(config, tmp_path):
    selected = gpu_config(config)
    assert {name: s['gpu'] for name, s in selected['services'].items() if s.get('gpu') is not None} == {
        name: '2' if name == 'sam3' else '1' for name in GPU_SERVICES}
    assert selected == config
    for name in config['profiles']['all']:
        spec = stack.specification(name, selected, tmp_path, ROOT)
        assert spec['environment']['CUDA_VISIBLE_DEVICES'] == selected['services'][name].get('gpu', '')


@pytest.mark.parametrize('name', GPU_SERVICES)
def test_every_gpu_service_can_select_any_nonnegative_index(config, tmp_path, name):
    selected = gpu_config(config, name + '=5')
    spec = stack.specification(name, selected, tmp_path, ROOT)
    assert spec['gpu'] == spec['environment']['CUDA_VISIBLE_DEVICES'] == '5'
    assert config['services'][name]['gpu'] != '5'  # no permanent mutation
    for other in GPU_SERVICES:
        if other != name:
            assert selected['services'][other]['gpu'] == config['services'][other]['gpu']


@pytest.mark.parametrize('overrides', [('all=1', 'sam3=0'), ('sam3=0', 'all=1')])
def test_all_gpu_fallback_preserves_explicit_overrides_in_any_order(config, overrides):
    selected = gpu_config(config, *overrides)
    assert all(selected['services'][name]['gpu'] == ('0' if name == 'sam3' else '1') for name in GPU_SERVICES)
    assert all(selected['services'][name].get('gpu') is None for name in ('pii', 'finebox', 'video', 'audio', 'text', 'guard-api', 'video-adapter'))


def test_all_six_gpu_services_have_independent_overrides(config):
    selected = gpu_config(config, *(f'{name}={i}' for i, name in enumerate(GPU_SERVICES)))
    assert [selected['services'][name]['gpu'] for name in GPU_SERVICES] == [str(i) for i in range(6)]


@pytest.mark.parametrize('override', [
    'sam3', 'sam3=', '=1', 'sam3=-1', 'sam3=cpu', 'sam3=cuda:0', 'sam3=0,1',
    'sam3=1.0', 'sam3=1=2', 'unknown=0', 'pii=0', 'finebox=0', 'guard-api=0',
    'video-adapter=0', '8200=0', '23000=0', '8081=0', '8300=0',
])
def test_invalid_gpu_overrides_fail_before_any_lifecycle_or_qwen(config, tmp_path, monkeypatch, override):
    def forbidden(*a, **kw): pytest.fail('invalid GPU selection reached lifecycle/network')
    for name in ('state_lock', 'check_files', 'check_gpu_devices', 'qwen_check', 'start_one', 'stop_one'):
        monkeypatch.setattr(stack, name, forbidden)
    with pytest.raises(stack.StackError):
        stack.main(['restart', '--runtime-root', str(tmp_path), '--gpu', override])
    assert not (tmp_path/'tmp/compliance-stack-v2').exists()


@pytest.mark.parametrize('overrides', [('sam3=1', 'sam3=2'), ('all=0', 'all=1')])
def test_duplicate_gpu_targets_are_rejected(config, overrides):
    with pytest.raises(stack.StackError, match='Duplicate'):
        gpu_config(config, *overrides)


def test_gpu_overrides_cannot_silently_target_another_profile(config):
    with pytest.raises(stack.StackError, match='in this profile'):
        gpu_config(config, 'asr=1', profile='picture')
    with pytest.raises(stack.StackError, match='no GPU'):
        gpu_config(config, 'all=1', profile='finebox')


def test_gpu_aliases_and_logical_devices_stay_consistent(config, tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '99')
    monkeypatch.setenv('SAM3_GPU', '99')
    monkeypatch.setenv('PICTURE_GPU', '99')
    monkeypatch.setenv('QWEN3GUARD_GPU', '99')
    loaded = stack.load_config(ROOT/'scripts/compliance_stack_config.json', tmp_path, ROOT)
    selected = gpu_config(loaded, 'all=1', 'sam3=0')
    for name, key in stack.GPU_ENV_ALIASES.items():
        spec = stack.specification(name, selected, tmp_path, ROOT)
        assert spec['environment'][key] == spec['environment']['CUDA_VISIBLE_DEVICES'] == selected['services'][name]['gpu']
    assert selected['services']['guard-api']['env']['QWEN3GUARD_GPU'] == '1'
    assert stack.specification('guard-api', selected, tmp_path, ROOT)['environment']['CUDA_VISIBLE_DEVICES'] == ''
    picture = stack.specification('picture', selected, tmp_path, ROOT)['environment']
    assert picture['PICTURE_SAM3_DEVICE'] == picture['PICTURE_YOLO_DEVICE'] == 'cuda:0'
    assert picture['PICTURE_PADDLEOCR_DEVICE'] == 'gpu:0'


def test_gpu_selection_does_not_change_commands_budgets_or_resources(config, tmp_path):
    selected = gpu_config(config, 'all=1', 'sam3=0')
    assert selected['global_env'] == config['global_env']
    for name in config['profiles']['all']:
        before = stack.specification(name, config, tmp_path, ROOT)
        after = stack.specification(name, selected, tmp_path, ROOT)
        assert before['command'] == after['command']
        changed = {key for key in before['environment'] if before['environment'][key] != after['environment'][key]}
        assert changed <= {'CUDA_VISIBLE_DEVICES', 'SAM3_GPU', 'PICTURE_GPU', 'QWEN3GUARD_GPU'}
    assert not {s.get('port') for s in selected['services'].values()} & stack.PROTECTED_PORTS


def test_custom_config_gpu_indices_are_supported_without_changing_defaults(config, tmp_path):
    raw = json.loads((ROOT/'scripts/compliance_stack_config.json').read_text())
    raw['services']['sam3']['gpu'] = '0'
    raw['services']['picture']['gpu'] = 1
    path = tmp_path/'custom.json';path.write_text(json.dumps(raw))
    selected = stack.load_config(path, tmp_path, ROOT)
    assert selected['services']['sam3']['gpu'] == '0'
    assert selected['services']['picture']['gpu'] == '1'
    assert config['services']['sam3']['gpu'] == '2'


@pytest.mark.parametrize('value', [-1, True, '', '0,1', 'cuda:0', 'cpu'])
def test_invalid_gpu_config_is_rejected(config, tmp_path, value):
    raw = json.loads((ROOT/'scripts/compliance_stack_config.json').read_text())
    raw['services']['sam3']['gpu'] = value
    path = tmp_path/'custom.json';path.write_text(json.dumps(raw))
    with pytest.raises(stack.StackError):
        stack.load_config(path, tmp_path, ROOT)


def test_gpu_plan_reports_requested_mapping_without_hardware_or_lifecycle(config, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(stack, 'source_revision', lambda *a: 'revision')
    def forbidden(*a, **kw): pytest.fail('plan touched hardware/model/lifecycle')
    for name in ('check_gpu_devices', 'state_lock', 'qwen_check', 'start_one', 'stop_one', 'http_probe'):
        monkeypatch.setattr(stack, name, forbidden)
    assert stack.main(['plan', '--runtime-root', str(tmp_path), '--operation', 'restart', '--gpu', 'all=1', '--gpu', 'sam3=0']) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['gpu_assignments'] == {name: '0' if name == 'sam3' else '1' for name in GPU_SERVICES}
    assert plan['external_unmanaged_ports'] == [8081, 8200, 8300, 23000]
    assert plan['no_lifecycle_actions_performed']
    assert not (tmp_path/'tmp/compliance-stack-v2').exists()


def test_physical_gpu_inventory_is_read_only_and_checks_all_services(config, tmp_path, monkeypatch):
    selected = gpu_config(config, 'all=1', 'sam3=0')
    specs = [stack.specification(name, selected, tmp_path, ROOT) for name in selected['profiles']['all']]
    calls = []
    def inventory(command, **kw):
        calls.append(command)
        assert command == ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader,nounits']
        return '0\n1\n'
    monkeypatch.setattr(stack.subprocess, 'check_output', inventory)
    REAL_GPU_CHECK(specs)
    assert len(calls) == 1
    REAL_GPU_CHECK([stack.specification('finebox', selected, tmp_path, ROOT)])
    assert len(calls) == 1


@pytest.mark.parametrize('failure', ['missing', 'unavailable'])
def test_gpu_hardware_errors_block_restart_before_any_stop(config, tmp_path, monkeypatch, failure):
    monkeypatch.setattr(stack, 'check_gpu_devices', REAL_GPU_CHECK)
    if failure == 'missing':
        monkeypatch.setattr(stack.subprocess, 'check_output', lambda *a, **kw: '0\n1\n')
    else:
        def unavailable(*a, **kw): raise FileNotFoundError('nvidia-smi')
        monkeypatch.setattr(stack.subprocess, 'check_output', unavailable)
    def forbidden(*a, **kw): pytest.fail('bad GPU reached lifecycle or network')
    for name in ('check_files', 'qwen_check', 'state_lock', 'stop_one', 'start_one'):
        monkeypatch.setattr(stack, name, forbidden)
    with pytest.raises(stack.StackError, match='no services started/stopped'):
        stack.main(['restart', '--runtime-root', str(tmp_path), '--gpu', 'sam3=9'])


def test_start_rejects_a_gpu_mismatch_before_starting_any_earlier_service(config, tmp_path, monkeypatch):
    targets = {n: {'mode': 'absent'} for n in config['profiles']['all']}
    targets['picture'] = {'mode': 'managed', 'gpu': '0'}
    monkeypatch.setattr(stack, 'endpoint_preflight', lambda *a: targets)
    monkeypatch.setattr(stack, 'check_files', lambda *a: None)
    monkeypatch.setattr(stack, 'qwen_check', lambda *a, **kw: None)
    monkeypatch.setattr(stack, 'start_one', lambda *a, **kw: pytest.fail('start partially applied a GPU migration'))
    monkeypatch.setattr(stack, 'stop_one', lambda *a: pytest.fail('start silently restarted a service'))
    with pytest.raises(stack.StackError, match='running GPU=0, requested GPU=1'):
        stack.main(['start', '--runtime-root', str(tmp_path), '--gpu', 'picture=1'])


def test_trusted_managed_tree_uses_actual_old_gpu_for_stop_not_new_selector(config, tmp_path, monkeypatch):
    item = stack.specification('picture', gpu_config(config, 'picture=1'), tmp_path, ROOT)
    root = {**fake_root(item), 'gpu': '0'}
    record = {'pid': 101, 'uid': os.getuid()}
    (tmp_path/'picture.json').write_text(json.dumps(record))
    monkeypatch.setattr(stack, 'owned', lambda r: bool(r))
    monkeypatch.setattr(stack, 'safe_group', lambda r: False)
    monkeypatch.setattr(stack, 'group_members', lambda r: [{'pid': 101}])
    monkeypatch.setattr(legacy, 'details', lambda pid: root if pid == 101 else None)
    monkeypatch.setattr(legacy, 'basic_identity', lambda pid: root if pid == 101 else None)
    monkeypatch.setattr(legacy, 'listener_view', lambda *a: {'tcp': {19012: {101}}, 'unix': {}, 'protected': set()})
    target = stack.inspect_targets([item], tmp_path)['picture']
    assert target['mode'] == 'managed-tree' and target['gpu'] == target['record']['gpu'] == '0'
    with pytest.raises(stack.StackError, match='explicit restart'):
        stack.require_gpu_match([item], {'picture': target})
    calls = []
    monkeypatch.setattr(legacy, 'terminate', lambda saved, protected: calls.append(saved['gpu']))
    monkeypatch.setattr(stack, 'terminate', lambda *a: pytest.fail('managed tree used group signal'))
    stack.stop_one(item, tmp_path, target)
    assert calls == ['0']


def test_previously_verified_legacy_instance_can_be_stopped_after_gpu_selection_changes(config, tmp_path, monkeypatch):
    old_item = stack.specification('picture', gpu_config(config, 'picture=0'), tmp_path, ROOT)
    wanted = stack.specification('picture', config, tmp_path, ROOT)
    root = fake_root(old_item)
    monkeypatch.setattr(legacy, 'details', lambda pid: root if pid == 101 else None)
    view = {'tcp': {19012: {101}}, 'unix': {}, 'protected': set()}
    saved = legacy.snapshot(old_item, view, {})
    (tmp_path/'picture.legacy.json').write_text(json.dumps(saved))
    monkeypatch.setattr(legacy, 'listener_view', lambda *a: view)
    target = stack.inspect_targets([wanted], tmp_path)['picture']
    assert target['mode'] == 'verified-project' and target['gpu'] == '0'
    assert stack.target_summary(target)['gpu'] == '0'


def test_gpu_selection_is_never_ownership_authority_for_unknown_legacy_processes(config, tmp_path, monkeypatch):
    item = stack.specification('picture', config, tmp_path, ROOT)
    root = {**fake_root(item), 'gpu': '0'}
    monkeypatch.setattr(legacy, 'details', lambda pid: root)
    monkeypatch.setattr(legacy, 'listener_view', lambda *a: {'tcp': {19012: {101}}, 'unix': {}, 'protected': set()})
    with pytest.raises(stack.StackError, match='GPU does not match'):
        stack.inspect_targets([item], tmp_path)


@pytest.mark.parametrize('script', ['start_compliance_stack.sh', 'start_sam3_api.sh', 'start_paddleocr_vl_serving.sh'])
def test_gpu_flags_are_forwarded_unchanged_by_shell_wrappers(tmp_path, script):
    recorder = tmp_path/'fake-python'
    recorder.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n');recorder.chmod(0o700)
    result = subprocess.run(['bash', str(ROOT/'scripts'/script), 'start', '--gpu', 'all=1', '--gpu', 'sam3=0'],
                            env={**os.environ, 'STACK_PYTHON': str(recorder)}, capture_output=True, text=True, check=True)
    assert result.stdout.splitlines()[-4:] == ['--gpu', 'all=1', '--gpu', 'sam3=0']


def test_cpu_stub_receives_chosen_gpu_and_plain_stop_uses_recorded_lifetime(config, tmp_path, monkeypatch):
    # This is a tiny HTTP CPU process with GPU environment strings, not CUDA or a model.
    package = tmp_path/'uvicorn';package.mkdir();(package/'__init__.py').write_text('')
    (package/'__main__.py').write_text('''import http.server,json,os,pathlib,sys
port=int(sys.argv[sys.argv.index('--port')+1])
pathlib.Path('observed-env.json').write_text(json.dumps({k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','PICTURE_GPU')}))
class Handler(http.server.BaseHTTPRequestHandler):
 def do_GET(self):
  self.send_response(200);self.end_headers();self.wfile.write(b'{}')
 def log_message(self,*a): pass
http.server.HTTPServer(('127.0.0.1',port),Handler).serve_forever()
''')
    binary = tmp_path/'bin';binary.mkdir();(binary/'python').symlink_to(sys.executable)
    with socket.socket() as reserve:
        reserve.bind(('127.0.0.1', 0));port = reserve.getsockname()[1]
    raw = json.loads((ROOT/'scripts/compliance_stack_config.json').read_text())
    raw['profiles']['picture'] = ['picture']
    raw['services']['picture'].update(gpu='3', venv='.', module='stub.app:app', port=port, health='/health', ready='/health')
    raw['services']['picture']['env']['PYTHONPATH'] = str(tmp_path)
    custom = tmp_path/'config.json';custom.write_text(json.dumps(raw))
    loaded = stack.load_config(custom, tmp_path, tmp_path)
    selected = stack.select_gpus(loaded, ['picture=1'], ['picture'])
    item = stack.specification('picture', selected, tmp_path, tmp_path)
    directory = tmp_path/'state';directory.mkdir()
    monkeypatch.setattr(legacy, 'listener_view', REAL_LISTENERS)
    monkeypatch.setattr(legacy, 'process_table', REAL_TABLE)
    record = None
    try:
        stack.start_one(item, directory, tmp_path, timeout=10)
        record = stack.read_record(directory/'picture.json')
        assert record['gpu'] == '1' and stack.owned(record)
        assert json.loads((tmp_path/'observed-env.json').read_text()) == {'CUDA_VISIBLE_DEVICES': '1', 'PICTURE_GPU': '1'}
        # No --gpu on stop: registry defaults to GPU3 but the live process is on GPU1.
        assert stack.main(['stop', '--profile', 'picture', '--runtime-root', str(tmp_path), '--code-root', str(tmp_path),
                           '--state-dir', str(directory), '--config', str(custom)]) == 0
        assert not stack.owned(record)
        assert stack.legacy.basic_identity(record['pid']) is None
    finally:
        if record and stack.owned(record):
            stack.stop_one(item, directory)


@pytest.mark.parametrize('action', ['start', 'restart'])
def test_selected_gpu_values_reach_every_start_in_public_lifecycle(config, tmp_path, monkeypatch, action):
    calls = []
    monkeypatch.setattr(stack, 'check_files', lambda *a: None)
    monkeypatch.setattr(stack, 'qwen_check', lambda *a, **kw: None)
    monkeypatch.setattr(stack, 'start_one', lambda i, *a, **kw: calls.append(('start', i['name'], i['environment']['CUDA_VISIBLE_DEVICES'])))
    monkeypatch.setattr(stack, 'stop_one', lambda i, *a: calls.append(('stop', i['name'], i['environment']['CUDA_VISIBLE_DEVICES'])))
    assert stack.main([action, '--runtime-root', str(tmp_path), '--gpu', 'all=0', '--gpu', 'sam3=1']) == 0
    starts = [(name, gpu) for op, name, gpu in calls if op == 'start']
    assert starts == [(name, '1' if name == 'sam3' else '0' if name in GPU_SERVICES else '') for name in config['profiles']['all']]
    assert sum(op == 'stop' for op, _, _ in calls) == (13 if action == 'restart' else 0)


def test_gpu_physical_order_is_explicit_not_inherited_from_shell(config, tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_DEVICE_ORDER', 'FASTEST_FIRST')
    for name in GPU_SERVICES:
        spec = stack.specification(name, gpu_config(config, name + '=1'), tmp_path, ROOT)
        assert spec['environment']['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
        assert spec['environment']['CUDA_VISIBLE_DEVICES'] == '1'
