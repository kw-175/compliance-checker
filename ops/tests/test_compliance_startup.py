"""Lifecycle tests use fake probes/processes; never launch models or production APIs."""
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('kw_stack',ROOT/'scripts/compliance_stack.py')
stack=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(stack)


@pytest.fixture(autouse=True)
def no_production_process_inventory(monkeypatch):
    monkeypatch.setattr(stack.legacy, 'listener_view', lambda ports: {'tcp': {}, 'unix': {}, 'protected': set()})
    monkeypatch.setattr(stack.legacy, 'process_table', lambda: {})


def verified_existing(monkeypatch, spec):
    saved = {'kind': 'verified-project', 'identity_key': stack.legacy.identity_key(spec),
             'root': {'pid': 123, 'uid': os.getuid(), 'start_ticks': '1'},
             'members': [], 'source_root': str(ROOT), 'gpu': spec.get('gpu')}
    view = {'tcp': {spec['port']: {123}}, 'unix': {}, 'protected': set()}
    monkeypatch.setattr(stack.legacy, 'listener_view', lambda ports: view)
    monkeypatch.setattr(stack.legacy, 'snapshot', lambda *a: saved)
    return saved


@pytest.fixture
def config(tmp_path):
    return stack.load_config(ROOT/'scripts/compliance_stack_config.json',tmp_path,ROOT)


def test_registry_excludes_external_services_and_defaults_gpu_and_dependencies(config,tmp_path):
    services=config['services']
    assert not {s.get('port') for s in services.values()} & stack.PROTECTED_PORTS
    assert services['sam3']['gpu']=='2'
    assert all(s.get('gpu') in (None,'1') for k,s in services.items() if k!='sam3')
    assert 'finebox' in config['profiles']['picture']
    assert config['profiles']['all'].index('finebox')<config['profiles']['all'].index('picture')
    assert config['global_env']['COMPLIANCE_RESOURCE_QWEN_CONCURRENCY']=='1'
    assert services['text']['env']['COMPLIANCE_LOCAL_PRIVACY_FRAGMENT_BATCH_SIZE']=='4'
    for name in ('picture', 'video'):
        assert services[name]['env']['COMPLIANCE_RESOURCE_QWEN_MEDIA_CONCURRENCY']=='1'
    assert 'COMPLIANCE_RESOURCE_QWEN_MEDIA_CONCURRENCY' not in services['text']['env']
    assert services['asr']['env']['QWEN3ASR_MAX_INFERENCE_BATCH_SIZE']=='4'
    assert config['global_env']['COMPLIANCE_TASK_DB']==str(tmp_path/'.tmp/task-runtime/tasks.sqlite3')


def test_source_selection_preserves_runtime_env_and_shared_budget(config,tmp_path):
    code=tmp_path/'fixed-source';runtime=tmp_path/'runtime'
    cfg=stack.load_config(ROOT/'scripts/compliance_stack_config.json',runtime,code)
    spec=stack.specification('picture',cfg,runtime,code)
    assert spec['cwd']==str(runtime)
    assert spec['command'][spec['command'].index('--app-dir')+1]==str(code)
    assert 'picture.api.app:app' in spec['command']
    assert spec['environment']['PICTURE_SAFETY_PROVIDER']=='qwen_sam3_safety_fusion'
    assert spec['environment']['PICTURE_OCR_FINEBOX_ENABLED']=='true'
    assert spec['environment']['PICTURE_QWEN35_VL_MAX_TOKENS']=='384'
    assert spec['environment']['COMPLIANCE_RESOURCE_DIR']==str(runtime/'.tmp/task-runtime/resource-locks')


def test_current_sampling_caps_and_asr_budget_are_preserved(config,tmp_path):
    v=stack.specification('video',config,tmp_path,ROOT)['environment']
    assert v['VIDEO_SAMPLE_FPS']=='4.0' and v['VIDEO_ANALYSIS_SAMPLE_FPS']=='1.0'
    assert v['VIDEO_MAX_WORKERS']==v['VIDEO_CLIP_MODERATION_MAX_WORKERS']=='2'
    assert v['VIDEO_CLIP_MODERATION_MAX_FRAMES']=='4'
    assert config['services']['asr']['env']['QWEN3ASR_GPU_MEMORY_UTILIZATION']=='0.12'
    assert config['services']['asr']['env']['QWEN3ASR_MAX_NEW_TOKENS']=='2048'
    guard=stack.specification('guard-vllm',config,tmp_path,ROOT)['command']
    assert guard[guard.index('--max-num-seqs')+1]=='8'


@pytest.mark.parametrize('port',[8200,23000,8081,8300,0,65536])
def test_config_cannot_turn_protected_ports_into_managed_processes(tmp_path,port):
    cfg=json.loads((ROOT/'scripts/compliance_stack_config.json').read_text())
    cfg['services']['picture']['port']=port
    path=tmp_path/'config.json';path.write_text(json.dumps(cfg))
    with pytest.raises(stack.StackError):stack.load_config(path,tmp_path,ROOT)


def test_plan_and_check_do_not_start_probe_signal_or_create_state(config,tmp_path,monkeypatch,capsys):
    def forbidden(*a,**kw):pytest.fail('Read-only action performed lifecycle/network work')
    monkeypatch.setattr(stack,'http_probe',forbidden)
    monkeypatch.setattr(stack,'qwen_check',forbidden)
    monkeypatch.setattr(stack.subprocess,'Popen',forbidden)
    monkeypatch.setattr(stack.os,'killpg',forbidden)
    monkeypatch.setattr(stack,'source_revision',lambda p:'test')
    args=['--runtime-root',str(tmp_path),'--code-root',str(ROOT)]
    assert stack.main(['plan',*args])==0
    plan=json.loads(capsys.readouterr().out)
    assert len(plan['services'])==13
    assert not (tmp_path/'tmp/compliance-stack-v2').exists()
    monkeypatch.setattr(stack,'check_files',lambda *a:None)
    assert stack.main(['check',*args])==0
    assert not (tmp_path/'tmp/compliance-stack-v2').exists()


def test_secrets_are_not_shown_in_plans():
    clean=stack.safe_environment({'API_KEY':'secret','AUTH_TOKEN':'secret','PASSWORD':'secret','MAX_TOKENS':'384'})
    assert clean=={'API_KEY':'<redacted>','AUTH_TOKEN':'<redacted>','PASSWORD':'<redacted>','MAX_TOKENS':'384'}


@pytest.mark.parametrize('delta',[{'uid':-1},{'start_ticks':'reused'},{'pgid':99},{'session':99},{'instance':'foreign'}])
def test_pid_file_is_not_authority_to_signal(delta,monkeypatch):
    record={'uid':os.getuid(),'pid':12,'start_ticks':'7','instance':'ours'}
    identity={**record,'pgid':12,'session':12,**delta}
    monkeypatch.setattr(stack,'process_identity',lambda pid:identity)
    assert not stack.owned(record)


def test_no_record_or_unmatched_process_is_never_stopped(tmp_path,monkeypatch):
    monkeypatch.setattr(stack,'owned',lambda r:False)
    monkeypatch.setattr(stack,'safe_group',lambda r:False)
    monkeypatch.setattr(stack,'terminate',lambda *a:pytest.fail('unowned process signalled'))
    stack.stop_one({'name':'picture'},tmp_path)
    record=tmp_path/'picture.json';record.write_text(json.dumps({'pid':123,'uid':os.getuid()}))
    stack.stop_one({'name':'picture'},tmp_path)
    assert record.exists()


def test_occupied_port_fails_before_spawn(config,tmp_path,monkeypatch):
    spec=stack.specification('picture',config,tmp_path,ROOT)
    monkeypatch.setattr(stack,'endpoint_busy',lambda i:True)
    monkeypatch.setattr(stack,'source_revision',lambda p:'test')
    monkeypatch.setattr(stack.subprocess,'Popen',lambda *a,**kw:pytest.fail('port conflict spawned child'))
    monkeypatch.setattr(stack.legacy,'listener_view',lambda ports: {'tcp': {spec['port']: set()}, 'unix': {}, 'protected': set()})
    with pytest.raises(stack.StackError,match='unmanaged endpoint'):
        stack.endpoint_preflight([spec],tmp_path,False)
    with pytest.raises(stack.StackError,match='unmanaged endpoint'):
        stack.start_one(spec,tmp_path,ROOT,timeout=1,reuse=False)


def test_verified_reuse_records_proof_but_does_not_adopt_a_shared_process_group(config,tmp_path,monkeypatch):
    spec=stack.specification('picture',config,tmp_path,ROOT)
    monkeypatch.setattr(stack,'endpoint_busy',lambda i:True)
    monkeypatch.setattr(stack,'http_probe',lambda *a,**kw:(True,'ok'))
    monkeypatch.setattr(stack,'source_revision',lambda p:'test')
    monkeypatch.setattr(stack.subprocess,'Popen',lambda *a,**kw:pytest.fail('reuse spawned child'))
    verified_existing(monkeypatch,spec)
    stack.start_one(spec,tmp_path,ROOT,timeout=1)
    assert not (tmp_path/'picture.json').exists()
    assert (tmp_path/'picture.legacy.json').exists()


def test_old_sam3_without_box_discovery_is_not_reused(config,tmp_path,monkeypatch):
    spec=stack.specification('sam3',config,tmp_path,ROOT)
    monkeypatch.setattr(stack,'endpoint_busy',lambda i:True)
    monkeypatch.setattr(stack,'http_probe',lambda i,path=None,**kw:(path!='/openapi.json','synthetic'))
    verified_existing(monkeypatch,spec)
    with pytest.raises(stack.StackError,match='lacks box-detect'):
        stack.start_one(spec,tmp_path,ROOT,timeout=1,reuse=True)


def test_readiness_failure_cleans_only_just_created_child(config,tmp_path,monkeypatch):
    spec=stack.specification('picture',config,tmp_path,ROOT)
    calls=[]
    process=SimpleNamespace(pid=321,poll=lambda:None)
    def spawn(command,**kwargs):
        assert kwargs['start_new_session'] is True
        calls.append(('spawn',kwargs['env']['COMPLIANCE_STACK_INSTANCE']))
        return process
    monkeypatch.setattr(stack.subprocess,'Popen',spawn)
    monkeypatch.setattr(stack,'fingerprint',lambda *a:'fingerprint')
    monkeypatch.setattr(stack,'endpoint_busy',lambda i:False)
    monkeypatch.setattr(stack,'process_identity',lambda pid:{'uid':os.getuid(),'pid':pid,'pgid':pid,'session':pid,
        'start_ticks':'1','instance':calls[0][1]})
    monkeypatch.setattr(stack,'owned',lambda r:True)
    monkeypatch.setattr(stack,'terminate',lambda r:calls.append(('stop',r['pid'])))
    def fail(*a):raise stack.StackError('not ready')
    monkeypatch.setattr(stack,'wait_ready',fail)
    with pytest.raises(stack.StackError,match='not ready'):
        stack.start_one(spec,tmp_path,ROOT,timeout=.01,reuse=False)
    assert calls[-1]==('stop',321)
    assert json.loads((tmp_path/'picture.json').read_text())['launch_fingerprint']=='fingerprint'


def test_local_preflight_rejects_old_business_source(config,tmp_path):
    # All resource failures are reported without loading weights or starting models.
    spec=stack.specification('picture',config,tmp_path,tmp_path/'old-code')
    with pytest.raises(stack.StackError,match='lacks current visual fix'):
        stack.check_files([spec],tmp_path/'old-code',tmp_path)


@pytest.mark.parametrize('script,profile',[
 ('start_text_local_stack.sh','text'),('start_text_8200_stack.sh','text'),
 ('start_audio_local_stack.sh','audio'),('start_picture_local_stack.sh','picture'),
 ('start_video_compliance_stack.sh','video'),('start_sam3_api.sh','sam3'),
 ('start_paddleocr_vl_serving.sh','ocr'),('start_ocr_finebox.sh','finebox'),('start_compliance_stack.sh','all')])
def test_shell_entrypoints_share_one_lifecycle_and_are_syntax_valid(script,profile):
    path=ROOT/'scripts'/script
    subprocess.run(['bash','-n',str(path)],check=True)
    text=path.read_text()
    assert 'compliance_stack.py' in text and '--profile '+profile in text
    assert 'pkill' not in text and 'tmux kill' not in text
    assert ('${1:-start}' if profile in ('all','video') else '${1:-plan}') in text


def test_native_lifecycle_owns_only_its_temporary_cpu_child(tmp_path,monkeypatch):
    import sys
    import time
    monkeypatch.setattr(stack,'source_revision',lambda p:'test')
    monkeypatch.setattr(stack,'wait_ready',lambda *a:None)
    monkeypatch.setattr(stack,'endpoint_busy',lambda i:False)
    item={'name':'test-worker','command':[sys.executable,'-c','import time; time.sleep(60)'],
          'cwd':str(tmp_path),'environment':{'CUDA_VISIBLE_DEVICES':''},'health':'/health'}
    try:
        stack.start_one(item,tmp_path,tmp_path,timeout=1,reuse=False)
        record=json.loads((tmp_path/'test-worker.json').read_text())
        assert stack.owned(record)
        stack.stop_one(item,tmp_path)
        assert not stack.owned(record)
    finally:
        record=stack.read_record(tmp_path/'test-worker.json')
        if record and stack.owned(record):stack.terminate(record,timeout=1)
        if record:
            try:os.waitpid(record['pid'],0)
            except ChildProcessError:pass


def test_foreign_temporary_child_is_not_adopted_from_a_pid_record(tmp_path,monkeypatch):
    import sys
    foreign=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True)
    try:
        record={'uid':os.getuid(),'pid':foreign.pid,'start_ticks':'wrong','instance':'not-the-child'}
        (tmp_path/'test-worker.json').write_text(json.dumps(record))
        stack.stop_one({'name':'test-worker'},tmp_path)
        assert foreign.poll() is None
    finally:
        foreign.terminate();foreign.wait(timeout=5)


def test_only_recorded_inactive_owned_socket_can_be_removed(tmp_path,monkeypatch):
    import socket
    path=tmp_path/'worker.sock'
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:sock.bind(str(path))
    info=path.stat()
    record={'pid':123,'instance':'ours','socket_identity':[info.st_dev,info.st_ino,info.st_uid]}
    monkeypatch.setattr(stack,'group_members',lambda r:[])
    stack.clean_owned_socket({'socket':str(path)},None)
    assert path.exists()
    stack.clean_owned_socket({'socket':str(path)},record)
    assert not path.exists()
    path.write_text('historical data, not a socket')
    info=path.stat();record['socket_identity']=[info.st_dev,info.st_ino,info.st_uid]
    stack.clean_owned_socket({'socket':str(path)},record)
    assert path.read_text()=='historical data, not a socket'


def test_sam3_startup_warms_model_but_status_does_not(config,tmp_path,monkeypatch):
    item=stack.specification('sam3',config,tmp_path,ROOT)
    calls=[]
    monkeypatch.setattr(stack,'owned',lambda r:True)
    def probe(i,path=None,**kwargs):
        calls.append((path,kwargs.get('method','GET')))
        return True,'ok'
    monkeypatch.setattr(stack,'http_probe',probe)
    stack.wait_ready(item,{'log':'synthetic'},1.)
    assert calls==[('/warmup','POST'),('/ready','GET'),('/openapi.json','GET')]
    calls.clear()
    monkeypatch.setattr(stack,'inspect_targets',lambda specs,d: {'sam3': {'mode': 'managed', 'record': {}}})
    stack.main(['status','--profile','sam3','--runtime-root',str(tmp_path),'--code-root',str(ROOT)])
    assert calls==[(None,'GET')]


def test_stop_keeps_dependencies_unless_explicitly_selected(config,tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(stack,'stop_one',lambda i,d,*a:calls.append(i['name']))
    stack.main(['stop','--profile','picture','--runtime-root',str(tmp_path)])
    assert set(calls)=={'picture','text'}
    calls.clear()
    stack.main(['stop','--profile','picture','--runtime-root',str(tmp_path),'--with-dependencies'])
    assert set(calls)==set(config['profiles']['picture'])
    calls.clear()
    stack.main(['stop','--profile','sam3','--runtime-root',str(tmp_path)])
    assert calls==['sam3']


def test_pii_probe_uses_the_existing_analyze_schema_not_a_missing_health_route(config):
    assert config['services']['pii']['health']=='/openapi.json'
    assert config['services']['pii']['required_api_paths']==['/analyze']


@pytest.mark.parametrize('name,paths,expected',[
    ('pii', ['/analyze'], True),
    ('pii', ['/unrelated'], False),
    ('sam3', ['/v1/sam3/box-detect'], True),
    ('sam3', ['/v1/sam3/refine'], False),
    ('sam3', ['/analyze'], False),
])
def test_openapi_probe_checks_each_services_required_capability(config,tmp_path,monkeypatch,name,paths,expected):
    import io
    item=stack.specification(name,config,tmp_path,ROOT)
    body=json.dumps({'paths':{p:{} for p in paths}}).encode()
    monkeypatch.setattr(stack.urllib.request,'urlopen',lambda *a,**kw:io.BytesIO(body))
    assert stack.http_probe(item,'/openapi.json')[0] is expected


def test_asr_profiles_preflight_and_verify_configured_aligner(tmp_path, monkeypatch):
    import io

    model = tmp_path / "nas" / "Qwen3-ForcedAligner-0.6B"
    monkeypatch.setenv("QWEN3ASR_RISK_ALIGNER", str(model))
    cfg = stack.load_config(ROOT / "scripts/compliance_stack_config.json", tmp_path, ROOT)
    for profile in ("all", "video", "audio"):
        assert "asr" in cfg["profiles"][profile]
    for name in ("audio", "video"):
        assert cfg["services"][name]["env"]["COMPLIANCE_AUDIO_RISK_ALIGNMENT_ENABLED"] == "true"
    spec = stack.specification("asr", cfg, tmp_path, ROOT)
    assert str(model / "model.safetensors") in spec["required_paths"]
    with pytest.raises(stack.StackError, match="Qwen3-ForcedAligner-0.6B/model.safetensors"):
        stack.check_files([spec], ROOT, tmp_path)

    payload = {"status": "ready", "loaded": True}
    monkeypatch.setattr(stack.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(json.dumps(payload).encode()))
    assert not stack.http_probe(spec, "/ready")[0]
    payload.update(risk_aligner=str(model), risk_aligner_loaded=False)
    assert not stack.http_probe(spec, "/ready")[0]
    payload["risk_aligner_loaded"] = True
    assert stack.http_probe(spec, "/ready")[0]
    payload["risk_aligner"] = str(model.parent / "stale")
    assert not stack.http_probe(spec, "/ready")[0]


def test_picture_uses_available_mesa_for_cpu_faces_and_respects_egl_overrides(config, tmp_path, monkeypatch):
    mesa = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    vendor = "__EGL_VENDOR_LIBRARY_FILENAMES"
    monkeypatch.delenv(vendor, raising=False)
    monkeypatch.delenv("__EGL_VENDOR_LIBRARY_DIRS", raising=False)
    is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda path: path == mesa or is_file(path))
    picture = stack.specification("picture", config, tmp_path, ROOT)["environment"]
    assert picture[vendor] == str(mesa)
    assert vendor not in stack.specification("sam3", config, tmp_path, ROOT)["environment"]
    monkeypatch.setenv(vendor, "/custom/vendor.json")
    assert vendor not in stack.specification("picture", config, tmp_path, ROOT)["environment"]
    monkeypatch.delenv(vendor)
    monkeypatch.setattr(Path, "is_file", lambda path: path != mesa and is_file(path))
    assert vendor not in stack.specification("picture", config, tmp_path, ROOT)["environment"]
