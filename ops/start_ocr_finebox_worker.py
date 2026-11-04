"""启动/查询唯一 CPU 细框 worker；不操作现有模型或服务。"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['start','status'])
    parser.add_argument('--model-dir',default=os.environ.get('OCR_FINEBOX_MODEL_DIR',''))
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    runtime=root/'tmp';runtime.mkdir(exist_ok=True)
    socket_dir=runtime/'ocr-finebox-runtime';socket_dir.mkdir(mode=0o700,exist_ok=True)
    if socket_dir.stat().st_uid != os.getuid():
        raise SystemExit('Socket directory belongs to another user')
    socket_dir.chmod(0o700)
    sock=socket_dir/'worker.sock';record=runtime/'pids/ocr-finebox.json'
    record.parent.mkdir(exist_ok=True)
    with (runtime/'ocr-finebox-launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if record.exists():
            old=json.loads(record.read_text())
            try:
                fields=Path(f'/proc/{old["pid"]}/stat').read_text().rsplit(')',1)[1].split()
                live=fields[19]==old['start_ticks'] and fields[0]!='Z'
            except FileNotFoundError:live=False
            if live:
                print(json.dumps({'status':'running',**old}));return
        if args.action=='status':
            print(json.dumps({'status':'not_running'}));return
        if not args.model_dir or not (Path(args.model_dir)/'inference.pdiparams').is_file():
            raise SystemExit('A local --model-dir is required; automatic downloads are disabled')
        if sock.exists():
            raise SystemExit('Existing socket found without a matching live worker; refuse to overwrite')
        env=dict(os.environ)
        env.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                   OCR_FINEBOX_MODEL_DIR=str(Path(args.model_dir).resolve()),PADDLE_PDX_CACHE_HOME=str(runtime/'ocr-finebox-cache'),
                   PADDLE_HOME=str(runtime/'ocr-finebox-cache'),PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK='True')
        logs=runtime/'logs';logs.mkdir(exist_ok=True)
        log=logs/f'ocr-finebox-{time.time_ns()}.log'
        with log.open('xb') as output:
            process=subprocess.Popen(["/usr/bin/nice","-n","10",str(root/'.venvs/paddleocr-vl/bin/python'),'-m','uvicorn','ops.ocr_finebox_api:app','--uds',str(sock),'--workers','1','--no-access-log'],
                cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True,umask=0o077)
        fields=Path(f'/proc/{process.pid}/stat').read_text().rsplit(')',1)[1].split()
        data={'pid':process.pid,'start_ticks':fields[19],'socket':str(sock),'log':str(log),'device':'cpu','threads':2}
        record.write_text(json.dumps(data)+'\n');record.chmod(0o600)
        print(json.dumps({'status':'started_loading',**data}))


if __name__=='__main__':main()
