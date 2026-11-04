"""worker 未就绪、模型版本和并发准入：不加载真实模型。"""
from fastapi.testclient import TestClient
from ops import ocr_finebox_api as worker


def test_worker_loading_is_observable_and_does_not_block_request(monkeypatch):
    monkeypatch.setattr(worker,'load_model',lambda:None)
    monkeypatch.setitem(worker._state,'status','loading')
    with TestClient(worker.app) as client:
        assert client.get('/health').json()['status']=='loading'
        assert client.get('/ready').status_code==503
        assert client.post('/recognize',json={'image_png':'','model_revision':worker.MODEL_REVISION}).status_code==503


def test_worker_revision_mismatch_is_not_an_inference(monkeypatch):
    monkeypatch.setattr(worker,'load_model',lambda:None)
    monkeypatch.setitem(worker._state,'status','ready')
    with TestClient(worker.app) as client:
        assert client.post('/recognize',json={'image_png':'','model_revision':'different'}).status_code==409


def test_worker_is_single_inflight_and_rejects_busy_without_queueing(monkeypatch):
    monkeypatch.setattr(worker,'load_model',lambda:None)
    monkeypatch.setitem(worker._state,'status','ready')
    with TestClient(worker.app) as client:
        worker._lock.acquire()
        try:
            assert client.post('/recognize',json={'image_png':'','model_revision':worker.MODEL_REVISION}).status_code==429
        finally:
            worker._lock.release()
