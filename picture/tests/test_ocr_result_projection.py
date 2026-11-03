"""Offline OCR public-geometry/association contracts; no services or models."""
from copy import deepcopy
import json
from types import SimpleNamespace
import socket

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from picture.api import routes
from picture.application.orchestrator import PictureComplianceOrchestrator
from picture.application.result_projection import count_public_redaction_operations, project_picture_result
from picture.application.services import build_redaction_operations, run_redaction
from picture.domain.enums import DecisionType, FindingType, JobStatus
from picture.domain.models import BBox, PictureFinding, PictureJob, PicturePolicyResult, RegionMask
from picture.domain.ocr_finebox import CONTRACT as FINE_CONTRACT
from picture.domain.ocr_instances import bind_findings
from picture.providers.redaction.opencv_redactor import OpenCVRedactor
from picture.tests.test_ocr_original_instances import finding, ocr, POLYGON

SMALL = [[150., 40.], [190., 40.], [190., 55.], [150., 55.]]
OTHER = [[220., 37.], [260., 37.], [260., 50.], [220., 50.]]


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("offline projection test attempted network access")
    monkeypatch.setattr(socket.socket, "connect", deny)


def make_case(polygons=None, *, applied=True, state="applied", sources=None):
    items = bind_findings(sources or [finding()], ocr())
    for item in items:
        if polygons is not None:
            item.metadata.update(ocr_finebox_status="accepted", ocr_finebox_contract=FINE_CONTRACT,
                                 ocr_finebox_polygons=deepcopy(polygons))
    operations = build_redaction_operations(items, {})
    for operation in operations:
        operation.applied = applied
        operation.metadata["execution_status"] = state
    return items, operations


def job_for(items, operations):
    return PictureJob(job_id="job_offline_projection", status=JobStatus.DONE,
        findings=items, redaction_operations=operations,
        policy_result=PicturePolicyResult(decision=DecisionType.PASS_REDACTED))


def snapshots(items, operations):
    return ([item.model_dump(mode="json") for item in items],
            [op.model_dump(mode="json") for op in operations])


def assert_adapter_join(projection):
    """The existing Java adapter joins by exact operation.finding_id."""
    by_id = {item.finding_id: item for item in projection.findings}
    assert len(by_id) == len(projection.findings)
    for operation in projection.redaction_operations:
        assert operation.finding_id in by_id
        if operation.applied:
            assert operation.region == by_id[operation.finding_id].region


def test_single_finebox_is_public_but_original_evidence_is_immutable():
    items, operations = make_case([SMALL])
    before = snapshots(items, operations)
    projection = project_picture_result(items, operations)
    view = projection.findings[0]
    assert view.region == operations[0].region != items[0].region
    assert view.finding_id == items[0].finding_id
    assert view.metadata["ocr_original_polygon"] == POLYGON
    assert view.metadata["ocr_execution_status"] == "applied"
    assert view.metadata["redaction_granularity"] == "ocr_fragment"
    assert view.text_span == "8216692"
    assert_adapter_join(projection)
    # Mutating a wire view must not corrupt geometry locked by the domain job.
    view.region.bbox.x += 1
    view.metadata["ocr_original_polygon"][0][0] += 1
    projection.redaction_operations[0].metadata["source_finding_ids"].append("view-only")
    assert snapshots(items, operations) == before


def test_disjoint_fineboxes_are_not_enclosed_in_one_big_rectangle():
    items, operations = make_case([SMALL, OTHER])
    before = snapshots(items, operations)
    projection = project_picture_result(items, operations)
    assert len(projection.findings) == len(projection.redaction_operations) == 2
    assert [item.region for item in projection.findings] == [op.region for op in operations]
    assert all(view.finding_id != items[0].finding_id for view in projection.findings)
    assert_adapter_join(projection)
    assert snapshots(items, operations) == before
    reversed_view = project_picture_result(items, list(reversed(operations)))
    ids = lambda result: {tuple(item.region.bbox.model_dump().values()): item.finding_id for item in result.findings}
    assert ids(projection) == ids(reversed_view)


def test_fallback_uses_exact_original_not_padded_geometry():
    items, operations = make_case()
    items[0].metadata.update(ocr_finebox_status="fallback", ocr_finebox_reason="TimeoutError: busy")
    projection = project_picture_result(items, operations)
    assert projection.findings[0].region == items[0].region
    assert projection.findings[0].metadata["redaction_granularity"] == "ocr_instance"
    assert projection.findings[0].metadata["ocr_finebox_reason"] == "TimeoutError: busy"
    assert_adapter_join(projection)


@pytest.mark.parametrize("state,applied", [("planned", True), ("planned", False), ("failed", False), ("applied", False)])
def test_recognition_or_planning_is_not_successful_execution(state, applied):
    items, operations = make_case([SMALL], applied=applied, state=state)
    # Old metadata must not override the operation's actual state.
    items[0].metadata.update(ocr_execution_status="applied", ocr_processing_regions=[operations[0].region.model_dump(mode="json")])
    before = snapshots(items, operations)
    result = project_picture_result(items, operations)
    assert result.findings[0].region == items[0].region
    assert result.findings[0].metadata["ocr_execution_status"] != "applied"
    assert result.findings[0].metadata["ocr_processing_regions"] == []
    assert result.redaction_operations == []
    assert result.findings[0].metadata["ocr_source_operations"][0]["applied"] == applied
    assert snapshots(items, operations) == before


def test_finebox_recognized_without_an_operation_is_not_displayed_as_processed():
    items, _ = make_case([SMALL])
    result = project_picture_result(items, [])
    assert result.findings[0].region == items[0].region
    assert result.findings[0].metadata["ocr_execution_status"] == "not_applied"
    assert result.redaction_operations == []


def test_shared_physical_operation_keeps_all_hits_without_duplicate_execution():
    first = finding("订", 0, 1).model_copy(update={"explanation": "first reason"})
    second = finding("餐", 1, 2).model_copy(update={"category": "person_name", "explanation": "second reason"})
    items, operations = make_case(sources=[first, second])
    assert len(items) == 2 and len(operations) == 1
    before = snapshots(items, operations)
    result = project_picture_result(items, operations)
    assert len(result.findings) == len(result.redaction_operations) == 1
    view = result.findings[0]
    assert view.text_span == "订；餐"
    assert view.explanation == "first reason；second reason"
    summaries = view.metadata["ocr_source_findings"]
    assert {item["finding_id"] for item in summaries} == {item.finding_id for item in items}
    assert {item["category"] for item in summaries} == {"phone_number", "person_name"}
    assert len(view.metadata["ocr_hit_fragments"]) == 2
    assert_adapter_join(result)
    assert snapshots(items, operations) == before


def test_multiple_source_findings_shared_finebox_stays_one_action():
    items, operations = make_case([SMALL, OTHER], sources=[finding("订", 0, 1), finding("餐", 1, 2)])
    assert len(operations) == 2
    result = project_picture_result(items, operations)
    assert len(result.findings) == 2
    assert all(len(view.metadata["ocr_source_findings"]) == 2 for view in result.findings)
    assert_adapter_join(result)


@pytest.mark.parametrize("fault", ["box", "polygon", "hash", "permission", "semantic_review", "source_polygon"])
def test_invalid_execution_evidence_never_promotes_a_fine_region(fault):
    items, operations = make_case([SMALL])
    if fault == "box": operations[0].region.bbox.x += 1
    if fault == "polygon": operations[0].region.polygon.points[0] = (0., 0.)
    if fault == "hash": operations[0].metadata["ocr_geometry_hash"] = "wrong"
    if fault == "permission": items[0].metadata["ocr_redaction_approved"] = False
    if fault == "semantic_review": items[0].metadata["ocr_semantic_review_required"] = True
    if fault == "source_polygon": items[0].region.polygon.points[0] = (0., 0.)
    before = snapshots(items, operations)
    result = project_picture_result(items, operations)
    if fault == "source_polygon":
        assert result.findings[0].region is None
        assert result.findings[0].metadata["localization_status"] == "unlocalized"
    else:
        assert result.findings[0].region == items[0].region
    assert result.findings[0].metadata["ocr_execution_status"] == "invalid_evidence"
    assert result.redaction_operations == []
    assert result.findings[0].metadata["ocr_source_operations"][0]["applied"] is True
    assert snapshots(items, operations) == before


@pytest.mark.parametrize("action", ["manual_review", "drop"])
def test_review_and_block_evidence_is_retained_without_fabricated_masking(action):
    items, operations = make_case(sources=[finding(action=action)])
    result = project_picture_result(items, operations)
    assert len(result.findings) == 1 and not result.redaction_operations
    assert result.findings[0].metadata["ocr_action"] == items[0].metadata["ocr_action"]
    assert result.findings[0].metadata["ocr_execution_status"] == "not_applied"


def test_allow_does_not_create_a_display_mask():
    items, operations = make_case()
    items[0].metadata.update(ocr_action="allow", ocr_redaction_approved=False)
    result = project_picture_result(items, operations)
    assert not result.findings
    assert result.redaction_operations == []


def test_orphan_ocr_operation_is_not_advertised_as_success():
    _, operations = make_case([SMALL])
    result = project_picture_result([], operations)
    assert not result.findings
    assert result.redaction_operations == []


def test_non_ocr_geometry_and_status_are_unchanged():
    items, operations = make_case([SMALL])
    plain = PictureFinding(finding_type=FindingType.SAFETY, category="violence", region=RegionMask(bbox=BBox(x=1,y=2,w=3,h=4)))
    plain_op = operations[0].model_copy(deep=True, update={"finding_id":plain.finding_id, "metadata":{}})
    result = project_picture_result([plain, *items], [plain_op, *operations])
    assert result.findings[0] == plain
    assert result.redaction_operations[0] == plain_op


def test_api_findings_full_report_and_saved_report_have_the_same_regions(monkeypatch, tmp_path):
    items, operations = make_case([SMALL, OTHER])
    job = job_for(items, operations)
    before = job.model_dump(mode="json")
    monkeypatch.setattr(routes, "_get_default_repo", lambda: SimpleNamespace(get_job=lambda job_id: job))
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as client:
        response = client.get(f"/v1/picture/jobs/{job.job_id}/findings")
        report_response = client.get(f"/v1/picture/jobs/{job.job_id}/report")
    assert response.status_code == report_response.status_code == 200
    light = response.json()
    report = report_response.json()
    assert light["total"] == len(light["findings"]) == 2
    assert report["result_consistency"]["evidence_record_count"] == 1  # semantic risk count, not view count
    assert report["result_consistency"]["redaction_operation_count"] == 2
    assert job.model_dump(mode="json") == before
    # Persist a new report using the real report-generation method, fake storage.
    orchestrator = object.__new__(PictureComplianceOrchestrator)
    orchestrator._storage = SimpleNamespace(save=lambda path, key: path)
    orchestrator._generate_report(job, tmp_path)
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["findings"] == report["findings"]
    assert saved["redaction_operations"] == report["redaction_operations"]
    for lite, full, operation in zip(light["findings"], report["findings"], report["redaction_operations"]):
        assert lite["finding_id"] == full["finding_id"] == operation["finding_id"]
        assert lite["region"]["bbox"] == full["region"]["bbox"] == operation["region"]["bbox"]
        assert lite["region"]["polygon"] == full["region"]["polygon"]["points"]
        assert operation["region"]["polygon"]["points"] == lite["region"]["polygon"]
    assert job.findings == items and job.redaction_operations == operations
    assert [item.region.polygon.points for item in job.findings] == [[tuple(p) for p in POLYGON]]


def test_rendered_pixels_and_public_polygons_match_without_a_model(tmp_path):
    items, operations = make_case([SMALL, OTHER], state="planned", applied=True)
    source, output = tmp_path / "input.png", tmp_path / "output.png"
    Image.new("RGB", (400, 300), "white").save(source)
    redactor = OpenCVRedactor()
    run_redaction(redactor, str(source), operations, str(output))
    result = project_picture_result(items, operations)
    assert_adapter_join(result)
    image = Image.open(output)
    assert image.getpixel((170, 45)) == (0, 0, 0)
    assert image.getpixel((240, 43)) == (0, 0, 0)
    assert image.getpixel((205, 45)) == (255, 255, 255)  # gap is not joined
    assert image.getpixel((100, 50)) == (255, 255, 255)  # original OCR region is not used


@pytest.mark.parametrize("polygons,state,applied,expected", [
    ([SMALL, OTHER], "applied", True, 2),
    ([SMALL], "planned", True, 0),
    ([SMALL], "failed", False, 0),
])
def test_result_counts_successful_physical_actions_not_display_entries(monkeypatch, polygons, state, applied, expected):
    items, operations = make_case(polygons, state=state, applied=applied)
    job = job_for(items, operations)
    before = job.model_dump(mode="json")
    monkeypatch.setattr(routes, "_get_default_repo", lambda: SimpleNamespace(get_job=lambda job_id: job))
    result = routes.get_job_result(job.job_id)
    report = routes.get_job_report(job.job_id)
    assert result.stats.total_findings == 1
    assert result.stats.total_redactions == expected
    assert result.result_consistency["redaction_operation_count"] == expected
    assert len(report["redaction_operations"]) == expected
    assert report["result_consistency"]["redaction_operation_count"] == expected
    assert job.model_dump(mode="json") == before


def test_stale_legacy_geometry_cannot_override_the_actual_fine_polygon(monkeypatch):
    items, operations = make_case([SMALL])
    items[0].metadata.update(mask_path="/not-a-real-mask.png", mask_uri="stale", polygons=[POLYGON],
                             evidence_regions=[{"mask_path":"stale", "mask_area":123}], mask_area=123)
    job = job_for(items, operations)
    before = job.model_dump(mode="json")
    monkeypatch.setattr(routes, "_get_default_repo", lambda: SimpleNamespace(get_job=lambda job_id: job))
    light = routes.get_job_findings(job.job_id).model_dump(mode="json")["findings"][0]
    full = routes.get_job_report(job.job_id)["findings"][0]
    assert light["region"]["polygon"] == SMALL
    assert "mask_path" not in light["region"]
    assert "polygons" not in light["region"]
    assert "mask_area" not in light["region"]
    assert "mask_path" not in full["metadata"]
    assert "evidence_regions" not in full["metadata"]
    assert full["metadata"]["ocr_original_region_metadata"]["mask_path"] == "/not-a-real-mask.png"
    assert job.model_dump(mode="json") == before


def test_view_ids_do_not_collide_with_an_existing_unrelated_finding():
    items, operations = make_case([SMALL, OTHER])
    first_id = project_picture_result(items, operations).findings[0].finding_id
    unrelated = PictureFinding(finding_id=first_id, finding_type=FindingType.VISION_OBJECT, category="face")
    result = project_picture_result([unrelated, *items], operations)
    assert len({item.finding_id for item in result.findings}) == 3
    assert result.findings[0].finding_id == first_id
    assert_adapter_join(result)


def test_partial_execution_exposes_only_the_successful_physical_operation():
    items, operations = make_case([SMALL, OTHER])
    operations[1].applied = False
    operations[1].metadata["execution_status"] = "failed"
    result = project_picture_result(items, operations)
    assert len(result.findings) == 2 and len(result.redaction_operations) == 1
    applied, failed = result.findings
    assert applied.region == operations[0].region
    assert applied.metadata["ocr_execution_status"] == "applied"
    assert failed.region == items[0].region
    assert failed.metadata["ocr_execution_status"] == "failed"
    assert failed.metadata["ocr_source_operations"][0]["applied"] is False
    assert_adapter_join(result)


@pytest.mark.parametrize("state,applied,expected", [("applied", True, 2), ("applied", False, 0), ("planned", True, 0), ("failed", False, 0)])
def test_polling_count_agrees_with_projection_without_copying_metadata(monkeypatch, state, applied, expected):
    items, operations = make_case([SMALL, OTHER], state=state, applied=applied)
    assert len(project_picture_result(items, operations).redaction_operations) == expected
    def no_copy(*args, **kwargs):
        pytest.fail("polling must not build presentation copies")
    monkeypatch.setattr(PictureFinding, "model_copy", no_copy)
    monkeypatch.setattr(type(operations[0]), "model_copy", no_copy)
    assert count_public_redaction_operations(items, operations) == expected
