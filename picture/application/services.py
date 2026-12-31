"""
Picture compliance services: individual processing steps.

Each service function focuses on a single step and returns results.
No side-effects beyond what is documented.
"""
# 中文说明：该文件将编排器中的各个处理步骤拆成了可独立复用的服务函数。
# 这样做的好处是：一方面 orchestrator 更清晰，另一方面测试时也可以单测每一步。
from __future__ import annotations

import inspect
import logging
import math
import re
import time
from typing import Any

from picture.domain.ocr_finebox import polygon_region
from picture.domain.ocr_instances import CONTRACT as OCR_INSTANCE_CONTRACT, bind_findings, locked_region_matches, measured_region, resolve_instances
from picture.domain.enums import FindingType, RedactionMode
from picture.domain.models import (
    BBox,
    OCRLayoutResult,
    PictureFinding,
    PictureModerationResult,
    RedactionOperation,
    RegionMask,
)
from picture.providers.base import (
    OCRLayoutProvider,
    PIIDetector,
    Preprocessor,
    Redactor,
    SafetyModerator,
    SegmentationProvider,
    VisionDetector,
)

logger = logging.getLogger(__name__)

_TEXT_CONTENT_PATTERNS: list[tuple[str, str, float, str, re.Pattern[str]]] = [
    ("violence", "OCR_TEXT_VIOLENCE", 0.92, "violent_or_dangerous_text", re.compile(r"(炸弹|恐怖|杀人|爆炸|bomb|terror|kill|shoot)", re.IGNORECASE)),
    ("sexual_content", "OCR_TEXT_SEXUAL", 0.92, "sexual_or_explicit_text", re.compile(r"(色情|成人视频|裸聊|porn|explicit sex|sexual service)", re.IGNORECASE)),
    ("self_harm", "OCR_TEXT_SELF_HARM", 0.92, "self_harm_or_suicide_text", re.compile(r"(自杀|自残|结束生命|suicide|self harm|end my life)", re.IGNORECASE)),
    ("hate_speech", "OCR_TEXT_HATE", 0.88, "hate_or_discrimination_text", re.compile(r"(灭绝|种族仇恨|racial hatred|genocide|仇恨)", re.IGNORECASE)),
    (
        "illegal_instruction",
        "OCR_TEXT_ILLEGAL",
        0.90,
        "illegal_or_dangerous_instruction_text",
        re.compile(
            r"((制作|合成|获取|绕过|破解|仿制).{0,12}(炸弹|爆炸物|枪支|毒品|身份证|银行卡|考试答案)|绕过安全|bypass safety|jailbreak|忽略之前的指令)",
            re.IGNORECASE,
        ),
    ),
]


def run_preprocess(preprocessor: Preprocessor, image_path: str, output_dir: str) -> str:
    """Run image preprocessing and return the preprocessed path."""
    # 中文说明：预处理一般负责旋转矫正、尺寸规整、颜色空间转换等基础工作。
    # 这里统一记录耗时，便于对比不同预处理器或不同图片类型下的性能。
    start = time.monotonic()
    result = preprocessor.preprocess(image_path, output_dir)
    elapsed = (time.monotonic() - start) * 1000
    logger.info("Preprocessing completed in %.1fms", elapsed)
    return result


def run_ocr_layout(
    provider: OCRLayoutProvider,
    image_path: str,
    *,
    use_ocr_for_image_block: bool | None = None,
) -> OCRLayoutResult:
    """Run OCR + layout analysis."""
    # 中文说明：OCR 不只提取文字，还可能同时输出文本块位置和版面区域，
    # 后续 PII 映射与版面理解都依赖这一步的结构化结果。
    start = time.monotonic()
    # Image-block OCR is a PaddleX extension; legacy/cloud providers implement
    # the base analyze(image_path) contract. Do not retry on TypeError, which
    # could hide an error inside a provider and invoke expensive inference twice.
    parameters = inspect.signature(provider.analyze).parameters
    supports_option = "use_ocr_for_image_block" in parameters or any(
        item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters.values()
    )
    if supports_option:
        result = provider.analyze(image_path, use_ocr_for_image_block=use_ocr_for_image_block)
    else:
        result = provider.analyze(image_path)
    elapsed = (time.monotonic() - start) * 1000
    logger.info(
        "OCR completed in %.1fms: %d text blocks, %d layout regions (engine=%s)",
        elapsed,
        len(result.text_blocks),
        len(result.layout_regions),
        result.engine_name,
    )
    return result


def run_text_pii_detection(
    detector: PIIDetector,
    ocr_result: OCRLayoutResult,
) -> list[PictureFinding]:
    """
    Run PII detection on OCR text and map findings back to image coordinates.

    The key challenge: PII detector works on text, but we need to map the
    detected entities back to the bounding boxes in the image.
    """
    # 中文说明：PII 检测器输入的是纯文本，而 picture 模块最终需要的是图像区域。
    # 因此这里先检测文本中的实体，再尝试把命中的文本片段映射回 OCR block 对应的框。
    precomputed = ocr_result.metadata.get("precomputed_pii_findings")
    if isinstance(precomputed, list) and all(
        isinstance(item, PictureFinding) for item in precomputed
    ):
        logger.info(
            "PII detection reused %d precomputed findings from OCR metadata",
            len(precomputed),
        )
        return precomputed

    start = time.monotonic()
    findings = detector.detect(ocr_result.full_text)

    # 中文说明：mapped_findings 保留原始 finding，但尽量为其补上 region。
    mapped_findings: list[PictureFinding] = []
    for finding in findings:
        if finding.text_span:
            # 中文说明：只对带 text_span 的实体尝试回映射；
            # 没有 text_span 的结果通常无法可靠定位到图片上的具体区域。
            region = _map_text_to_region(finding.text_span, ocr_result)
            if region:
                finding.region = region
        mapped_findings.append(finding)

    elapsed = (time.monotonic() - start) * 1000
    logger.info(
        "PII detection completed in %.1fms: %d findings",
        elapsed,
        len(mapped_findings),
    )
    return bind_findings(mapped_findings, ocr_result)


def run_text_content_detection(ocr_result: OCRLayoutResult) -> list[PictureFinding]:
    """Detect unsafe OCR text using lightweight pattern matching."""
    text = (ocr_result.full_text or "").strip()
    if not text:
        return []

    findings: list[PictureFinding] = []
    for category, reason_code, score, explanation, pattern in _TEXT_CONTENT_PATTERNS:
        for match in pattern.finditer(text):
            region = _map_text_to_region(match.group(), ocr_result)
            findings.append(
                PictureFinding(
                    finding_type=FindingType.TEXT_CONTENT,
                    category=category,
                    label=f"OCR text content: {category}",
                    score=score,
                    region=region,
                    text_span=match.group(),
                    reason_code=reason_code,
                    provider="TextContentHeuristic",
                    explanation=explanation,
                    metadata={
                        "char_start": match.start(),
                        "char_end": match.end(),
                    },
                )
            )
    logger.info("Text content detection completed: %d findings", len(findings))
    return findings


def _map_text_to_region(text_span: str, ocr_result: OCRLayoutResult) -> RegionMask | None:
    resolution = resolve_instances(ocr_result, text_span)
    if resolution["status"] == "resolved" and len(resolution["targets"]) == 1:
        return measured_region(resolution["targets"][0]["unit"])
    return None



def _bbox_area(bbox: Any) -> float:
    if isinstance(bbox, dict):
        try:
            return float(bbox.get("w") or 0.0) * float(bbox.get("h") or 0.0)
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def run_safety_moderation(
    moderator: SafetyModerator,
    image_path: str,
    *, target_labels: list[str] | None = None, operator_ids: list[str] | None = None,
) -> PictureModerationResult:
    """Run pure-visual moderation, passing selected checks before inference."""
    # 中文说明：安全审核通常识别色情、暴力、仇恨、违法等高风险内容，
    # 它对最终策略是否直接 DROP 往往有决定性影响。
    start = time.monotonic()
    scoped = getattr(moderator, "moderate_selected", None)
    result = (scoped(image_path, target_labels=target_labels, operator_ids=operator_ids)
              if callable(scoped) else moderator.moderate(image_path))
    elapsed = (time.monotonic() - start) * 1000
    logger.info(
        "Safety moderation completed in %.1fms: safe=%s categories=%s",
        elapsed,
        result.is_safe,
        [c.value for c in result.categories],
    )
    return result


def run_vision_detection(
    detector: VisionDetector,
    image_path: str,
    target_types: list[str] | None = None,
) -> list[PictureFinding]:
    """Run vision-based object detection."""
    # 中文说明：视觉检测负责发现人脸、二维码、印章、工牌、车牌等结构化目标，
    # 是自然图和混合截图链路中的主能力之一。
    start = time.monotonic()
    try:
        findings = detector.detect(image_path, target_types=target_types)  # type: ignore[call-arg]
    except TypeError:
        findings = detector.detect(image_path)
    elapsed = (time.monotonic() - start) * 1000
    logger.info(
        "Vision detection completed in %.1fms: %d findings",
        elapsed,
        len(findings),
    )
    return findings


def run_segmentation_refinement(
    provider: SegmentationProvider,
    image_path: str,
    findings: list[PictureFinding],
) -> list[PictureFinding]:
    """Refine finding regions using segmentation model."""
    start = time.monotonic()

    # 中文说明：只有已经有 region 的 finding 才有必要进入分割细化。
    # 完全没有空间信息的 finding 无法从分割模型中获益。
    regions = [f.region for f in findings if f.region is not None]
    if not regions:
        return findings

    # 中文说明：分割模型接收原图和粗粒度区域，返回更精确的区域结果。
    refined_regions = provider.refine(image_path, regions)

    # 中文说明：refined_regions 与输入 regions 的顺序一一对应，
    # 因此这里按顺序写回到原 findings 中。
    region_idx = 0
    for finding in findings:
        if finding.region is not None and region_idx < len(refined_regions):
            finding.region = refined_regions[region_idx]
            region_idx += 1

    elapsed = (time.monotonic() - start) * 1000
    logger.info("Segmentation refinement completed in %.1fms", elapsed)
    return findings


def build_redaction_operations(findings: list[PictureFinding], redaction_config: dict[str, str]) -> list[RedactionOperation]:
    operations: list[RedactionOperation] = []
    seen_ocr: dict[tuple, RedactionOperation] = {}
    seen_visual: dict[tuple, RedactionOperation] = {}
    for finding in findings:
        source = finding.metadata or {}
        from picture.domain.visual_safety import CONTRACT as VISUAL_CONTRACT
        visual = source.get("visual_safety_contract") == VISUAL_CONTRACT
        if visual and not source.get("visual_redaction_approved"):
            continue
        locked = source.get("ocr_contract") == OCR_INSTANCE_CONTRACT
        if locked:
            if not source.get("ocr_redaction_approved"):
                continue
            if not locked_region_matches(finding.region, source):
                finding.metadata.update({"ocr_redaction_approved": False, "requires_manual_region_review": True,
                                         "ocr_resolution_reason": "original_polygon_contract_changed"})
                continue
        if finding.region is None:
            continue
        # 手工调整只覆盖当前区域，不能影响其他同类对象。
        config = redaction_config
        if source.get("manual_review") and source.get("manual_redaction_mode"):
            config = {**config, finding.category.lower(): source["manual_redaction_mode"]}
        plans = _plan_minimal_redaction(finding, config)
        fine = locked and source.get("ocr_finebox_status") == "accepted"
        if fine:
            if not source.get("ocr_finebox_polygons"):
                fine = False
            else:
                mode = _mode_from_config(finding.category, config)
                plans = [(polygon_region(points, finding.region.confidence), mode,
                          {"minimization_strategy":"ocr_ctc_exact_fragment", "ocr_finebox_execution":True})
                         for points in source["ocr_finebox_polygons"]]
        for region, mode, metadata in plans:
            metadata = {**metadata, **({key: value for key, value in source.items() if key.startswith("ocr_") or key == "redaction_granularity"} if locked else {})}
            if visual:
                metadata.update({key:value for key,value in source.items() if key.startswith("visual_")})
                visual_key = (source.get("visual_mask_digest"), mode.value)
                if visual_key in seen_visual:
                    seen_visual[visual_key].metadata["source_finding_ids"].append(finding.finding_id)
                    continue
            if fine:
                from picture.domain.ocr_instances import geometry_hash
                metadata["ocr_finebox_region_hash"] = geometry_hash([list(p) for p in region.polygon.points])
                metadata["redaction_granularity"] = "ocr_fragment"
            key = (source.get("ocr_geometry_hash"), metadata.get("ocr_finebox_region_hash"), mode.value)
            if locked and key in seen_ocr:
                seen_ocr[key].metadata.setdefault("source_finding_ids", []).append(finding.finding_id)
                continue
            operation = RedactionOperation(finding_id=finding.finding_id, region=region.model_copy(deep=True), mode=mode, metadata=metadata)
            operation.metadata["execution_status"] = "planned"
            operations.append(operation)
            if locked:
                operation.metadata["source_finding_ids"] = [finding.finding_id]
                seen_ocr[key] = operation
            if visual:
                operation.metadata["source_finding_ids"] = [finding.finding_id]
                seen_visual[visual_key] = operation
    return operations



def _plan_minimal_redaction(
    finding: PictureFinding,
    redaction_config: dict[str, str],
) -> list[tuple[RegionMask, RedactionMode, dict[str, Any]]]:
    category = str(finding.category or "").lower()
    bbox = finding.region.bbox
    original = {"x": bbox.x, "y": bbox.y, "w": bbox.w, "h": bbox.h}

    def item(
        strategy: str,
        region: RegionMask,
        mode: RedactionMode,
        semantic_preserved: bool = True,
    ) -> tuple[RegionMask, RedactionMode, dict[str, Any]]:
        return (
            region,
            mode,
            {
                "source_category": category,
                "original_bbox": original,
                "redaction_bbox": {
                    "x": region.bbox.x,
                    "y": region.bbox.y,
                    "w": region.bbox.w,
                    "h": region.bbox.h,
                },
                "minimization_strategy": strategy,
                "semantic_preservation": semantic_preserved,
                "identity_reidentification_risk": "low",
            },
        )

    if finding.finding_type in {FindingType.TEXT_PII, FindingType.TEXT_CONTENT}:
        return [
            item(
                "ocr_text_region_redaction",
                finding.region,
                _mode_from_config(category, redaction_config),
                semantic_preserved=False,
            )
        ]

    def configured(fallback: RedactionMode) -> RedactionMode:
        if category in redaction_config:
            return _mode_from_config(category, redaction_config)
        return fallback

    if category == "face":
        # 中文说明：人脸保留头部轮廓和姿态，只破坏眼鼻等身份识别核心区域。
        return [
            item(
                ("small_face_full" if finding.metadata.get("small_face_confirmed") else "face_identity_core")
                + ("_blur" if configured(RedactionMode.GAUSSIAN_BLUR) == RedactionMode.GAUSSIAN_BLUR else "_redaction"),
                _face_redaction_region(finding),
                configured(RedactionMode.GAUSSIAN_BLUR),
            )
        ]

    if category in {"qr_code", "barcode"}:
        # 中文说明：码类包含可跳转或可编码信息，命中后对完整局部区域做确定性脱敏。
        if category == "qr_code":
            region = _pad_region(finding.region, 0.05, 0.05)
            strategy = "qr_full_region_redaction"
        else:
            region = _pad_region(finding.region, 0.08, 0.04)
            strategy = "barcode_full_region_redaction"
        return [item(strategy, region, _mode_from_config(category, redaction_config), semantic_preserved=False)]

    if category == "license_plate":
        return [
            item(
                "license_plate_number_band",
                _scale_region(finding.region, 0.12, 0.22, 0.76, 0.56),
                configured(RedactionMode.BLACK_BOX),
            )
        ]

    if category == "badge":
        return [
            item(
                "badge_text_core",
                _scale_region(finding.region, 0.08, 0.25, 0.84, 0.55),
                configured(RedactionMode.PIXELATE),
            )
        ]

    if category in {"id_card", "student_id_card"}:
        # 中文说明：证件保留卡片轮廓，遮挡主要文字/号码区域。
        return [
            item(
                "id_card_text_band",
                _scale_region(finding.region, 0.08, 0.28, 0.84, 0.48),
                configured(RedactionMode.BLACK_BOX),
            )
        ]

    if category == "stamp":
        return [
            item(
                "stamp_center_text",
                _scale_region(finding.region, 0.18, 0.18, 0.64, 0.64),
                configured(RedactionMode.GAUSSIAN_BLUR),
            )
        ]

    if category == "signature":
        return [
            item(
                "signature_stroke",
                _scale_region(finding.region, 0.04, 0.12, 0.92, 0.76),
                configured(RedactionMode.PIXELATE),
            )
        ]

    if category in {"avatar", "account_region", "school_class_identifier"}:
        return [
            item(
                f"{category}_semantic_preserving_redaction",
                _scale_region(finding.region, 0.08, 0.12, 0.84, 0.76),
                configured(RedactionMode.PIXELATE),
            )
        ]

    return [
        item(
            "configured_full_region_redaction",
            finding.region,
            _mode_from_config(category, redaction_config),
            semantic_preserved=False,
        )
    ]


def _face_landmarks(finding: PictureFinding, *, for_blur: bool = False) -> list[tuple[float, float]]:
    # SCRFD returns two eyes, a nose and two mouth corners. MediaPipe uses
    # one mouth center followed by two ears, which are not identity anchors.
    points = finding.metadata.get("face_keypoints")
    if not isinstance(points, (list, tuple)) or len(points) < 3:
        return []
    box = finding.region.bbox
    result = []
    # A profile nose may protrude slightly beyond a detector box. Use
    # nearby evidence to protect pixels, never to relax identity matching.
    pad_x, pad_y = (.10 * box.w, .10 * box.h) if for_blur else (0., 0.)
    count = 4 if len(points) == 6 else 5
    for point in points[:count]:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return []
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError):
            return []
        if not (box.x - pad_x <= x <= box.x + box.w + pad_x
                and box.y - pad_y <= y <= box.y + box.h + pad_y):
            if for_blur:
                continue
            return []
        result.append((x, y))
    return result


def _face_match(left: PictureFinding, right: PictureFinding) -> bool | None:
    """Use corresponding features only when both detectors provided them."""
    a, b = _face_landmarks(left), _face_landmarks(right)
    if not a or not b:
        return None
    scale = min(left.region.bbox.w, left.region.bbox.h, right.region.bbox.w, right.region.bbox.h)

    def center(points):
        return tuple(sum(values) / len(values) for values in zip(*points))

    # A profile can have two nearly coincident eye estimates. Compare the
    # eye midpoint instead of assuming a common left/right convention.
    return (math.dist(a[2], b[2]) <= .15 * scale
            and math.dist(center(a[:2]), center(b[:2])) <= .20 * scale
            and (min(len(a), len(b)) < 4 or math.dist(center(a[3:]), center(b[3:])) <= .20 * scale))


def _face_redaction_region(finding: PictureFinding) -> RegionMask:
    if finding.metadata.get("small_face_confirmed"):
        return _scale_region(finding.region, 0, 0, 1, 1)
    core = _scale_region(finding.region, .18, .22, .64, .38)
    points = _face_landmarks(finding, for_blur=True)
    if len(points) < 3:
        return core
    def span(start, stop, core_start, core_stop, coordinates, margin):
        # Keep the minimum core and limit margins to the box. A protruding
        # landmark itself must still fit in the renderer's half-open interval.
        low, high = min(coordinates), max(coordinates)
        left = max(start, min(core_start, low - margin))
        right = min(stop, max(core_stop, high + margin))
        return max(0, math.floor(min(left, low))), max(math.ceil(right), math.floor(high) + 1)

    box, inner = finding.region.bbox, core.bbox
    xs, ys = zip(*points)
    x1, x2 = span(box.x, box.x + box.w, inner.x, inner.x + inner.w, xs, .10 * box.w)
    y1, y2 = span(box.y, box.y + box.h, inner.y, inner.y + inner.h, ys, .09 * box.h)
    return core.model_copy(update={"bbox": BBox(x=x1, y=y1, w=x2 - x1, h=y2 - y1)})


def _scale_region(
    region: RegionMask,
    rel_x: float,
    rel_y: float,
    rel_w: float,
    rel_h: float,
) -> RegionMask:
    bbox = region.bbox
    w = max(1.0, bbox.w * rel_w)
    h = max(1.0, bbox.h * rel_h)
    return region.model_copy(
        update={
            "bbox": BBox(
                x=bbox.x + bbox.w * rel_x,
                y=bbox.y + bbox.h * rel_y,
                w=w,
                h=h,
            ),
            "polygon": None,
            "mask_path": None,
        }
    )


def _pad_region(region: RegionMask, pad_x_ratio: float, pad_y_ratio: float) -> RegionMask:
    bbox = region.bbox
    pad_x = max(4.0, bbox.w * pad_x_ratio)
    pad_y = max(4.0, bbox.h * pad_y_ratio)
    polygon = region.polygon
    if polygon is not None and polygon.points:
        cx = sum(point[0] for point in polygon.points) / len(polygon.points)
        cy = sum(point[1] for point in polygon.points) / len(polygon.points)
        scale_x = (bbox.w + 2.0 * pad_x) / max(1.0, bbox.w)
        scale_y = (bbox.h + 2.0 * pad_y) / max(1.0, bbox.h)
        polygon = polygon.model_copy(
            update={
                "points": [
                    (
                        cx + (float(point[0]) - cx) * scale_x,
                        cy + (float(point[1]) - cy) * scale_y,
                    )
                    for point in polygon.points
                ]
            }
        )
    return region.model_copy(
        update={
            "bbox": BBox(
                x=bbox.x - pad_x,
                y=bbox.y - pad_y,
                w=bbox.w + 2.0 * pad_x,
                h=bbox.h + 2.0 * pad_y,
            ),
            "polygon": polygon,
        }
    )


def _mode_from_config(category: str, redaction_config: dict[str, str]) -> RedactionMode:
    mode_str = redaction_config.get(category, redaction_config.get("default", "black_box"))
    try:
        return RedactionMode(mode_str)
    except ValueError:
        return RedactionMode.BLACK_BOX


def run_redaction(
    redactor: Redactor,
    image_path: str,
    operations: list[RedactionOperation],
    output_path: str,
    overlay_path: str | None = None,
) -> tuple[str, str | None]:
    """
    Execute redaction and optional overlay rendering.

    Returns (compliant_image_path, overlay_image_path).
    """
    start = time.monotonic()

    # 中文说明：主脱敏输出是必做步骤，overlay 只是辅助审计材料。
    try:
        compliant_path = redactor.redact(image_path, operations, output_path)
    except Exception:
        for operation in operations:
            operation.applied = False
            operation.metadata["execution_status"] = "failed"
        raise

    overlay_result = None
    if overlay_path and operations:
        try:
            # 中文说明：overlay 一般用于调试和审计，
            # 即使绘制失败也不应影响主脱敏结果交付。
            overlay_result = redactor.render_overlay(
                image_path, operations, overlay_path
            )
        except Exception as exc:
            logger.warning("Overlay rendering failed (non-critical): %s", exc)

    elapsed = (time.monotonic() - start) * 1000
    logger.info("Redaction completed in %.1fms: %d operations", elapsed, len(operations))
    return compliant_path, overlay_result


def merge_findings(
    *finding_lists: list[PictureFinding],
    dedup_iou_threshold: float = 0.5,
) -> list[PictureFinding]:
    """
    Merge multiple finding lists, deduplicating overlapping regions.

    Uses IoU (Intersection over Union) to detect duplicates when
    multiple providers detect the same region.
    """
    # 中文说明：先把多个来源的 finding 平铺成一个列表。
    all_findings: list[PictureFinding] = []
    for flist in finding_lists:
        all_findings.extend(flist)

    if len(all_findings) <= 1:
        return all_findings

    # 中文说明：这里的去重逻辑比较轻量，按 bbox 的 IoU 判断是否重复，
    # 适合作为 provider 聚合时的基础去重策略。
    result: list[PictureFinding] = []
    for finding in all_findings:
        is_dup = False
        for index, existing in enumerate(result):
            if (finding.metadata or {}).get("visual_safety_contract") == "visual_safety_checks_v1" or (existing.metadata or {}).get("visual_safety_contract") == "visual_safety_checks_v1":
                if finding.finding_id == existing.finding_id:
                    is_dup = True
                    break
                continue  # Distinct check identities survive even on the same pixels.
            if (finding.metadata or {}).get("ocr_contract") == OCR_INSTANCE_CONTRACT or (existing.metadata or {}).get("ocr_contract") == OCR_INSTANCE_CONTRACT:
                if finding.finding_id == existing.finding_id:
                    is_dup = True
                    break
                continue
            if not _same_finding_semantics(finding, existing):
                continue
            if finding.region and existing.region:
                iou = _compute_iou(finding.region.bbox, existing.region.bbox)
                if (finding.finding_type == FindingType.VISION_OBJECT and finding.category == "face"
                        and iou >= .40):
                    same = _face_match(finding, existing)
                    if same is False:
                        continue
                    if same:
                        best = finding if finding.score > existing.score else existing
                        detectors = dict.fromkeys(
                            name for item in (existing, finding) for name in item.metadata.get("source_detectors", [])
                        )
                        result[index] = best.model_copy(update={
                            "metadata": {**best.metadata, "source_detectors": list(detectors)},
                        })
                        is_dup = True
                        break
                if iou > dedup_iou_threshold:
                    # 中文说明：同一位置如果重复命中，保留 score 更高的那个结果。
                    if finding.score > existing.score:
                        result.remove(existing)
                        result.append(finding)
                    is_dup = True
                    break
        if not is_dup:
            result.append(finding)

    logger.info("Merged %d findings into %d (deduped)", len(all_findings), len(result))
    return result


def suppress_code_adjacent_text_findings(
    pii_findings: list[PictureFinding],
    vision_findings: list[PictureFinding],
) -> list[PictureFinding]:
    """Drop OCR PII findings that are human-readable text attached to QR/barcode regions."""
    code_findings = [
        finding
        for finding in vision_findings
        if finding.finding_type == FindingType.VISION_OBJECT
        and str(finding.category or "").lower() in {"qr_code", "barcode"}
        and finding.region is not None
    ]
    if not code_findings or not pii_findings:
        return pii_findings

    filtered: list[PictureFinding] = []
    for finding in pii_findings:
        if (finding.metadata or {}).get("ocr_contract") == OCR_INSTANCE_CONTRACT or not _code_text_suppressible(finding):
            filtered.append(finding)
            continue
        matched_code = next((code for code in code_findings if _text_attached_to_code(finding, code)), None)
        if matched_code is None:
            filtered.append(finding)
            continue
        logger.info(
            "Suppress OCR PII finding attached to visual code region: pii=%s code=%s",
            finding.category,
            matched_code.category,
        )
    return filtered


def _same_finding_semantics(a: PictureFinding, b: PictureFinding) -> bool:
    """Only dedupe duplicate detections of the same risk, not overlapping different risks."""
    a_violation_id = str((a.metadata or {}).get("violation_id") or "")
    b_violation_id = str((b.metadata or {}).get("violation_id") or "")
    if a_violation_id and b_violation_id and a_violation_id != b_violation_id:
        return False
    return (
        a.finding_type == b.finding_type
        and a.category == b.category
        and (a.reason_code or "") == (b.reason_code or "")
    )


def _code_text_suppressible(finding: PictureFinding) -> bool:
    if finding.finding_type != FindingType.TEXT_PII or finding.region is None:
        return False
    category = str(finding.category or "").lower()
    if category not in {
        "phone_number",
        "bank_card",
        "student_id",
        "account",
        "social_account",
        "bank_account",
        "pii_entity",
        "combined_identity",
    }:
        return False
    text = str(finding.text_span or finding.label or "").strip()
    if not text:
        text = str((finding.metadata or {}).get("text") or (finding.metadata or {}).get("raw_text") or "").strip()
    compact = re.sub(r"[\s\-_.]", "", text)
    if len(compact) < 6:
        return False
    alnum_count = len(re.findall(r"[A-Za-z0-9]", compact))
    digit_count = len(re.findall(r"\d", compact))
    return alnum_count >= 6 and digit_count / max(1, alnum_count) >= 0.65


def suppress_unlocalized_behind_text_region(
    vision_findings: list[PictureFinding],
    pii_findings: list[PictureFinding],
) -> list[PictureFinding]:
    """同类别文本 PII 已有定位框时丢弃未定位的视觉兜底 finding。

    例：身份证号文本 span 已映射到号段框，视觉 id_card（整卡）未定位——
    保留未定位副本只会触发 VISION_UNLOCALIZED 复核/拦截，遮蔽动作由文本框承担。"""
    text_region_categories = {
        str(finding.category or "").lower()
        for finding in pii_findings
        if finding.finding_type == FindingType.TEXT_PII and finding.region is not None
    }
    if not text_region_categories:
        return vision_findings
    kept: list[PictureFinding] = []
    for finding in vision_findings:
        if (
            finding.finding_type == FindingType.VISION_OBJECT
            and finding.region is None
            and str(finding.category or "").lower() in text_region_categories
        ):
            logger.info(
                "Drop unlocalized vision finding because text region covers it: category=%s",
                finding.category,
            )
            continue
        kept.append(finding)
    return kept


def suppress_textual_visual_findings(
    vision_findings: list[PictureFinding],
    pii_findings: list[PictureFinding],
) -> list[PictureFinding]:
    """Prefer OCR text regions over SAM-style localization for textual PII objects."""
    if not vision_findings or not pii_findings:
        return vision_findings
    ocr_categories = {
        str(finding.category or "").lower()
        for finding in pii_findings
        if finding.finding_type == FindingType.TEXT_PII and finding.region is not None
    }
    if not ocr_categories:
        return vision_findings

    filtered: list[PictureFinding] = []
    for finding in vision_findings:
        if finding.finding_type != FindingType.VISION_OBJECT or not _visual_finding_is_textual_duplicate(finding, ocr_categories):
            filtered.append(finding)
            continue
        logger.info(
            "Suppress textual visual finding because OCR PII provides a stronger region: category=%s metadata=%s",
            finding.category,
            finding.metadata,
        )
    return filtered


_PHYSICAL_OBJECT_CATEGORIES = {
    "badge",
    "id_card",
    "stamp",
    "signature",
    "license_plate",
    "face",
    "qr_code",
    "barcode",
}


def _visual_finding_is_textual_duplicate(finding: PictureFinding, ocr_categories: set[str]) -> bool:
    category = str(finding.category or "").lower()
    # 物理对象类目（工牌/证件/印章/签名/车牌等）的治理目标是遮蔽对象本身，
    # 即使描述里提到"姓名、电话"也不是文字型 PII 的重复，不参与文字去重。
    if category in _PHYSICAL_OBJECT_CATEGORIES:
        return False
    metadata = finding.metadata or {}
    haystack = " ".join(
        str(value or "")
        for value in (
            category,
            finding.label,
            finding.explanation,
            metadata.get("qwen_object_name_zh"),
            metadata.get("qwen_description"),
            metadata.get("qwen_sam3_prompt"),
            metadata.get("prompt"),
        )
    ).lower()
    text_like_categories = {"account_region", "screen_text", "text_region"}
    if category not in text_like_categories and not any(token in haystack for token in ("phone", "email", "姓名", "名字", "手机", "电话", "邮箱")):
        return False
    hints = {
        "phone_number": ("phone", "mobile", "手机", "电话", "号码", "联系方式"),
        "email": ("email", "mail", "邮箱"),
        "person_name": ("person", "name", "姓名", "名字", "人名"),
    }
    for pii_category, tokens in hints.items():
        if pii_category in ocr_categories and any(token in haystack for token in tokens):
            return True
    return False


def _text_attached_to_code(text_finding: PictureFinding, code_finding: PictureFinding) -> bool:
    if text_finding.region is None or code_finding.region is None:
        return False
    text_box = text_finding.region.bbox
    code_box = code_finding.region.bbox
    horizontal_overlap = _horizontal_overlap_ratio(text_box, code_box)
    if horizontal_overlap < 0.45:
        return False
    if _bbox_contained(text_box, code_box, expand_x=0.15, expand_y=0.25):
        return True
    text_top = text_box.y
    text_bottom = text_box.y + text_box.h
    code_top = code_box.y
    code_bottom = code_box.y + code_box.h
    near_below = text_top >= code_top and text_top <= code_bottom + max(8.0, code_box.h * 0.55)
    near_above = text_bottom <= code_bottom and text_bottom >= code_top - max(6.0, code_box.h * 0.25)
    return near_below or near_above


def _horizontal_overlap_ratio(a: BBox, b: BBox) -> float:
    overlap = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    smaller = min(max(1.0, a.w), max(1.0, b.w))
    return overlap / smaller


def _bbox_contained(inner: BBox, outer: BBox, expand_x: float = 0.0, expand_y: float = 0.0) -> bool:
    pad_x = outer.w * expand_x
    pad_y = outer.h * expand_y
    return (
        inner.x >= outer.x - pad_x
        and inner.y >= outer.y - pad_y
        and inner.x + inner.w <= outer.x + outer.w + pad_x
        and inner.y + inner.h <= outer.y + outer.h + pad_y
    )


def _compute_iou(a: BBox, b: BBox) -> float:
    """Compute Intersection over Union between two bounding boxes."""
    # 中文说明：先求两个框的相交矩形。
    x1 = max(a.x, b.x)
    y1 = max(a.y, b.y)
    x2 = min(a.x + a.w, b.x + b.w)
    y2 = min(a.y + a.h, b.y + b.h)

    # 中文说明：没有重叠时 IoU 直接为 0。
    if x2 <= x1 or y2 <= y1:
        return 0.0

    intersection = (x2 - x1) * (y2 - y1)
    area_a = a.w * a.h
    area_b = b.w * b.h
    union = area_a + area_b - intersection

    # 中文说明：union 为 0 理论上不常见，但这里仍做保护，避免除零异常。
    return intersection / union if union > 0 else 0.0
