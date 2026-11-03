"""Real CPU-tensor regressions; runnable in the SAM3 venv without pytest."""

import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from ops import sam3_api as sam


class RefineInferenceContextTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.assertFalse(torch.cuda.is_initialized())
        self.encoder = torch.nn.Linear(4, 2)
        self.grounder = torch.nn.Linear(2, 1)
        with torch.inference_mode():
            self.cached_features = torch.ones(1, 4)
            self.cached_language = torch.ones(1, 2)
        self.state = {"backbone_out": {"language_features": self.cached_language}}
        self.calls = []
        self.modes = []
        self.processor = SimpleNamespace(
            device="cpu",
            model=SimpleNamespace(backbone=SimpleNamespace(forward_text=self._encode)),
            add_geometric_prompt=self._ground,
            set_text_prompt=self._forbid_redundant_grounding,
        )

    def tearDown(self):
        self.assertFalse(self.torch.cuda.is_initialized())

    def _record(self, stage):
        self.calls.append(stage)
        self.modes.append((
            stage,
            self.torch.is_inference_mode_enabled(),
            self.torch.is_grad_enabled(),
            threading.get_ident(),
        ))

    def _encode(self, text, *, device):
        self._record("text")
        self.assertEqual(text, ["pistol"])
        self.assertEqual(device, "cpu")
        return {"language_features": self.encoder(self.cached_features)}

    def _ground(self, *, box, label, state):
        self._record("grounding")
        self.assertEqual(box, [0.5, 0.5, 0.2, 0.3])
        self.assertTrue(label)
        self.assertIs(state, self.state)
        return self.grounder(state["backbone_out"]["language_features"])

    def _forbid_redundant_grounding(self, *args, **kwargs):
        self.fail("set_text_prompt would restore the redundant grounding forward")

    def _run(self, target="pistol"):
        return sam._run_refine_prompt(
            self.processor, self.state, [0.5, 0.5, 0.2, 0.3], target
        )

    def _assert_inference_only(self):
        self.assertTrue(self.modes)
        for stage, inference, grad, _ in self.modes:
            with self.subTest(stage=stage):
                self.assertTrue(inference)
                self.assertFalse(grad)

    def _current_modes(self):
        return self.torch.is_grad_enabled(), self.torch.is_inference_mode_enabled()

    def test_unguarded_control_reproduces_the_reported_error(self):
        with self.torch.enable_grad():
            with self.assertRaisesRegex(
                RuntimeError, "Inference tensors cannot be saved for backward"
            ):
                self.encoder(self.cached_features)

    def test_text_forward_and_grounding_are_inference_only(self):
        with self.torch.enable_grad():
            result = self._run()
            self.assertEqual(self._current_modes(), (True, False))
        self.assertEqual(tuple(result.shape), (1, 1))
        self.assertFalse(result.requires_grad)
        self.assertEqual(self.calls, ["text", "grounding"])
        self._assert_inference_only()

    def test_empty_target_keeps_one_inference_only_grounding(self):
        result = self._run(target="")
        self.assertEqual(tuple(result.shape), (1, 1))
        self.assertEqual(self.calls, ["grounding"])
        self.assertIs(self.state["backbone_out"]["language_features"], self.cached_language)
        self._assert_inference_only()

    def test_cached_inference_features_can_be_reused(self):
        storage = self.cached_features.data_ptr()
        first = self._run()
        second = self._run()
        self.assertTrue(self.torch.equal(first, second))
        self.assertEqual(self.cached_features.data_ptr(), storage)
        self.assertEqual(self.calls, ["text", "grounding", "text", "grounding"])
        self._assert_inference_only()

    def test_guard_is_active_and_restored_in_worker_thread(self):
        caller_thread = threading.get_ident()
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(self._run).result(timeout=10)
            restored = pool.submit(self._current_modes).result(timeout=10)
        self.assertEqual(tuple(result.shape), (1, 1))
        self.assertEqual(restored, (True, False))
        self.assertTrue(all(mode[3] != caller_thread for mode in self.modes))
        self._assert_inference_only()

    def test_guard_does_not_depend_on_caller_thread_inference_mode(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.torch.inference_mode():
                result = pool.submit(self._run).result(timeout=10)
        self.assertEqual(tuple(result.shape), (1, 1))
        self._assert_inference_only()

    def test_async_refine_route_enters_guard_in_its_worker(self):
        caller_thread = threading.get_ident()

        def refine_locked(request):
            self._run()
            return {"ok": True}

        with patch.object(sam, "_refine_locked", side_effect=refine_locked):
            result = asyncio.run(sam.refine(sam.RefineRequest(
                image_path="unused-by-stub.png", regions=[]
            )))
        self.assertEqual(result, {"ok": True})
        self.assertTrue(all(mode[3] != caller_thread for mode in self.modes))
        self._assert_inference_only()

    def test_callers_no_grad_context_is_preserved(self):
        with self.torch.no_grad():
            self._run()
            self.assertEqual(self._current_modes(), (False, False))
        self._assert_inference_only()

    def test_callers_inference_mode_is_preserved(self):
        with self.torch.inference_mode():
            self._run()
            self.assertEqual(self._current_modes(), (False, True))
        self.assertEqual(self._current_modes(), (True, False))
        self._assert_inference_only()

    def test_text_failure_restores_the_callers_context(self):
        def fail_text(*args, **kwargs):
            self._record("text-error")
            raise ValueError("intentional text failure")

        with patch.object(self.processor.model.backbone, "forward_text", fail_text):
            with self.torch.enable_grad():
                with self.assertRaisesRegex(ValueError, "intentional text failure"):
                    self._run()
                self.assertEqual(self._current_modes(), (True, False))
        self._assert_inference_only()

    def test_grounding_failure_restores_the_callers_context(self):
        def fail_grounding(**kwargs):
            self._record("grounding-error")
            raise ValueError("intentional grounding failure")

        with patch.object(self.processor, "add_geometric_prompt", fail_grounding):
            with self.assertRaisesRegex(ValueError, "intentional grounding failure"):
                self._run()
        self.assertEqual(self._current_modes(), (True, False))
        self._assert_inference_only()

    def test_failure_does_not_leak_inference_mode_into_the_worker(self):
        def fail_text(*args, **kwargs):
            self._record("text-error")
            raise ValueError("intentional worker failure")

        with patch.object(self.processor.model.backbone, "forward_text", fail_text):
            with ThreadPoolExecutor(max_workers=1) as pool:
                with self.assertRaisesRegex(ValueError, "intentional worker failure"):
                    pool.submit(self._run).result(timeout=10)
                restored = pool.submit(self._current_modes).result(timeout=10)
        self.assertEqual(restored, (True, False))
        self._assert_inference_only()

    def test_outer_cpu_bf16_autocast_is_preserved(self):
        with self.torch.autocast(device_type="cpu", dtype=self.torch.bfloat16):
            result = self._run()
            self.assertTrue(self.torch.is_autocast_enabled("cpu"))
        self.assertEqual(result.dtype, self.torch.bfloat16)
        self._assert_inference_only()


if __name__ == "__main__":
    unittest.main()
