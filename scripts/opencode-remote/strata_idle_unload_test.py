"""Exercise the patched installed-source methods without starting any model.

Usage: python -I -B strata_idle_unload_test.py PATH/TO/serve/server.py
"""

import ast
import importlib.util
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from urllib.parse import urlsplit


spec = importlib.util.spec_from_file_location("idle_patch", Path(__file__).with_name("strata_idle_unload_patch.py"))
patch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patch)
SOURCE = Path(sys.argv.pop(1)).read_bytes()
PATCHED = patch.patched_bytes(SOURCE)
TREE = ast.parse(PATCHED)


class ModelBusy(Exception):
    pass


class EngineStuck(Exception):
    pass


service_ast = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == "Service")
methods = [n for n in service_ast.body if isinstance(n, ast.FunctionDef) and n.name in
           {"unload_if_idle", "reserve_inference", "release_inference", "load", "begin_drain", "wait_for_drain"}]
namespace = {"ModelBusy": ModelBusy, "EngineStuck": EngineStuck, "time": time}
exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])), "patched-service", "exec"), namespace)


class Engine:
    def __init__(self):
        self.loaded = True
        self.unloads = 0
        self.entered = threading.Event()
        self.release = None
        self.fail = False

    def alive(self):
        return self.loaded

    def restart(self):
        self.loaded = True

    def unload(self):
        self.unloads += 1
        self.entered.set()
        if self.release and not self.release.wait(2):
            raise RuntimeError("test teardown gate timed out")
        if self.fail:
            raise RuntimeError("simulated teardown failure")
        self.loaded = False


class Service:
    for _name in ("unload_if_idle", "reserve_inference", "release_inference", "load", "begin_drain", "wait_for_drain"):
        locals()[_name] = namespace[_name]

    def __init__(self):
        self.fifo = threading.Lock()
        self.status_lock = threading.Lock()
        self.admission_changed = threading.Condition(self.status_lock)
        self.admission_reserved = 0
        self.admission_rejected = 0
        self.status = {"busy": False, "queued": 0}
        self.live_reqs = {}
        self.active_cancels = set()
        self.draining = False
        self.engine = Engine()
        self.vision = Engine()
        self.vision_held = True
        self.cache_clears = 0
        self.orphan_releases = 0
        self.request_trace = SimpleNamespace()
        self.model = "local-test-model"

    def admission_limit(self):
        return 10

    def loaded(self):
        return self.engine.alive()

    def _vision_down(self):
        return False

    def ensure_loaded(self):
        self.engine.restart()

    def _clear_prompt_caches(self):
        self.cache_clears += 1

    def _release_orphan_encoder(self):
        self.orphan_releases += 1
        self.vision.unload()


# Extract the actual new branch, preserving its auth-adjacent source placement.
handler_ast = next(n for n in ast.walk(TREE) if isinstance(n, ast.ClassDef) and n.name == "Handler")
post_ast = next(n for n in handler_ast.body if isinstance(n, ast.FunctionDef) and n.name == "_post")
route = next(n for n in ast.walk(post_ast) if isinstance(n, ast.If) and
             ast.unparse(n.test) == "path == '/v1/unload-if-idle'")
route_func = ast.FunctionDef(name="guarded_route", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg=n) for n in
                            ["self", "svc", "req", "path"]], kwonlyargs=[], kw_defaults=[], defaults=[]),
                            body=[route], decorator_list=[])
route_globals = {"ModelBusy": ModelBusy, "urlsplit": urlsplit}
exec(compile(ast.fix_missing_locations(ast.Module(body=[route_func], type_ignores=[])), "patched-route", "exec"), route_globals)


class Handler:
    def __init__(self, allowed=True, path="/v1/unload-if-idle"):
        self.allowed = allowed
        self.path = path
        self.response = None

    def _own_page(self, message):
        return self.allowed

    def _json(self, status, body):
        self.response = (status, body)


class IdleGuardTests(unittest.TestCase):
    def test_known_source_patch_is_idempotent_and_unknown_versions_refused(self):
        self.assertEqual(patch.patched_bytes(PATCHED), PATCHED)
        self.assertEqual(patch.digest(patch.original_bytes(PATCHED)), patch.SOURCE_SHA256)
        with self.assertRaises(ValueError):
            patch.patched_bytes(PATCHED + b"\n# unreviewed update\n")
        with self.assertRaises(ValueError):
            patch.patched_bytes(b"# different Strata version\n")

    def test_backup_and_write_on_a_temporary_copy_only(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "server.py"
            original = patch.original_bytes(SOURCE)
            target.write_bytes(original)
            backup = patch.apply_patch(target)
            self.assertEqual(backup.read_bytes(), original)
            self.assertEqual(target.read_bytes(), PATCHED)
            self.assertIsNone(patch.apply_patch(target))

    def test_idle_teardown_releases_model_vision_and_caches_then_lazy_loads(self):
        svc = Service()
        self.assertEqual(svc.unload_if_idle(), "unloaded")
        self.assertFalse(svc.engine.alive())
        self.assertEqual(svc.vision.unloads, 1)
        self.assertFalse(svc.vision_held)
        self.assertEqual(svc.cache_clears, 1)
        self.assertTrue(svc.reserve_inference())
        svc.load()
        self.assertTrue(svc.loaded())
        svc.release_inference()
        self.assertEqual(svc.admission_reserved, 0)

    def test_existing_patch_temporary_is_not_removed(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "server.py"
            original = patch.original_bytes(SOURCE)
            target.write_bytes(original)
            temporary = Path(folder) / "server.py.idle-unload.tmp"
            temporary.write_bytes(b"another operation")
            with self.assertRaises(FileExistsError):
                patch.apply_patch(target)
            self.assertEqual(temporary.read_bytes(), b"another operation")
            self.assertEqual(target.read_bytes(), original)

    def test_any_existing_work_refuses_without_touching_engine(self):
        for name, change in {
            "reserved before parsing": lambda s: setattr(s, "admission_reserved", 1),
            "invalid reservation counter": lambda s: setattr(s, "admission_reserved", -1),
            "queued": lambda s: s.status.update(queued=1),
            "running": lambda s: s.status.update(busy=True),
            "parallel work": lambda s: s.live_reqs.update({1: ({}, [])}),
            "request cancellation settling": lambda s: s.active_cancels.add(object()),
            "service draining": lambda s: setattr(s, "draining", True),
        }.items():
            with self.subTest(name=name):
                svc = Service()
                change(svc)
                self.assertEqual(svc.unload_if_idle(), "busy")
                self.assertEqual(svc.engine.unloads, 0)
                self.assertFalse(svc.fifo.locked())

    def test_loading_or_serial_generation_owns_fifo(self):
        svc = Service()
        with svc.fifo:
            self.assertEqual(svc.unload_if_idle(), "busy")
        self.assertEqual(svc.engine.unloads, 0)

    def test_new_admission_and_load_are_refused_until_teardown_finishes(self):
        svc = Service()
        svc.engine.release = threading.Event()
        results = []
        worker = threading.Thread(target=lambda: results.append(svc.unload_if_idle()))
        worker.start()
        self.assertTrue(svc.engine.entered.wait(1))
        try:
            self.assertTrue(svc.status_lock.acquire(timeout=.1), "telemetry lock is not held over process I/O")
            svc.status_lock.release()
            with self.assertRaises(ModelBusy):
                svc.reserve_inference()
            with self.assertRaises(ModelBusy):
                svc.load()
            self.assertEqual(svc.admission_reserved, 1)
            self.assertEqual(svc.unload_if_idle(), "busy")
        finally:
            svc.engine.release.set()
            worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(results, ["unloaded"])
        self.assertTrue(svc.reserve_inference())
        svc.release_inference()

    def test_graceful_shutdown_waits_for_teardown_and_receives_notification(self):
        svc = Service()
        svc.engine.release = threading.Event()
        worker = threading.Thread(target=svc.unload_if_idle)
        worker.start()
        self.assertTrue(svc.engine.entered.wait(1))
        try:
            self.assertEqual(svc.begin_drain(), 1)
            self.assertEqual(svc.wait_for_drain(0), 1)
            drained = []
            waiter = threading.Thread(target=lambda: drained.append(svc.wait_for_drain(1)))
            waiter.start()
        finally:
            svc.engine.release.set()
            worker.join(1)
        waiter.join(1)
        self.assertEqual(drained, [0])
        self.assertIsNone(svc.reserve_inference())

    def test_load_registers_its_queue_before_concurrent_unload_can_decide(self):
        svc = Service()
        svc.engine.loaded = False
        inspecting = threading.Event()
        continue_load = threading.Event()

        def inspect_loaded():
            inspecting.set()
            if not continue_load.wait(1):
                raise RuntimeError("test load gate timed out")
            return False

        svc.loaded = inspect_loaded
        loader = threading.Thread(target=svc.load)
        loader.start()
        self.assertTrue(inspecting.wait(1))
        results = []
        unloader = threading.Thread(target=lambda: results.append(svc.unload_if_idle()))
        unloader.start()
        deadline = time.monotonic() + 1
        try:
            while not svc.fifo.locked() and time.monotonic() < deadline:
                time.sleep(.001)
            self.assertTrue(svc.fifo.locked())
        finally:
            continue_load.set()
            loader.join(1)
            unloader.join(1)
        self.assertFalse(loader.is_alive())
        self.assertFalse(unloader.is_alive())
        self.assertEqual(results, ["busy"])
        self.assertEqual(svc.engine.unloads, 0)
        self.assertTrue(svc.engine.alive())
        self.assertEqual(svc.status["queued"], 0)

    def test_teardown_error_releases_barrier_and_lock(self):
        svc = Service()
        svc.engine.fail = True
        with self.assertRaises(RuntimeError):
            svc.unload_if_idle()
        self.assertFalse(svc.fifo.locked())
        self.assertFalse(svc._website_idle_unloading)
        self.assertTrue(svc.reserve_inference())
        svc.release_inference()

    def test_already_unloaded_cleans_orphans_without_restart(self):
        svc = Service()
        svc.engine.loaded = False
        self.assertEqual(svc.unload_if_idle(), "not loaded")
        self.assertEqual(svc.orphan_releases, 1)
        self.assertEqual(svc.engine.unloads, 0)

    def test_native_unload_return_without_exit_is_not_success(self):
        svc = Service()
        svc.engine.unload = lambda: None
        with self.assertRaises(EngineStuck):
            svc.unload_if_idle()
        self.assertEqual(svc.admission_reserved, 0)
        self.assertFalse(svc._website_idle_unloading)

    def test_detached_vision_process_is_checked_across_failed_retries(self):
        svc = Service()
        state = {"code": None}
        proc = SimpleNamespace(poll=lambda: state["code"])
        svc.vision.proc = proc

        def detach_without_exit():
            svc.vision.proc = None
            svc.vision.loaded = False

        svc.vision.unload = detach_without_exit
        with self.assertRaises(EngineStuck):
            svc.unload_if_idle()
        with self.assertRaises(EngineStuck):
            svc.unload_if_idle()
        self.assertIn(proc, svc._website_idle_processes)
        state["code"] = 0
        self.assertEqual(svc.unload_if_idle(), "not loaded")
        self.assertEqual(svc._website_idle_processes, [])

    def test_engine_handle_exit_is_required_even_when_alive_reports_false(self):
        svc = Service()
        svc.engine.proc = SimpleNamespace(poll=lambda: None)
        with self.assertRaises(EngineStuck):
            svc.unload_if_idle()

    def test_orphan_encoder_cleanup_must_confirm_exit(self):
        svc = Service()
        svc.engine.loaded = False
        svc._release_orphan_encoder = lambda: False
        with self.assertRaises(EngineStuck):
            svc.unload_if_idle()

    def test_route_preserves_control_guards_and_rejects_force_wait(self):
        call = route_globals["guarded_route"]
        svc = Service()
        denied = Handler(False)
        call(denied, svc, {}, "/v1/unload-if-idle")
        self.assertEqual(svc.engine.unloads, 0)
        for req, url in [({"force": True}, "/v1/unload-if-idle"), ({}, "/v1/unload-if-idle?wait=1")]:
            with self.assertRaises(ValueError):
                call(Handler(path=url), svc, req, "/v1/unload-if-idle")
        missing = Handler()
        call(missing, svc, {"model": "different"}, "/v1/unload-if-idle")
        self.assertEqual(missing.response[0], 404)
        allowed = Handler()
        call(allowed, svc, {}, "/v1/unload-if-idle")
        self.assertEqual(allowed.response, (200, {"status": "unloaded", "loaded": False,
                                               "auto_load": True, "guard": patch.GUARD}))

    def test_route_busy_and_unsupported_do_not_claim_success(self):
        call = route_globals["guarded_route"]
        svc = Service()
        svc.admission_reserved = 1
        with self.assertRaises(ModelBusy):
            call(Handler(), svc, {}, "/v1/unload-if-idle")
        svc.unload_if_idle = lambda: "unsupported"
        handler = Handler()
        call(handler, svc, {}, "/v1/unload-if-idle")
        self.assertEqual(handler.response[0], 503)

    def test_http_entry_auth_precedes_new_route_and_all_inference_reserves(self):
        source = ast.unparse(post_ast)
        self.assertLess(source.index("self._authorized()"), source.index("/v1/unload-if-idle"))
        self.assertLess(source.index("self._foreign_page()"), source.index("/v1/unload-if-idle"))
        self.assertLess(source.index("svc.reserve_inference()"), source.index("self._responses(req)"))
        self.assertIn("('/completion', '/v1/chat/completions', '/v1/messages', '/v1/responses', '/v1/images/generations')", source)
        self.assertLess(source.index("svc.reserve_inference()"), source.index("self._images(req)"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
