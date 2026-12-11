"""Install the narrowly scoped, fail-closed idle-unload guard for Strata 0.1.75.2.

This does not restart Strata or unload a model. A running process picks up the
guard only after its owner safely restarts the service. Unknown source versions
are refused; the gateway must never fall back to the stock /v1/unload endpoint.
"""

import argparse
import ast
import hashlib
from pathlib import Path
import shutil
import time


SOURCE_SHA256 = "3559e37576da8673cf409883c93104aff7f7448d03d005bec919cb1482bc6474"
GUARD = "website-idle-v1"

METHOD = '''    def unload_if_idle(self) -> str:
        """Website idle guard v1: no admitted, running, queued, or loading work.

        The FIFO excludes loading and serial generation. The admission barrier
        excludes new HTTP inference, including parallel generation and the gaps
        between its model preparation and native engine admission. A new request
        is refused while teardown runs and can retry normally after it finishes.
        """
        if not hasattr(self.engine, "unload"):
            return "unsupported"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        guarded = False
        try:
            with self.status_lock:
                if (getattr(self, "_website_idle_unloading", False) or self.draining or
                        getattr(self, "admission_reserved", None) != 0 or
                        self.status.get("busy") or self.status.get("queued") or
                        self.live_reqs or self.active_cancels):
                    return "busy"
                self._website_idle_unloading = True
                # Graceful service shutdown must also wait for this owned work.
                self.admission_reserved += 1
                guarded = True
            # Do not hold status_lock during process I/O or cache cleanup.
            # Native close() can swallow OS errors, and Vision.close() detaches
            # its handle before waiting. Retain handles until exit is confirmed,
            # including across retries after a failed release.
            processes = list(getattr(self, "_website_idle_processes", ()))
            for owner in (self.engine, self.vision):
                proc = getattr(owner, "proc", None)
                if proc is not None and proc not in processes:
                    processes.append(proc)
            self._website_idle_processes = processes
            if not self.engine.alive():
                self._release_orphan_encoder()
                result = "not loaded"
            else:
                self.engine.unload()
                if self.vision is not None and hasattr(self.vision, "unload"):
                    self.vision.unload()
                result = "unloaded"
            if (any(proc.poll() is None for proc in processes) or self.engine.alive() or
                    (self.vision is not None and hasattr(self.vision, "alive") and self.vision.alive())):
                raise EngineStuck("Strata has not confirmed that its model and encoder processes exited")
            self._website_idle_processes = []
            self.vision_held = False
            self._clear_prompt_caches()
            return result
        finally:
            if guarded:
                with self.admission_changed:
                    self._website_idle_unloading = False
                    self.admission_reserved -= 1
                    self.admission_changed.notify_all()
            self.fifo.release()

'''

ROUTE = '''                if path == "/v1/unload-if-idle":
                    if not self._own_page("the model can be unloaded when idle"):
                        return
                    if urlsplit(self.path).query or set(req) - {"model"}:
                        raise ValueError("idle unload accepts only an optional model and no query parameters")
                    if req.get("model") not in (None, svc.model):
                        self._json(404, {"error": {"message": "model not found"}})
                        return
                    result = svc.unload_if_idle()
                    if result == "busy":
                        raise ModelBusy("a request is admitted, running, queued, or the model is loading")
                    if result not in ("unloaded", "not loaded"):
                        self._json(503, {"error": {"type": "server_error",
                                                   "message": "atomic idle unload is unavailable"}})
                        return
                    # A snapshot of the completed operation, not a promise that
                    # another client cannot load the model after we release it.
                    self._json(200, {"status": result, "loaded": False,
                                     "auto_load": hasattr(svc.engine, "restart"),
                                     "guard": "website-idle-v1"})
                    return
'''

RESERVE_OLD = '''        with self.status_lock:
            if self.draining:
'''
RESERVE_NEW = '''        with self.status_lock:
            if getattr(self, "_website_idle_unloading", False):
                raise ModelBusy("the model is unloading; retry shortly")
            if self.draining:
'''
LOAD_OLD = '''    def load(self):
        """POST /load and every generation request: start the engine now if it is unloaded (raises GpuBusy)."""
        # a request is on its way: the idle thread must not unload between this and the request's own start
        self.last_request_at = time.time()
        if self.loaded() and not self._vision_down():
            return
        trace = getattr(self.request_trace, "record", None)
        waiting = time.perf_counter()
        with self.status_lock:                          # #1603: waiting for the fifo to start the engine is queued, not nothing
            self.status["queued"] += 1
'''
LOAD_NEW = '''    def load(self):
        """POST /load and every generation request: start the engine now if it is unloaded (raises GpuBusy)."""
        self.last_request_at = time.time()
        trace = getattr(self.request_trace, "record", None)
        waiting = time.perf_counter()
        # Decide admission and register queued loading under the same barrier.
        # Release status_lock before waiting for the FIFO (lock order stays safe).
        with self.status_lock:
            if getattr(self, "_website_idle_unloading", False):
                raise ModelBusy("the model is unloading; retry shortly")
            if self.loaded() and not self._vision_down():
                return
            self.status["queued"] += 1
'''
LOAD_ERROR_OLD = '''                    self._json(200, {"status": "loaded"})
                except (GpuBusy, EngineStarting) as e:
'''
LOAD_ERROR_NEW = '''                    self._json(200, {"status": "loaded"})
                except ModelBusy as e:
                    self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
                except (GpuBusy, EngineStarting) as e:
'''
METHOD_ANCHOR = "    def unload_waiting(self, wait_s: float) -> str:\n"
ROUTE_ANCHOR = '                if path in ("/v1/load", "/v1/unload"):\n'
INFERENCE_OLD = '                if path in ("/completion", "/v1/chat/completions", "/v1/messages", "/v1/responses"):\n                    reserved = svc.reserve_inference()\n'
INFERENCE_NEW = '                if path in ("/completion", "/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/images/generations"):\n                    reserved = svc.reserve_inference()\n'
REPLACEMENTS = (
    (METHOD_ANCHOR, METHOD + METHOD_ANCHOR),
    (RESERVE_OLD, RESERVE_NEW),
    (LOAD_OLD, LOAD_NEW),
    (LOAD_ERROR_OLD, LOAD_ERROR_NEW),
    (INFERENCE_OLD, INFERENCE_NEW),
    (ROUTE_ANCHOR, ROUTE + ROUTE_ANCHOR),
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def original_bytes(content):
    """Recognize only this exact patch over the exact reviewed upstream source."""
    if digest(content) == SOURCE_SHA256:
        return content
    text = content.decode("utf-8")
    for before, after in reversed(REPLACEMENTS):
        if text.count(after) != 1:
            raise ValueError("Unrecognized Strata source; no changes made")
        text = text.replace(after, before, 1)
    restored = text.encode("utf-8")
    if digest(restored) != SOURCE_SHA256:
        raise ValueError("Strata source differs from the reviewed version; no changes made")
    return restored


def patched_bytes(content):
    text = original_bytes(content).decode("utf-8")
    for before, after in REPLACEMENTS:
        if text.count(before) != 1:
            raise ValueError("Strata patch anchor is not unique; no changes made")
        text = text.replace(before, after, 1)
    ast.parse(text)
    return text.encode("utf-8")


def apply_patch(filename):
    filename = Path(filename).resolve(strict=True)
    old = filename.read_bytes()
    new = patched_bytes(old)
    if new == old:
        return None
    backup = filename.with_name(filename.name + "." + time.strftime("%Y%m%d-%H%M%S") + ".idle-unload.bak")
    with backup.open("xb") as out:
        out.write(old)
    shutil.copystat(filename, backup)
    temporary = filename.with_name(filename.name + ".idle-unload.tmp")
    own_temporary = False
    try:
        with temporary.open("xb") as out:
            own_temporary = True
            out.write(new)
        # Refuse a concurrent source edit made after our validated read.
        if filename.read_bytes() != old:
            raise ValueError("Strata source changed during patching; original retained")
        temporary.replace(filename)
    finally:
        if own_temporary and temporary.exists():
            temporary.unlink()
    return backup


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path, help="Installed Strata serve/server.py")
    parser.add_argument("--apply", action="store_true", help="Back up and write the reviewed patch; never restart")
    args = parser.parse_args()
    if args.apply:
        backup = apply_patch(args.server)
        print("Guard installed; restart still required. Backup: " + str(backup) if backup else "Guard already installed.")
    else:
        new = patched_bytes(args.server.read_bytes())
        print("Validated atomic idle guard; patched SHA-256: " + digest(new))
