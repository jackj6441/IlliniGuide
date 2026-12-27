"""Where does a step with structured output spend its CPU time? Totals go to $IG_STEP_PROFILE as JSON lines."""
import hashlib, json, os, threading, time
from collections import defaultdict

T = defaultdict(float); N = defaultdict(int); SLOW = []

def timed(owner, name, label=None, after=None):
    old = getattr(owner, name); label = label or name
    def new(*a, **k):
        t = time.perf_counter()
        try:
            return old(*a, **k)
        finally:
            d = time.perf_counter() - t; T[label] += d; N[label] += 1
            if after: after(d, a, k)
    setattr(owner, name, new)

def register():
    path = os.environ.get("IG_STEP_PROFILE")
    if not path: return
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.structured_output import StructuredOutputManager as M
    from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend as B, XgrammarGrammar as G
    from vllm.v1.core.sched.scheduler import Scheduler
    timed(EngineCore, "step"); timed(EngineCore, "post_step")
    timed(M, "grammar_bitmask"); timed(M, "trim_spec_tokens"); timed(M, "accept_tokens", "manager_accept")
    timed(Scheduler, "schedule"); timed(Scheduler, "update_from_output")
    def slow(d, a, k):
        for ms in (0.1, 0.5, 1, 2, 5):
            if d * 1000 > ms: N[f"fill_over_{ms}ms"] += 1
    timed(G, "fill_bitmask", after=slow)
    seen = set()
    def dump(d, a, k):
        spec = a[2] if len(a) > 2 else k["grammar_spec"]; key = hashlib.sha1(spec.encode()).hexdigest()[:10]
        T["compile_max"] = max(T["compile_max"], d)
        if key not in seen:
            seen.add(key); open(f"{path}.{key}.spec", "w").write(json.dumps([str(a[1]), spec])); 
    timed(B, "compile_grammar", after=dump)
    def loop():
        while True:
            time.sleep(1)
            if N["step"]: open(path, "a").write(json.dumps({"t": time.time(), "s": dict(T), "n": dict(N)}) + "\n")
    threading.Thread(target=loop, daemon=True).start()
