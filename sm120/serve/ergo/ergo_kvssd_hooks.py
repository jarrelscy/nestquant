"""Ergo KV_SSD site hook (sitecustomize.py, ERGO_KVSSD=1; no vLLM import at site time).

vLLM's --draft-kv-pool planning (kv_cache_planning._pop_draft_kv_pool_layers) refuses every KV connector except
NixlConnector. The reason is the native OffloadingConnector worker, which sizes every offloaded group by the shared pool's
block count: it would mis-address a private pool. ErgoSSDConnector offloads only shared-pool (pool 0) groups
(ergo_kvssd.patch_group_filter), so the drafter's private pool is never touched. The draft group still bounds every load
at its own cached prefix (OffloadingConnector._bounding_group_ids). This hook lets the planner treat ErgoSSDConnector
like NixlConnector for that one gate. The gate's other check (a KV consumer needs --max-num-inflight-kv-loads, so the
private pool reserves room for the async loads) still applies; serve_ergo.sh passes --max-num-inflight-kv-loads 1.

The patch runs right after the planner module executes, in every process (meta-path hook, the same pattern as
ergo_lmpf_engine._Finder). The planning runs in the engine core before the connector module is ever imported, so a
patch from ergo_kvssd itself would come too late."""
import os, sys, functools, logging

log = logging.getLogger("vllm.ergonq.kvssd")
CONNECTOR = "ErgoSSDConnector"
ON = os.environ.get("ERGO_KVSSD", "0") == "1"


def patch_planning(mod):
    f0 = getattr(mod, "_pop_draft_kv_pool_layers", None)
    if f0 is None or getattr(f0, "_ergo_kvssd", False):
        return

    @functools.wraps(f0)
    def _pop_draft_kv_pool_layers(vllm_config, *a, **k):
        kt = getattr(vllm_config, "kv_transfer_config", None)
        if kt is None or getattr(kt, "kv_connector", None) != CONNECTOR:
            return f0(vllm_config, *a, **k)
        object.__setattr__(kt, "kv_connector", "NixlConnector")     # planning is single-threaded (engine init)
        try:
            return f0(vllm_config, *a, **k)
        finally:
            object.__setattr__(kt, "kv_connector", CONNECTOR)

    _pop_draft_kv_pool_layers._ergo_kvssd = True
    mod._pop_draft_kv_pool_layers = _pop_draft_kv_pool_layers
    log.info("Ergo KV_SSD: --draft-kv-pool accepts %s (shared-pool groups only)", CONNECTOR)


_TARGETS = {"vllm.v1.core.kv_cache_planning": patch_planning}


class _Finder:
    """meta-path hook: run the patch right after the target module executes"""
    def find_spec(self, name, path=None, target=None):
        if name not in _TARGETS:
            return None
        for f in sys.meta_path:
            if f is self or not hasattr(f, "find_spec"):
                continue
            spec = f.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        ld = spec.loader; ex0 = ld.exec_module

        def exec_module(m, _ex0=ex0, _n=name):
            _ex0(m)
            try:
                _TARGETS[_n](m)
            except Exception:
                log.exception("Ergo KV_SSD: patch of %s failed", _n)
        try:
            ld.exec_module = exec_module
        except Exception:
            return None
        return spec


def install():
    if not ON:
        return
    for n, f in _TARGETS.items():
        if n in sys.modules:
            f(sys.modules[n])
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
