# Ergo NQ serve: imported at startup by every Python process of the container when PYTHONPATH includes this directory
# (serve_ergo.sh adds it when ERGO_LMPFW=1 or ERGO_KVSSD=1). Installs the EngineCore-side scheduler hook of the windowed
# layer-major prefill (ergo_lmpf_engine.py) and the KV_SSD planner hook (ergo_kvssd_hooks.py). Any failure leaves the
# process untouched.
import os
if os.environ.get('ERGO_LMPFW', '0') == '1':
    try:
        import sys
        sys.path.append(os.environ.get('ERGO_NQ_CODE', '/nq/sm120/serve/ergo'))
        import ergo_lmpf_engine as _e; _e.install()
    except Exception as _x:
        import sys; print(f'ergo_lmpfw sitecustomize: {_x!r}', file=sys.stderr)
if os.environ.get('ERGO_KVSSD', '0') == '1':
    try:
        import sys
        _p = os.environ.get('ERGO_NQ_CODE', '/nq/sm120/serve/ergo')
        if _p not in sys.path: sys.path.append(_p)       # ergo_kvssd (kv_connector_module_path) in every process
        import ergo_kvssd_hooks as _k; _k.install()
    except Exception as _x:
        import sys; print(f'ergo_kvssd sitecustomize: {_x!r}', file=sys.stderr)
