#!/bin/bash
# torch profile of a short temp-0 decode (64 tokens) on the running server (needs --profiler-config at boot)
cd /data/Jarrel/ergo-nq/nq/sm120/serve/ergo/gates && ERGO_URL=http://localhost:8011 /data/Jarrel/nqenv/bin/python -c "
import urllib.request
from common import URL, key, stream_completion
def ctl(p):
    r = urllib.request.urlopen(urllib.request.Request(URL + p, data=b'', method='POST', headers={'Authorization': 'Bearer ' + key()}), timeout=600)
    print(p, r.status)
ctl('/start_profile')
print(stream_completion({'model':'local','messages':[{'role':'user','content':'Write a long story about a lighthouse.'}],'max_tokens':64,'temperature':0,'ignore_eos':True})[:3])
ctl('/stop_profile')"
