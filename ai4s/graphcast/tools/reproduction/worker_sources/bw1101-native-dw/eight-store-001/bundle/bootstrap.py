import os,sys,runpy
from pathlib import Path
for path in ['/workspace/graphcast-tf32/op-retest-20261101/bw1101-mm-full-store-20261117/public-qualification-001/source-full-store/src', '/workspace/graphcast-tf32/model-hcu-rtz-r6/ai4s/graphcast/src', '/workspace/graphcast-tf32/deps', '/usr/lib/python310.zip', '/usr/lib/python3.10', '/usr/lib/python3.10/lib-dynload', '/usr/local/lib/python3.10/dist-packages', '/usr/lib/python3/dist-packages']:
 if Path(path).exists() and path not in sys.path:sys.path.append(path)
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
