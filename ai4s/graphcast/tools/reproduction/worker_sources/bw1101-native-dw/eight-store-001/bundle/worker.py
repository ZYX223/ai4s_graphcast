"""Run the frozen BW model with candidate clipping integration and diagnostic observation and bounded schedule."""
import argparse,ctypes as C,hashlib,inspect,json,os,runpy,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);a=p.parse_args()
plan=json.loads(a.plan.read_text());out=Path(plan['output_dir'])
import torch
assert torch.version.hip is not None
libraries=sorted({x.split()[-1] for x in Path('/proc/self/maps').read_text().splitlines() if '/libgalaxyhip.so' in x and x.split()[-1].startswith('/')})
assert libraries==['/opt/dtk/hip/lib/libgalaxyhip.so.5.2.26113.2065-6699a1f0'],libraries
assert hashlib.sha256(Path(libraries[0]).read_bytes()).hexdigest()=='b125b6b4153f5d25dd8e445b43b2f57b0eab9b6305eb765430a82a4359e1870b'
runtime=C.CDLL(libraries[0]);count=C.c_int();bus=C.create_string_buffer(64)
runtime.hipGetDeviceCount.argtypes=[C.POINTER(C.c_int)];runtime.hipGetDeviceCount.restype=C.c_int
runtime.hipDeviceGetPCIBusId.argtypes=[C.c_char_p,C.c_int,C.c_int];runtime.hipDeviceGetPCIBusId.restype=C.c_int
assert runtime.hipGetDeviceCount(C.byref(count))==0 and count.value==1
assert runtime.hipDeviceGetPCIBusId(bus,len(bus),0)==0 and bus.value.decode()==plan['expected_pci_bus']
assert os.environ['HIP_VISIBLE_DEVICES']==os.environ['CUDA_VISIBLE_DEVICES']=='0'
(out/'runtime-placement.json').write_text(json.dumps(dict(count=1,pci=bus.value.decode(),physical_gpu=0,library=libraries[0],before_tensor_allocation=True),indent=2))
source=Path(plan['new_source']).resolve();model=Path(plan['model']).resolve()
if plan['coverage_backend']=='candidate':
    from graphcast_compat import backend
    backend._activate_flaggems_source_root()
    import flag_gems
    assert Path(flag_gems.__file__).resolve()==source/'src/flag_gems/__init__.py'
    receipts={}
    for name,expected in [('layer_norm_backward',plan['expected_ln_sha']),('mm',plan['expected_mm_sha']),('addmm',plan['expected_addmm_sha'])]:
        f=Path(inspect.getsourcefile(inspect.unwrap(getattr(flag_gems,name)))).resolve()
        assert f.is_relative_to(source)
        digest=hashlib.sha256(f.read_bytes()).hexdigest();assert digest==expected,(name,str(f),digest,expected)
        receipts[name]=dict(path=str(f),sha256=digest)
else:
    assert os.environ['FLAGOS_REPLACE']=='0' and os.environ['GRAPHCAST_FLAGOS_MODE']=='off'
    receipts={}
(out/'import-receipt.json').write_text(json.dumps(dict(backend=plan['coverage_backend'],torch=torch.__version__,hip=torch.version.hip,
    no_site=bool(sys.flags.no_site),operators=receipts,observer_only=False,scoped_clipping=plan['clip_enabled'],source=str(source)),indent=2))
import fusion_routing
assert hashlib.sha256(Path(fusion_routing.__file__).read_bytes()).hexdigest()==plan['fusion_routing_sha256']
fusion=fusion_routing.install()
assert hashlib.sha256(Path(inspect.getsourcefile(fusion.provider)).read_bytes()).hexdigest()==plan['expected_pair_sha']
from native_dw import NativeDW
route=NativeDW(inspect.getmodule(flag_gems.mm)).install()
import sampling_runtime
sampling_runtime.bind(plan)
captured=False
def capture():
    global captured
    if captured:return
    sampling_runtime.finalize()
    (out/'fusion-routes.json').write_text(json.dumps(fusion.record(),indent=2))
    report=route.close()
    report["adapter_sha256"]=hashlib.sha256((Path(__file__).parent/"native_dw.py").read_bytes()).hexdigest()
    (out/"native-dw.json").write_text(json.dumps(report,indent=2))
    fusion.close()
    imports={};gems={}
    for name,module in list(sys.modules.items()):
        file=getattr(module,'__file__',None)
        if not file:continue
        f=Path(file).resolve()
        if not f.is_file():continue
        row=dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        if f.is_relative_to(model):imports[name]=row
        if f.is_relative_to(source):gems[name]=row
    (out/'actual-model-imports.json').write_text(json.dumps(imports,indent=2))
    (out/'actual-flaggems-imports.json').write_text(json.dumps(gems,indent=2))
    # Match the original Hygon backend's legacy precision API, not a CUDA-only new API.
    precision=dict(matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32))
    (out/'exit-precision.json').write_text(json.dumps(dict(precision=precision,hip=torch.version.hip,stage='hard_exit_before_termination'),indent=2))
    assert all(precision.values()),precision
    captured=True
from exit_capture import install_exit_capture
install_exit_capture(lambda phase:capture())
sys.argv=plan['command'][6:]
try:runpy.run_path(sys.argv[0],run_name='__main__')
finally:capture()
