"""Independent all-Linear evaluation with the frozen delivery inputs, predictor, and rollout."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import ctypes as C
import json, os, sys
import jax
import jax.numpy as jnp
import haiku as hk
import xarray as xr
from graphcast_bench.inference.runner import load_inputs, prepare_targets, build_model
from graphcast_bench.inference.rollout import RolloutRunner
from graphcast_bench.inference.reporting import save_prediction
from graphcast_bench.platforms.inference_router import CandidateRouter
from graphcast_bench.model import reference_graph
from graphcast_bench.optimizations.inference import regular3,layernorm,mesh,rne_hook
from graphcast_bench.metrics import compare
from graphcast_bench.validation.inference_comparison import load_frame
from graphcast_bench.platforms.runtime import check_runtime
from candidate import compile_handler,register,TARGET
from one_case import check_device
from model_libraries import descriptor, digest, inputs as library_inputs

root=Path('/probe'); release=Path('/release')
node_reuse = os.environ['GC_VARIANT'] in ('mesh16-decoder','mesh16-decoder-encoder')
decoder_reuse = os.environ['GC_VARIANT'] in ('mesh16-decoder','mesh16-decoder-encoder')
encoder_reuse = os.environ['GC_VARIANT'] == 'mesh16-decoder-encoder'
run=Path('/out'); strategy=sys.argv[2]; schedule=[int(v) for v in sys.argv[3].split(',')];steps=max(schedule)
data_root=Path('/materials/cases/operational-025deg-13l-b1/v1/prepared-inference')
graph=Path('/materials/models/operational-025deg-13l/v1/inference-graph')
layers={row['module']:row for row in json.loads((release/'kernels/xf32_rne/weights.json').read_text())['layers']}
cases={c['id']:c for c in json.loads((root/'cases.json').read_text())}
assert len(layers)==84 and len(cases)==15
config=json.loads((release/'configs/runtime/bw1100.json').read_text())
pci=check_device();check_runtime(config)
assert os.environ["XLA_MODE"]=="fl_only" and jax.default_backend() in ("gpu","rocm") and not jax.config.jax_enable_x64
reference_graph.install(graph,config['inference']['reference_graph_sha256'],run/'graph.jsonl')
regular3.install(); layernorm.install(include_regular3=False); mesh.install()
native=CandidateRouter(root/'unified/native/libxf32_rne_router.so')
route_file = root / ('routing-decoder.json' if strategy == 'decoder' else 'routing.json')
choices = json.loads(route_file.read_text())[strategy]
(run/'route.json').write_text(json.dumps(dict(strategy=strategy, shapes=choices,
    routing_sha256=digest(route_file), reference='h100-earth-tf32-20261103-v1'), indent=2))
libs={}; traced={}
for shape,variant in choices.items():
    m,k,n=map(int,shape.split('_'))
    build=root/('build-'+shape+'-'+variant)/'compiled'
    receipt=json.loads((build/'compiled.json').read_text())
    name='shape_'+shape
    assert receipt['fused_bias'] and receipt['external_rne'] and receipt['logical_shapes']==[[1,m,k],[1,k,n],[1,m,n]]
    meta=descriptor(build,shape,variant)
    folder=run/name;folder.mkdir()
    cache=root/'model-libraries'/shape/variant
    if (cache/'build.json').is_file():
        lock=json.loads((cache/'build.json').read_text())
        lib=cache/'linear_ffi.so'
        assert lock['source']==library_inputs(root,build,meta) and lock['library_sha']==digest(lib)
    else:
        lib=compile_handler(folder,m,k,n,meta)
    libs[shape]=register(build/'mm_xf32.hsaco',meta,lib)
if choices:
    from model_hook import install
    install(layers,cases,choices,traced)
physical = {s:cases[s]['occurrences'] for s in choices}
if node_reuse:
    from projection import install as install_projection
    install_projection(layers, choices, traced)
    physical['327660_1536_512'] -= 16
    physical['327660_512_512'] += 16
    physical['40962_512_512'] += 32
if decoder_reuse:
    from decoder_projection import install as install_decoder
    install_decoder(layers, choices, traced)
    physical['3114720_1536_512'] -= 1
    physical['3114720_512_512'] += 1
    physical['40962_512_512'] += 1
    physical['1038240_512_512'] += 1
if encoder_reuse:
    from encoder_projection import install as install_encoder
    install_encoder(layers, choices, traced)
    physical['1618746_1536_512'] -= 1
    physical['1618746_512_512'] += 1
    physical['1038240_512_512'] += 1
    physical['40962_512_512'] += 1
assert sum(physical.values()) == (120 if encoder_reuse else 118)

class Audit:
    library=native.library
    def select(self,*args):native.select(*args)
    def snapshot(self):
        return (native.snapshot(), {s:lib.GcFlagGemsMmLaunchCount() for s,lib in libs.items()},
                {s:libs[s].GcRoundCount() for s,variant in choices.items() if variant.startswith('stream')})
    def verify(self,before,mode):
        if not choices:return native.verify(before[0],mode)
        assert set(traced)==set(layers) and Counter(traced.values())==Counter({s:c['occurrences'] for s,c in cases.items()})
        now,custom,rounding=self.snapshot()
        count={s:custom[s]-before[1][s] for s in choices}
        assert count==physical,(count,physical)
        round_counts={s:total-before[2][s] for s,total in rounding.items()}
        assert all(count[s] == calls for s,calls in round_counts.items())
        remain=[name for name,s in traced.items() if s not in choices]
        assert now[0]-before[0][0]==now[1]-before[0][1]==len(remain)
        assert all(v-old==sum(layers[name]['bit']==i for name in remain) for i,(v,old) in enumerate(zip(now[2],before[0][2])))
        assert now[3]-before[0][3]==sum(name in model.hook.targets for name in remain)
        assert self.library.graphcast_stage_unknown()==0
        return dict(native=len(remain),custom=count,stream_rne=round_counts)
data=load_inputs(SimpleNamespace(data=data_root,steps=steps,warmup_steps=5))
targets=prepare_targets(data)
model=build_model(data_root)
params=jax.device_put(model.params)
apply=jax.jit(lambda rng,inputs,targets_template,forcings:model.predict.apply(params,{},rng,inputs,targets_template,forcings)[0])
execution=RolloutRunner(apply,data.inputs,targets,data.forcings,Audit(),C.CDLL('libamdhip64.so').hipDeviceSynchronize)
base_run=run
for steps in schedule:
    run=base_run/('steps-'+str(steps));run.mkdir()
    report={'strategy':strategy,'pci':pci,'steps':steps,'rounds':[]}
    with jax.default_matmul_precision('tensorfloat32'):
        for rnd in range(1,4):
            warm=execution.run_rollout('rne_xf32',f'warm-{rnd}',5,round_id=rnd,repeats=3,warmup=True)
            model.hook.verify_traced()
            if rnd==1:
                hlo=apply.lower(**warm.first_inputs).compile().as_text()
                (run/'optimized.hlo').write_text(hlo)
                for s, calls in physical.items():
                    assert ((TARGET+'_shape_'+s) in hlo) == bool(calls), (s,calls)
                if node_reuse:
                    from projection import target_names
                    assert target_names == {k for k,v in traced.items() if v=='327660_1536_512'}
            del warm
            label = f'round-{rnd}'
            with jax.profiler.trace(str(base_run / 'traces' / label)):
                with jax.profiler.TraceAnnotation('graphcast-inference-' + label):
                    result=execution.run_rollout('rne_xf32',label,steps,round_id=rnd,repeats=3)
            outfile=run/f'prediction-{rnd}.nc'
            save_prediction(outfile,result.final_prediction,data.target)
            ref=(Path('/reference/runs/inference-single-r1/run/round2-tf32/prediction.nc') if steps==1 else Path(f'/reference/runs/inference-full40-r1/run/round{rnd}-tf32/prediction.nc'))
            case = dict(json.loads((release/'configs/case.json').read_text()), lead_hours=steps*6)
            with load_frame(outfile,case) as a, load_frame(ref,case) as b:
                metric=compare(a,b,case=case)
            (run/f'accuracy-{rnd}.json').write_text(json.dumps(dict(
                metric, reference='h100-earth-tf32-20261103-v1', reference_path=str(ref),
                lead_hours=steps*6), indent=2))
            assert metric['metrics_within_limits'],(metric['overall_mean_percent'],metric['z500_percent'])
            row=dict(round=rnd,predictor_seconds=sum(result.step_seconds),rollout_seconds=result.wall_seconds,
                     overall_percent=metric['overall_mean_percent'],z500_percent=metric['z500_percent'],reference=str(ref))
            report['rounds'].append(row)
            (run/'report.json').write_text(json.dumps(report,indent=2))
            (run/'audit.json').write_text(json.dumps(execution.step_audit,indent=2))
            print(row,flush=True)
            del result
    print('model completed',strategy,steps)

layernorm.save_audit(base_run/'layernorm-audit.json')
mesh.save_audit(base_run/'mesh-audit.json')
(base_run/'coverage.json').write_text(json.dumps(traced,indent=2))
