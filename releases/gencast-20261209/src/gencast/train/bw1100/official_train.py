"""Single-device full-resolution GenCast loss/AdamW benchmark, QK-only XF32."""
import argparse, dataclasses, hashlib, json, math, os, pickle, statistics, sys, threading, time, traceback
from pathlib import Path
import official_policy as policy
from datetime import datetime, timezone

ROOT=Path('/train')
def stamp():return datetime.now(timezone.utc).isoformat()
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp.'+str(threading.get_ident()));t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--steps',type=int,default=policy.STEPS);p.add_argument('--warmup',type=int,default=policy.TIMING_WARMUP);p.add_argument('--trace-only',action='store_true');a=p.parse_args()
 if (a.steps,a.warmup)!=(policy.STEPS,policy.TIMING_WARMUP):raise ValueError('Use the specified 200 updates and 3 timing warmups')
 out=ROOT/'runs'/a.run/'output';out.mkdir(parents=True,exist_ok=False)
 state=dict(status='RUNNING',phase='initializing',completed_updates=0,python_pid=os.getpid(),started_at_utc=stamp());stop=threading.Event()
 def pulse(**v):state.update(updated_at_utc=stamp(),**v);write(out/'heartbeat.json',state)
 def event(name,**v):
  pulse(phase=name,**v);row=dict(event=name,at_utc=stamp(),**v)
  with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
  print(json.dumps(row,allow_nan=False),flush=True)
 def heartbeat():
  while not stop.wait(20):pulse()
 threading.Thread(target=heartbeat,daemon=True).start()
 started=time.perf_counter()
 try:
  if ('ROCBLAS_MATH_MODE' in os.environ or os.environ.get('XLA_MODE')!='native'
      or os.environ.get('XLA_FLAGS')!='--xla_disable_hlo_passes=horizontal_loop_fusion'):
   raise RuntimeError('Both BW arms require the same native XLA policy')
  backend_name=os.environ['TRAIN_QK_BACKEND']
  if backend_name not in ('flagtree','rocblas'):raise ValueError('Unknown QK backend')
  # No JAX import before same-process THP policy.
  sys.path[:0]=['/project/src','/project/src/third_party/weathernext','/qk','/qk/bw','/train']
  from gencast_jax import training_mvp as h
  h._apply_process_thp_policy(True,out)
  import jax,jax.numpy as jnp,jaxlib,haiku as hk,numpy as np,xarray
  from graphcast import checkpoint,data_utils,gencast,nan_cleaning,normalization,xarray_jax,sparse_transformer,denoiser,icosahedral_mesh,typed_graph
  from gencast_jax.contract import load_json,validate_contract,resolve_assets,inspect_assets,verification_failures,semantic_asset_roles
  from gencast_jax.inference import _validate_loaded_contract
  from training_graph_cache import install_training_graph_cache
  import verify_training_precision as precision_audit
  from runtime import aligned_selector as selector
  from runtime.aligned_backend import BWBackend
  from qk_training_runtime import TrainingQKBackend,bind_training_qk
  import training_flops
  from training_flops import audit_logical_model_flops,reference_normalized_mfu
  if (jax.__version__,jaxlib.__version__)!=('0.6.0','0.6.0'):raise RuntimeError('JAX/jaxlib must both be0.6.0')
  jax.config.update('jax_default_matmul_precision','highest');jax.config.update('jax_threefry_partitionable',False);jax.config.update('jax_default_prng_impl','threefry2x32')
  devices=jax.devices()
  if len(devices)!=1 or devices[0].platform not in (('cpu',) if a.trace_only else ('rocm','gpu')):raise RuntimeError('Unexpected visible devices: '+repr(devices))
  device=devices[0]
  if backend_name=='flagtree':
   sys.path.insert(0,'/qk_ft')
   from flagtree_backend import FlagTreeBWBackend,TARGET
   qk_gate=load_json(out.parent/'micro-gate.json')
   if not qk_gate.get('passed') or not qk_gate.get('GPU_executed') or qk_gate.get('physical_hcu')!=os.environ['ROCR_VISIBLE_DEVICES']:
    raise RuntimeError('Same-HCU FlagTree numerical gate is required')
   forward=FlagTreeBWBackend(jax,jnp,'/qk_ft/native/libgencast_flagtree_qk_ffi.so','/qk_ft/compile-a2')
   if qk_gate['hsaco_sha256']!=forward.receipt['hsaco_sha256'] or qk_gate['library_sha256']!=forward.library_sha256:
    raise RuntimeError('FlagTree gate and training use different kernel bytes')
   training_flops.SELECTIVE_XF32_TARGET=TARGET
   precision_audit.QK_TARGET=TARGET
  else:
   forward=BWBackend(jax,jnp,'/qk/native/libgencast_selective_xf32_ffi.so')
  backend=TrainingQKBackend(jax,jnp,forward)
  event('assets_loading',device=str(device),jax=jax.__version__,jaxlib=jaxlib.__version__)
  project=Path('/project');config=load_json(project/'configs/gencast/jax_official_v02_era5_0p25deg.json');validate_contract(config)
  assets=resolve_assets(Path('/assets'),load_json(project/'configs/gencast/jax_official_v02_assets.json'),1)
  inventory=inspect_assets(assets,'md5');failures=verification_failures(inventory,'md5')
  if failures:raise RuntimeError(str(failures))
  write(out/'assets.json',inventory);roles=semantic_asset_roles(1)
  checkpoint_sha256=sha(assets[roles[0]]['path'])
  if checkpoint_sha256!=policy.CHECKPOINT_SHA256 or inventory[roles[1]]['actual_md5_hex']!=policy.SAMPLE_MD5:
   raise RuntimeError('Training checkpoint or sample does not match the three-run contract')
  with Path(assets[roles[0]]['path']).open('rb') as f:cp=checkpoint.load(f,gencast.CheckPoint)
  batch=xarray.load_dataset(assets[roles[1]]['path']).compute()
  stats={n:xarray.load_dataset(assets[n]['path']).compute() for n in ['diffs_stddev_by_level','mean_by_level','min_by_level','stddev_by_level']}
  _validate_loaded_contract(batch,cp,gencast.TASK,tuple(gencast.graphcast.TARGET_ATMOSPHERIC_VARS))
  inputs,targets,forcings=data_utils.extract_inputs_targets_forcings(batch,target_lead_times='12h',**dataclasses.asdict(cp.task_config))
  if inputs.sizes['batch']!=1 or inputs.sizes['time']!=2 or targets.sizes['time']!=1:raise RuntimeError('Batch1/+12h official supervised target required')
  architecture=dataclasses.replace(cp.denoiser_architecture_config,sparse_transformer_config=dataclasses.replace(cp.denoiser_architecture_config.sparse_transformer_config,attention_type='triblockdiag_mha',mask_type='full'))
  @hk.transform_with_state
  def loss_function(x,y,f):
   m=gencast.GenCast(sampler_config=cp.sampler_config,task_config=cp.task_config,denoiser_architecture_config=architecture,noise_config=cp.noise_config,noise_encoder_config=cp.noise_encoder_config)
   m=normalization.InputsAndResiduals(m,diffs_stddev_by_level=stats['diffs_stddev_by_level'],mean_by_level=stats['mean_by_level'],stddev_by_level=stats['stddev_by_level'])
   m=nan_cleaning.NaNCleaner(predictor=m,reintroduce_nans=True,fill_value=stats['min_by_level'],var_to_clean='sea_surface_temperature')
   return m.loss(x,y,f)
  def scalar_loss(params,key,x,y,f):
   ((loss,_),state)=loss_function.apply(params,{},key,x,y,f)
   if state:raise RuntimeError('Expected stateless official Haiku loss')
   return jnp.mean(xarray_jax.unwrap_data(loss,require_jax=True))
  cached_loss=jax.jit(scalar_loss)
  def update(params,optimizer,key,x,y,f,lr):
   loss,grad=jax.value_and_grad(cached_loss)(params,key,x,y,f)
   new,optimizer,norm=h._adam_update(params,grad,optimizer,lr,beta1=policy.BETA1,beta2=policy.BETA2,epsilon=policy.EPSILON,weight_decay=policy.WEIGHT_DECAY,jax_module=jax,jnp_module=jnp)
   return new,optimizer,loss,h._tree_l2_norm(grad,jax,jnp),norm
  params=jax.device_put(cp.params,device);optimizer=h._adam_init(params,jax,jnp);base_update=0
  inputs,targets,forcings=jax.tree_util.tree_map(lambda x:jax.device_put(x,device),(inputs,targets,forcings))
  rates=[jax.device_put(np.float32(policy.learning_rate(i))) for i in range(1,a.steps+1)];lr=rates[0];basekey=jax.random.PRNGKey(policy.SEED)
  keys=[jax.device_put(jax.random.fold_in(basekey,base_update+i)) for i in range(1,a.steps+1)]
  h._block_tree((params,optimizer,inputs,targets,forcings,keys,rates),jax)
  write(out/'resolved_config.json',dict(policy='qk-only-jax060-fp32-backward-v1',device_count=1,batch=1,input_sizes=dict(inputs.sizes),target_sizes=dict(targets.sizes),model_parameter_count=sum(x.size for x in jax.tree_util.tree_leaves(params)),train_sample_count=1,validation_samples=0,official_loss=True,official_weight_sha256=checkpoint_sha256,optimizer_recipe=policy.metadata(),sample_sha256=sha(assets[roles[1]]['path']),sample_target_times=[str(x) for x in targets.datetime.values.reshape(-1)] if 'datetime' in targets else [],backend=backend_name,steps=a.steps,warmup_updates=a.warmup,base_update=base_update,precision=backend.metadata(),XLA_FLAGS=os.environ.get('XLA_FLAGS'),ROCBLAS_MATH_MODE=os.environ.get('ROCBLAS_MATH_MODE'),jax=jax.__version__,jaxlib=jaxlib.__version__,remat='per_transformer_block_and_graph_process',numa='interleave_all',profile=False))
  args=(params,optimizer,keys[0],inputs,targets,forcings,lr)
  event('tracing_update');t=time.perf_counter()
  with install_training_graph_cache(denoiser,typed_graph,icosahedral_mesh,directory='/canonical',cpu_gate_path=Path('/qk/bw/cpu-vertex-gate.json'),expected_source_manifest_sha256=sha('/qk/source-manifest.json')) as graph:
   with bind_training_qk(sparse_transformer,selector,backend) as trace:
    traced=jax.jit(update).trace(*args);lowered=traced.lower()
    model_args=(params,keys[0],inputs,targets,forcings)
    actual=jax.make_jaxpr(jax.value_and_grad(cached_loss))(*model_args)
    event('tracing_logical_flops')
    original=hk.remat
    try:
     hk.remat=lambda fun,*a,**kw:fun
     logical=jax.make_jaxpr(jax.value_and_grad(scalar_loss))(*model_args)
    finally:hk.remat=original
   report=trace.to_dict()
  write(out/'graph-identity.json',graph);write(out/'trace.json',report)
  if len(report['qk_calls'])!=16 or report['fast_linear_calls'] or report['qk_calls']!=report['raw_av_calls']:raise RuntimeError('QK-only training coverage mismatch')
  if not graph.get('passed'):raise RuntimeError('Canonical graph mismatch')
  lowering_seconds=time.perf_counter()-t
  # Text of unoptimized IR is bounded by print_large_constants=False; never serialize optimized executable.
  (out/'training-before.hlo').write_text(lowered.compiler_ir(dialect='hlo').as_hlo_text(print_large_constants=False))
  precision=precision_audit.verify_hlo_text((out/'training-before.hlo').read_text(),require_bilateral_rne=backend_name=='rocblas')
  precision['bilateral_rne_location']='FlagTree kernel, verified by same-HCU witnesses' if backend_name=='flagtree' else 'JAX operand reduce_precision'
  if backend_name=='flagtree':precision['qualification_sha256']=sha(out.parent/'micro-gate.json')
  write(out/'precision-hlo-verification.json',precision)
  if not precision.get('passed'):raise RuntimeError('Requested training precision HLO contract failed')
  flops=audit_logical_model_flops(logical,output_dir=out,reference_peak_tflops=170.3936,expected_qk_forward_calls=48)
  if not flops.get('verified'):raise RuntimeError('Incomplete logical model FLOP coverage; see model_flops_audit.json')
  write(out/'logical-model-jaxpr-summary.json',dict(equations=len(logical.jaxpr.eqns),actual_gradient_equations=len(actual.jaxpr.eqns)))
  if a.trace_only:
   write(out/'TRACE_ONLY_COMPLETED.json',dict(status='TRACE_ONLY_COMPLETED',GPU_used=False,whole_model_backend_compiled=False,model_flops_per_update=flops['model_flops_per_update'],logical_flops_verified=True,train_source_sha256=sha(__file__),graph_identity_passed=graph['passed'],at_utc=stamp()));event('TRACE_ONLY_COMPLETED',status='COMPLETED');return 0
  event('backend_compilation',lowering_seconds=lowering_seconds);t=time.perf_counter();compiled=lowered.compile();compile_seconds=time.perf_counter()-t
  memory=h._compiled_memory_analysis(compiled);write(out/'compiled-memory.json',memory)
  if not memory.get('available') or memory['conservative_device_peak_bytes']>128*2**30:raise RuntimeError('Single-card compiled memory does not fit 128GiB budget')
  event('compiled',compile_seconds=compile_seconds,memory=memory)
  rows=[]
  for i in range(1,a.steps+1):
   before=forward.launch_count() if backend_name=='flagtree' else None
   t=time.perf_counter();result=compiled(params,optimizer,keys[i-1],inputs,targets,forcings,rates[i-1]);h._block_tree(result,jax);elapsed=time.perf_counter()-t
   launches=forward.launch_count()-before if before is not None else None
   if backend_name=='flagtree' and (launches<48 or launches%48 or (rows and launches!=rows[0]['flagtree_qk_launches'])):
    raise RuntimeError(f'Unexpected FlagTree QK execution coverage on update {i}: {launches}')
   params,optimizer,loss,gn,un=result
   row=dict(update=base_update+i,timing_warmup=i<=a.warmup,seconds=elapsed,learning_rate=policy.learning_rate(i),flagtree_qk_launches=launches,loss=float(loss),grad_l2_norm=float(gn),parameter_update_l2_norm=float(un))
   if not all(math.isfinite(row[k]) for k in ['loss','grad_l2_norm','parameter_update_l2_norm']) or row['grad_l2_norm']<=0 or row['parameter_update_l2_norm']<=0:raise RuntimeError('Invalid/non-updating training step')
   rows.append(row);event('training_update',completed_updates=base_update+i,**row)
  times=[r['seconds'] for r in rows if not r['timing_warmup']];mean=statistics.fmean(times)
  event('saving_checkpoint');t=time.perf_counter()
  hostparams,hostopt=jax.device_get((params,optimizer))
  if int(hostopt['step'])!=base_update+a.steps:raise RuntimeError('Accepted optimizer step counter mismatch')
  with (out/'trained.npz').open('wb') as f:checkpoint.dump(f,dataclasses.replace(cp,params=hostparams,description=cp.description+'; QK-only training benchmark'))
  bundle=dict(policy='qk-only-jax060-fp32-backward-v1',seed=policy.SEED,optimizer_recipe=policy.metadata(),completed_updates=base_update+a.steps,params=hostparams,optimizer=hostopt)
  with (out/'resume.pkl').open('wb') as f:pickle.dump(bundle,f,protocol=pickle.HIGHEST_PROTOCOL)
  checkpoint_seconds=time.perf_counter()-t
  with (out/'trained.npz').open('rb') as f:roundtrip=checkpoint.load(f,gencast.CheckPoint)
  exact=all(np.array_equal(x,y) for x,y in zip(jax.tree_util.tree_leaves(hostparams),jax.tree_util.tree_leaves(roundtrip.params),strict=True))
  if not exact:raise RuntimeError('Official checkpoint roundtrip mismatch')
  mfu=reference_normalized_mfu(mean,flops,reference_peak_tflops=170.3936)
  summary=dict(status='COMPLETED',steps=a.steps,warmup=a.warmup,measured=len(times),mean_update_seconds=mean,median_update_seconds=statistics.median(times),updates=rows,MFU_percent=mfu['percent'],mfu_basis=mfu,final_optimizer_step=int(hostopt['step']),diagnostic_forward_backward_calls=0,optimizer_recipe=policy.metadata(),qk_backend=backend_name,model_flops_per_update=flops.get('model_flops_per_update'),peak_tflops=170.3936,peak_basis='historical project dense XF32 reference; not independently verified physical peak',timing_includes='device-resident official loss forward+backward+AdamW+norms+block_until_ready',timing_excludes='JIT, H2D, file IO, diagnostic call, configured warmup updates, host scalar reporting',lowering_seconds=lowering_seconds,compile_seconds=compile_seconds,checkpoint_seconds=checkpoint_seconds,entry_total_seconds=time.perf_counter()-started,checkpoint_roundtrip_exact=exact,sample_count=1,convergence_or_5pct_accuracy_claimed=False,completed_at_utc=stamp())
  write(out/'summary.json',summary);write(out/'COMPLETED',dict(at_utc=stamp()));event('COMPLETED',status='COMPLETED');return 0
 except BaseException as e:
  write(out/'FAILED',dict(error=repr(e),traceback=traceback.format_exc(),at_utc=stamp()));pulse(status='FAILED',error=repr(e));raise
 finally:stop.set()

if __name__=='__main__':raise SystemExit(main())
