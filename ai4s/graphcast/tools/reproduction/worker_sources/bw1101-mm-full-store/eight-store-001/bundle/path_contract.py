from pathlib import PurePosixPath
WRITE_OPTIONS=('--record','--layernorm-report','--run-dir','--save-checkpoint')
def validate_output_paths(plan):
 out=PurePosixPath(plan['output_dir']);command=plan['command']
 for flag in WRITE_OPTIONS:
  if command.count(flag)!=1:raise ValueError('missing or duplicate output flag: '+flag)
  target=PurePosixPath(command[command.index(flag)+1])
  if not target.is_relative_to(out) or '..' in target.parts:raise ValueError('output escapes task: '+flag)
 for key in ('FLAGGEMS_CACHE_DIR','TRITON_CACHE_DIR','XDG_CACHE_HOME'):
  p=PurePosixPath(plan['environment'][key])
  if not p.is_relative_to(out) or '..' in p.parts:raise ValueError('cache escapes task: '+key)
 return True
