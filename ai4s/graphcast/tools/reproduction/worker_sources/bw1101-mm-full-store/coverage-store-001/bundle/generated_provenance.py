"""Trace generated pointwise source back to the frozen generator and scalar JIT."""
import functools, hashlib, inspect, json
from pathlib import Path

class GeneratedSources:
    def __init__(self, source, cache, out):
        self.source=Path(source).resolve(); self.cache=Path(cache).resolve()
        self.out=Path(out); self.rows={}
    def register(self, generated, scalar, producer, key):
        generated=Path(generated).resolve(); scalar=Path(scalar).resolve()
        if not scalar.is_relative_to(self.source):
            raise RuntimeError('foreign scalar source')
        if generated.parent!=self.cache or generated.suffix!='.py' or not generated.name.startswith('pointwise_dynamic_'):
            raise RuntimeError('generated file outside exact task code cache')
        if str(generated) not in self.rows:
            data=generated.read_bytes()
            self.rows[str(generated)]=dict(path=str(generated),sha256=hashlib.sha256(data).hexdigest(),
                scalar_path=str(scalar),scalar_sha256=hashlib.sha256(scalar.read_bytes()).hexdigest(),
                scalar_cache_key=str(key),producer=producer,generated_text=data.decode())
    def wrap(self, original, producer):
        @functools.wraps(original)
        def instantiate(obj,*args,**kwargs):
            result=original(obj,*args,**kwargs)
            self.register(inspect.getsourcefile(result),inspect.getsourcefile(obj._scalar_fn.fn),
                          producer,obj._scalar_fn_cache_key)
            return result
        return instantiate
    def accepts(self, path):
        path=Path(path).resolve()
        return path.is_relative_to(self.source) or str(path) in self.rows
    def flush(self):
        for path,row in self.rows.items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==row['sha256'],path
            assert hashlib.sha256(Path(row['scalar_path']).read_bytes()).hexdigest()==row['scalar_sha256']
        (self.out/'generated-source-provenance.json').write_text(json.dumps(self.rows,indent=2))
