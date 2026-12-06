"""Copy only a completed same-source task cache into this arm's new directory."""
import hashlib,json,shutil
from pathlib import Path

def validate_donor(host_rc,exit_record,expected):
    if host_rc.strip()!='0' or exit_record['returncode']!=0 or exit_record['after']['source_manifest_sha256']!=expected:
        raise ValueError('cache donor incomplete or wrong source')
    return True

def seed_cache(config,plan,out):
    src=Path(plan['cache_seed_copy']);root=src.parent.parent;target=out/'cache'
    assert src.is_dir() and src.name=='cache' and src.parent.name=='candidate'
    assert not target.exists() and target!=src
    validate_donor((root/'candidate-host/host.rc').read_text(),json.loads((src.parent/'exit.json').read_text()),config['source_manifest_sha256'])
    prior=json.loads((Path(__file__).parent/'prior-diagnostic-audit.json').read_text())
    assert prior['evidence_audit_passed'] and prior['source_manifest_sha256']==config['source_manifest_sha256']
    if plan['timing_kind']=='candidate':assert prior['coverage_gate_passed'] and prior['parent_even_k_loss_gate_passed']
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    files={}
    for p in src.rglob('*'):
        assert not p.is_symlink(),str(p)
        if p.is_file():files[str(p.relative_to(src))]=dict(bytes=p.stat().st_size,sha256=sha(p))
    assert files
    shutil.copytree(src,target)
    for name,row in files.items():
        assert (target/name).stat().st_size==row['bytes'] and sha(target/name)==row['sha256']
        assert sha(src/name)==row['sha256'],'donor changed during copy'
    (out/'cache-seed.json').write_text(json.dumps(dict(source=str(src),target=str(target),source_manifest_sha256=config['source_manifest_sha256'],files=files,all_hashes_verified=True),indent=2))
