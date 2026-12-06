import hashlib,json
from pathlib import Path

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def fingerprint(path):
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]

def verify():
    source = Path(plan['new_source'])
    manifest = source / 'retest-source-manifest.json'
    assert sha(manifest) == plan['expected_manifest_sha256'], 'Frozen manifest drift'
    expected = json.loads(manifest.read_text())
    assert len(expected) == plan['expected_source_files']
    for op, digest in plan['expected_operator_sha256'].items():
        assert expected['src/flag_gems/runtime/backend/_ascend/ops/' + op + '.py'] == digest
    assert expected['src/flag_gems/ops/layernorm.py'] == plan['expected_ln_sha']
    for rel, digest in plan['additional_source_sha256'].items():
        assert expected[rel] == digest
    for rel, digest in expected.items():
        assert sha(source / rel) == digest, ('source drift', rel)
    for category in ['frozen_source_sha256', 'integration_source_sha256']:
        for rel, digest in ref[category].items():
            assert sha(Path(plan['original_model']) / rel) == digest, ('frozen parent model drift', rel)
    model_manifest = Path(plan['model_manifest'])
    assert sha(model_manifest) == plan['model_manifest_sha256']
    model_files = json.loads(model_manifest.read_text())
    assert model_files['src/graphcast_compat/graph_index_fusion_v10.py'] == plan['fusion_source_sha256']
    for rel,digest in model_files.items():
        assert sha(Path(plan['model'])/rel)==digest, ('candidate model drift',rel)
    assert all(str(p.relative_to(plan['model'])) in model_files for p in Path(plan['model']).rglob('*.py'))
    for file, digest in plan['input_file_sha256'].items():
        assert sha(file) == digest, ('config/input drift', file)
    # Hash the large original corpus once; later arms reuse only a matching
    # device/inode/size/mtime/ctime receipt, explicitly recorded as such.
    receipt = root / 'input-integrity-receipt.json'
    prior = json.loads(receipt.read_text()) if receipt.exists() else {}
    facts = {}
    for rel, info in ref['inputs_sha256'].items():
        path = root / 'inputs' / rel
        fp = fingerprint(path)
        previous = prior.get(rel, {})
        cached = previous.get('fingerprint') == fp and previous.get('sha256') == info['sha256']
        actual = previous['sha256'] if cached else sha(path)
        assert actual == info['sha256'] and path.stat().st_size == info['bytes'], ('data drift', rel)
        facts[rel] = dict(fingerprint=fp, sha256=actual,
                          check='matching prior SHA/stat receipt' if cached else 'full SHA256 this verification')
    if not receipt.exists():
        # One job creates the shared immutable receipt, other jobs retain their
        # own verification details and do not replace it.
        try:
            with receipt.open('x') as stream:
                json.dump(facts, stream, indent=2)
        except FileExistsError:
            pass
    return dict(source_manifest_sha256=sha(source / 'retest-source-manifest.json'),
        verified_source_files=len(expected), model_verified_files=len(model_files),model_manifest_sha256=sha(model_manifest), inputs=facts)
