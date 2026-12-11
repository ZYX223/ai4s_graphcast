"""Fail-closed evidence, device identity and unused-scratch checks."""
import json
import re


def reserve_status(path, initial):
    with path.open('x') as stream:
        json.dump(initial, stream, indent=2)


def check_pci(expected, actual):
    pattern = r'[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]'
    expected, actual = expected.strip().lower(), actual.strip().lower()
    if not re.fullmatch(pattern, expected) or expected != actual:
        raise ValueError('Actual device PCI differs from admitted card: ' + actual)


def verify_null_scratch(llir, profile_scratch_size):
    lines = llir.splitlines()
    definitions = [line for line in lines if line.startswith('define ') and 'amdgpu_kernel' in line]
    if len(definitions) != 1 or profile_scratch_size != 0:
        raise ValueError('Scratch requirement is unknown or nonzero')
    signature = definitions[0]
    arguments = signature.split('(', 1)[1].rsplit(')', 1)[0].split(',')
    if len(arguments) != 5:
        raise ValueError('Expected three data pointers and two scratch pointers')
    body = '\n'.join(lines[lines.index(signature) + 1:])
    for argument in arguments[3:]:
        name = re.search(r'(%[\w.]+)\s*$', argument)
        if 'readnone' not in argument or name is None:
            raise ValueError('Scratch pointer is not marked readnone')
        if re.search(re.escape(name.group(1)) + r'(?![\w.])', body):
            raise ValueError('Scratch pointer is referenced by executable IR')
    return dict(verified=True, scratch_arguments=2, profile_scratch_size=0,
                evidence='Both LLVM scratch arguments readnone and unused')
