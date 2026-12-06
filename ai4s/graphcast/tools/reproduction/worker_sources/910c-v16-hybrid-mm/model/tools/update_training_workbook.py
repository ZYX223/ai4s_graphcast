#!/usr/bin/env python3
"""Apply explicit training-cell results without rewriting unrelated workbook XML.

Input: JSON list of {sheet, phase, operator, values: {column: value}}.
Only D:M/O of an existing 训练前向/训练反向 row can change. A G-column ratio
may be {"formula": "E17/F17", "cached": 1.2}; references must match that row.
Evidence must be
reviewed before calling this tool: this is a scoped writer, not a validator of
device correctness. Null clears a cell; unknown performance must not become 0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import posixpath
import re
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape
import zipfile

NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
REL = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
PHASES = {'训练前向', '训练反向'}
ALLOWED = set('DEFGHIJKLMO')


def cell_text(cell, strings):
    value = cell.find('m:v', NS)
    if cell.attrib.get('t') == 's':
        return strings[int(value.text)]
    if cell.attrib.get('t') == 'inlineStr':
        return ''.join(t.text or '' for t in cell.findall('.//m:t', NS))
    return value.text if value is not None else ''


def row_index(xml, strings):
    result = {}
    for row in ET.fromstring(xml).findall('m:sheetData/m:row', NS):
        cells = {re.sub(r'\d', '', c.attrib['r']): cell_text(c, strings) for c in row}
        key = cells.get('N'), cells.get('A')
        if key[0] in PHASES:
            if key in result:
                raise ValueError('Ambiguous duplicate training row: ' + str(key))
            result[key] = row.attrib['r']
    return result


def patch_cell(xml, ref, value):
    pattern = re.compile(r'<c\b([^>]*\br="' + re.escape(ref) + r'"[^>]*?)(?:\s*/>|>.*?</c>)', re.S)
    found = list(pattern.finditer(xml))
    if len(found) != 1:
        raise ValueError('Expected exactly one existing styled cell: ' + ref)
    attrs = re.sub(r'\s+t="[^"]*"', '', found[0].group(1)).rstrip()
    if value is None:
        replacement = '<c' + attrs + '/>'
    elif isinstance(value, (float, int)) and not isinstance(value, bool):
        if not math.isfinite(value) or value < 0:
            raise ValueError('Numeric measurements must be finite and nonnegative: ' + ref)
        replacement = '<c' + attrs + '><v>' + str(value) + '</v></c>'
    elif isinstance(value, str):
        replacement = '<c' + attrs + ' t="inlineStr"><is><t xml:space="preserve">' + escape(value) + '</t></is></c>'
    elif isinstance(value, dict) and set(value) == {'formula', 'cached'}:
        row = re.sub(r'\D', '', ref)
        if ref != 'G' + row or value['formula'] != f'E{row}/F{row}':
            raise ValueError('Only the same-row Native/FlagGems ratio formula is allowed: ' + ref)
        cached = value['cached']
        if isinstance(cached, bool) or not isinstance(cached, (int, float)) or not math.isfinite(cached) or cached <= 0:
            raise ValueError('Ratio cache must be finite and positive: ' + ref)
        replacement = '<c' + attrs + '><f>' + escape(value['formula']) + '</f><v>' + str(cached) + '</v></c>'
    else:
        raise ValueError('Unsupported cell value: ' + ref)
    old = found[0].group(0)
    return xml[:found[0].start()] + replacement + xml[found[0].end():], old, replacement


def update(source, destination, records):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve() or destination.exists():
        raise ValueError('Write to a new output file; never overwrite the source or an existing result')
    audit = dict(source=str(source.resolve()), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), cells=[])
    with zipfile.ZipFile(source) as original:
        strings = []
        if 'xl/sharedStrings.xml' in original.namelist():
            strings = [''.join(t.text or '' for t in si.findall('.//m:t', NS))
                       for si in ET.fromstring(original.read('xl/sharedStrings.xml'))]
        rels = {r.attrib['Id']: r.attrib['Target'] for r in ET.fromstring(original.read('xl/_rels/workbook.xml.rels'))}
        sheets = {}
        for sheet in ET.fromstring(original.read('xl/workbook.xml')).findall('m:sheets/m:sheet', NS):
            target = rels[sheet.attrib[REL]]
            sheets[sheet.attrib['name']] = target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/' + target)
        changed = {}
        touched = set()
        for record in records:
            if record['phase'] not in PHASES or record['sheet'] not in sheets:
                raise ValueError('Only known training sheets/rows may change')
            path = sheets[record['sheet']]
            xml = changed.get(path, original.read(path).decode('utf-8'))
            key = (record['phase'], record['operator'])
            rows = row_index(xml, strings)
            if key not in rows:
                raise ValueError('Training operator not found: ' + str(key))
            for column, value in record['values'].items():
                if column not in ALLOWED:
                    raise ValueError('Column is outside training measurements/notes: ' + column)
                ref = column + rows[key]
                if isinstance(value, dict):
                    # Require the measurement operands in this update, not an
                    # unverifiable stale formula cache from a different run.
                    native, gems = record['values'].get('E'), record['values'].get('F')
                    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0
                           for x in (native, gems)):
                        raise ValueError('Ratio formula requires positive Native/FlagGems measurements')
                    cache = value.get('cached')
                    if isinstance(cache, bool) or not isinstance(cache, (int, float)) or not math.isclose(cache, native / gems, rel_tol=1e-12):
                        raise ValueError('Ratio formula cache does not match measurements')
                if (path, ref) in touched:
                    raise ValueError('Duplicate change: ' + ref)
                touched.add((path, ref))
                xml, before, after = patch_cell(xml, ref, value)
                audit['cells'].append(dict(sheet=record['sheet'], cell=ref, phase=key[0], operator=key[1],
                                           old_xml=before, new_xml=after))
            ET.fromstring(xml)  # malformed replacements must fail before creating an output
            changed[path] = xml
        with zipfile.ZipFile(destination, 'x') as output:
            for member in original.infolist():
                content = changed[member.filename].encode('utf-8') if member.filename in changed else original.read(member.filename)
                output.writestr(member, content)
            output.comment = original.comment
    # Verify all unselected package members remain byte-identical when unpacked.
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(destination) as new:
        assert old.namelist() == new.namelist()
        assert all(old.read(p) == new.read(p) for p in old.namelist() if p not in changed)
    audit['output_sha256'] = hashlib.sha256(destination.read_bytes()).hexdigest()
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--changes', type=Path, required=True)
    args = p.parse_args()
    audit = update(args.source, args.output, json.loads(args.changes.read_text()))
    with args.output.with_suffix('.audit.json').open('x') as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(json.dumps({'updated_cells': len(audit['cells']), 'output': str(args.output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
