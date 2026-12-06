"""Training-only workbook updates preserve every unrelated XML member/cell."""
import importlib.util
from pathlib import Path
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]


def tool():
    spec = importlib.util.spec_from_file_location('training_workbook', ROOT / 'tools/update_training_workbook.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def workbook(tmp_path):
    p = tmp_path / 'source.xlsx'
    with zipfile.ZipFile(p, 'w') as z:
        z.writestr('xl/workbook.xml', '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="H100" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr('xl/_rels/workbook.xml.rels', '<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr('xl/worksheets/sheet1.xml', '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="2"><c r="A2" t="inlineStr"><is><t>mm</t></is></c><c r="E2"><v>123</v></c><c r="N2" t="inlineStr"><is><t>推理</t></is></c></row>'
            '<row r="9"><c r="A9" t="inlineStr"><is><t>mm</t></is></c><c r="E9" s="14"/><c r="F9" s="14"/><c r="G9" s="14"/><c r="N9" t="inlineStr"><is><t>训练反向</t></is></c><c r="O9" t="inlineStr"><is><t>旧备注</t></is></c></row>'
            '</sheetData></worksheet>')
        z.writestr('xl/styles.xml', b'UNMODIFIED_STYLE_BYTES')
    return p


def test_patch_training_cell_only_and_preserve_original(tmp_path):
    m = tool()
    source = workbook(tmp_path)
    before = source.read_bytes()
    destination = tmp_path / 'result.xlsx'
    changes = [{'sheet': 'H100', 'phase': '训练反向', 'operator': 'mm', 'values': {'E': 42.5, 'O': '证据 <已核对>'}}]
    audit = m.update(source, destination, changes)
    assert source.read_bytes() == before
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(destination) as new:
        assert old.read('xl/styles.xml') == new.read('xl/styles.xml')
        a, b = old.read('xl/worksheets/sheet1.xml').decode(), new.read('xl/worksheets/sheet1.xml').decode()
        assert a[a.index('<row r="2"'):a.index('</row>')+6] in b
        assert '<c r="E9" s="14"><v>42.5</v></c>' in b
        assert '&lt;已核对&gt;' in b
    assert len(audit['cells']) == 2


@pytest.mark.parametrize('change', [
    {'phase': '推理'}, {'operator': 'nonexistent'}, {'values': {'N': '推理'}},
    {'values': {'F': float('nan')}}, {'values': {'E': -1}},
])
def test_refuse_wrong_scope_or_invalid_time(tmp_path, change):
    m = tool()
    source = workbook(tmp_path)
    record = dict(sheet='H100', phase='训练反向', operator='mm', values={'E': 12.})
    record.update(change)
    with pytest.raises(ValueError):
        m.update(source, tmp_path / 'result.xlsx', [record])
    assert not (tmp_path / 'result.xlsx').exists()


def test_never_overwrite_input_or_existing_output(tmp_path):
    m = tool()
    source = workbook(tmp_path)
    with pytest.raises(ValueError):
        m.update(source, source, [])


def test_ratio_formula_and_numeric_cache_are_preserved(tmp_path):
    m = tool()
    source = workbook(tmp_path)
    destination = tmp_path / 'result.xlsx'
    m.update(source, destination, [dict(sheet='H100', phase='训练反向', operator='mm',
        values={'E': 12., 'F': 8., 'G': {'formula': 'E9/F9', 'cached': 1.5}})])
    with zipfile.ZipFile(destination) as z:
        xml = z.read('xl/worksheets/sheet1.xml').decode()
        assert '<c r="G9" s="14"><f>E9/F9</f><v>1.5</v></c>' in xml


@pytest.mark.parametrize('ratio', [
    {'formula': 'E2/F2', 'cached': 1.5},
    {'formula': 'E9/F9', 'cached': 2.},
    {'formula': 'E9/F9', 'cached': float('nan')},
    {'formula': 'HYPERLINK("https://example.com")', 'cached': 1.5},
])
def test_refuse_unrelated_or_stale_ratio(tmp_path, ratio):
    m = tool()
    source = workbook(tmp_path)
    destination = tmp_path / 'result.xlsx'
    with pytest.raises(ValueError):
        m.update(source, destination, [dict(sheet='H100', phase='训练反向', operator='mm',
            values={'E': 12., 'F': 8., 'G': ratio})])
    assert not destination.exists()
