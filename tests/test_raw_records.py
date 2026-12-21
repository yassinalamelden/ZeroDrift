import json
from zipfile import ZipFile

from data.feature_groups import feature_groups
from data.raw_records import flatten, raw_records


def test_feature_groups_cover_every_column_in_order():
    names = "general histogram byteentropy strings header section imports exports datadirectories richheader authenticode pefilewarnings".split()
    dims = [7, 256, 256, 177, 74, 224, 1282, 129, 34, 33, 8, 88]
    groups = feature_groups()
    assert list(groups) == names
    start = 0
    for name, dim in zip(names, dims):
        assert groups[name] == slice(start, start + dim)
        start += dim
    assert start == 2568


def archives(root):
    for split, weeks in [('train', [('2024-09-15', 'aab')]), ('test', [('2024-09-22', 'bc')])]:
        with ZipFile(root / f'Dot_Net_{split}.zip', 'w') as archive:
            for date, hashes in weeks:
                rows = [dict(sha256=h, file_type='Dot_Net') for h in hashes]
                rows.append(dict(sha256='x', file_type='Win64'))
                archive.writestr(date + '.jsonl', '\n'.join(map(json.dumps, rows)))
    return {'paths': {'data_root': root}, 'data': {'file_type': 'Dot_Net'}}


def test_raw_records_yields_each_file_once(tmp_path):
    assert [r['sha256'] for r in raw_records(archives(tmp_path), (52, 53))] == list('abc')


def test_raw_records_filters_weeks_and_sha(tmp_path):
    cfg = archives(tmp_path)
    assert [r['sha256'] for r in raw_records(cfg, (53, 53), {'a', 'c'})] == ['c']
    assert list(raw_records(cfg, (52, 53), set())) == []


def test_flatten_reads_the_profile_fields():
    record = dict(imports={'A.DLL': []}, section={'sections': [{'name': '.text'}]},
                  authenticode={'num_certs': 0}, general={'size': 15},
                  header={'coff': {'machine': 'x86'}, 'optional': {'subsystem': 'GUI',
                          'major_linker_version': 1, 'minor_linker_version': 0}},
                  caps=[{'Namespace': 'runtime/dotnet'}], file_property=['packed'],
                  detection_ratio='3/77')
    expected = dict(import_dll=['a.dll'], section_name=['.text'], signed=['no'],
                    machine=['x86'], subsystem=['GUI'], linker_version=['1.0'],
                    size_bucket=['2^3'], av_detections=['3'], file_property=['packed'],
                    caps_namespace=['runtime'])
    assert flatten(record) == expected
    assert flatten({}) == dict.fromkeys(expected, [])
