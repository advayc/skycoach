"""Focused tests for tools.provenance: digest(), differences(), code(), path_for() and write().

No simulator needed.
"""
import hashlib
import json
import os
import sys
import types

import pytest

from tools import provenance as pv


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------- digest()

def test_digest_of_file_is_sha256_of_bytes(tmp_path):
    f = tmp_path / 'a.bin'
    f.write_bytes(b'hello')
    assert pv.digest(f) == sha(b'hello')
    assert pv.digest(str(f)) == sha(b'hello')  # accepts str


def test_digest_of_empty_directory_is_sha256_of_nothing(tmp_path):
    d = tmp_path / 'd'
    d.mkdir()
    assert pv.digest(d) == sha(b'')


def test_digest_of_directory_hashes_relative_paths_and_file_digests(tmp_path):
    d = tmp_path / 'd'
    (d / 'sub').mkdir(parents=True)
    (d / 'a.txt').write_bytes(b'A')
    (d / 'sub' / 'b.txt').write_bytes(b'B')
    expected = sha(b'a.txt\0-' + sha(b'A').encode() + b'\n' + b'sub/b.txt\0-' + sha(b'B').encode() + b'\n')
    assert pv.digest(d) == expected


def test_digest_of_directory_ignores_creation_order_and_location(tmp_path):
    one, two = tmp_path / 'one', tmp_path / 'two'
    one.mkdir(); two.mkdir()
    for name in ('a', 'b', 'c'):
        (one / name).write_bytes(name.encode())
    for name in ('c', 'a', 'b'):
        (two / name).write_bytes(name.encode())
    assert pv.digest(one) == pv.digest(two)


def test_digest_changes_with_content_rename_and_new_file(tmp_path):
    d = tmp_path / 'd'
    d.mkdir()
    (d / 'x').write_bytes(b'1')
    base = pv.digest(d)
    (d / 'x').write_bytes(b'2')
    changed = pv.digest(d)
    assert changed != base
    (d / 'x').rename(d / 'y')
    renamed = pv.digest(d)
    assert renamed != changed
    (d / 'z').write_bytes(b'')
    assert pv.digest(d) != renamed


def test_digest_ignores_pycache_and_pyc_files(tmp_path):
    d = tmp_path / 'pkg'
    (d / '__pycache__').mkdir(parents=True)
    (d / 'm.py').write_bytes(b'x = 1\n')
    base = pv.digest(d)
    (d / '__pycache__' / 'm.cpython-311.pyc').write_bytes(b'junk')
    (d / 'stray.pyc').write_bytes(b'junk')
    (d / '__pycache__' / 'notes.txt').write_bytes(b'junk')  # anything below __pycache__ is skipped
    assert pv.digest(d) == base


def test_digest_does_not_confuse_split_points_between_name_and_content(tmp_path):
    # Names and digests are separated by NUL and fixed-width hex, so these differ.
    one, two = tmp_path / 'one', tmp_path / 'two'
    one.mkdir(); two.mkdir()
    (one / 'ab').write_bytes(b'c')
    (two / 'a').write_bytes(b'bc')
    assert pv.digest(one) != pv.digest(two)


def test_digest_of_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        pv.digest(tmp_path / 'absent')


def test_digest_follows_file_symlinks_but_not_directory_symlinks(tmp_path):
    # Documents current behaviour on Python 3.11: files behind a symlinked directory are not hashed.
    real = tmp_path / 'real'
    real.mkdir()
    (real / 'f').write_bytes(b'data')
    d = tmp_path / 'd'
    d.mkdir()
    (d / 'file-link').symlink_to(real / 'f')
    with_file_link = pv.digest(d)
    assert with_file_link != sha(b'')
    (d / 'dir-link').symlink_to(real, target_is_directory=True)
    if sys.version_info < (3, 13):
        assert pv.digest(d) == with_file_link
    (real / 'f').write_bytes(b'other')
    assert pv.digest(d) != with_file_link  # the file link is still followed


def test_digest_ignores_ds_store(tmp_path):
    # Finder writes .DS_Store into any directory it opens.
    d = tmp_path / 'tables'
    d.mkdir()
    (d / 'cards.json').write_bytes(b'{}')
    base = pv.digest(d)
    (d / '.DS_Store').write_bytes(b'\0\0\0\1Bud1')
    assert pv.digest(d) == base


def test_digest_notices_mode_changes(tmp_path):
    # The executable bit of install/env/bin/env matters.
    d = tmp_path / 'install'
    d.mkdir()
    script = d / 'run'
    script.write_bytes(b'#!/bin/sh\n')
    os.chmod(script, 0o755)
    base = pv.digest(d)
    os.chmod(script, 0o644)
    assert pv.digest(d) != base


# ---------------------------------------------------------- differences()

def record(**over):
    base = dict(
        settings=dict(seed=1, batch=8, levels=[13]),
        code={'app/a.py': 'a1', 'tools/simulate.py': 's1'},
        inputs={'data/cards.json': 'c1', 'crforge/tables': 't1'},
        packages={'numpy': '2.4.6', 'jpype1': '1.8.1'},
        python='3.11.15',
        java='21.0.13.1+2-LTS',
        # Fields outside STABLE.
        sources={'crforge': 'abc'}, git={'commit': 'x', 'dirty': False}, machine='arm64', system='27.2.1',
        started='t0', seconds=1.0, complete=4, games=8)
    base.update(over)
    return base


def test_identical_records_have_no_differences():
    assert pv.differences(record(), record()) == []


def test_fields_outside_stable_never_count():
    new = record(sources={'crforge': 'zzz'}, git={'commit': 'y', 'dirty': True}, system='14.0',
                 started='t1', seconds=99, complete=8)
    assert pv.differences(record(), new) == []


@pytest.mark.parametrize('field,value', [('python', '3.12.1'), ('java', '17.0.1'), ('java', None), ('machine', 'x86_64')])
def test_scalar_fields_report_their_name(field, value):
    assert pv.differences(record(), record(**{field: value})) == [field]


def test_settings_report_the_changed_key():
    new = record(settings=dict(seed=1, batch=4, levels=[13]))
    assert pv.differences(record(), new) == ['settings: batch']


def test_settings_added_or_removed_keys_count_in_both_directions():
    extra = record(settings=dict(seed=1, batch=8, levels=[13], mixed=True))
    assert pv.differences(record(), extra) == ['settings: mixed']
    assert pv.differences(extra, record()) == ['settings: mixed']


def test_packages_report_changed_and_missing_versions():
    new = record(packages={'numpy': '2.5.0', 'jpype1': None})
    assert pv.differences(record(), new) == ['packages: jpype1, numpy']


def test_inputs_count_in_both_directions():
    # Unlike code, a digest present only in the old record is a difference.
    less = record(inputs={'data/cards.json': 'c1'})
    assert pv.differences(record(), less) == ['inputs: crforge/tables']
    assert pv.differences(less, record()) == ['inputs: crforge/tables']


def test_code_changed_file_counts():
    new = record(code={'app/a.py': 'a2', 'tools/simulate.py': 's1'})
    assert pv.differences(record(), new) == ['code: app/a.py']


def test_code_file_only_in_new_record_counts():
    new = record(code={'app/a.py': 'a1', 'tools/simulate.py': 's1', 'tools/extra.py': 'e1'})
    assert pv.differences(record(), new) == ['code: tools/extra.py']


def lazy_file(tmp_path, monkeypatch, data=b'late = 1\n'):
    """A module the earlier process imported lazily, still on disk under a temporary ROOT."""
    monkeypatch.setattr(pv, 'ROOT', tmp_path)
    f = tmp_path / 'app' / 'lazy.py'
    f.parent.mkdir(exist_ok=True)
    f.write_bytes(data)
    return sha(data)


def test_code_file_only_in_old_record_is_ignored_while_unchanged_on_disk(tmp_path, monkeypatch):
    old = record(code={'app/a.py': 'a1', 'tools/simulate.py': 's1', 'app/lazy.py': lazy_file(tmp_path, monkeypatch)})
    assert pv.differences(old, record()) == []


def test_code_file_only_in_old_record_counts_once_edited_or_removed(tmp_path, monkeypatch):
    old = record(code={'app/a.py': 'a1', 'tools/simulate.py': 's1', 'app/lazy.py': lazy_file(tmp_path, monkeypatch)})
    (tmp_path / 'app' / 'lazy.py').write_bytes(b'late = 2\n')
    assert pv.differences(old, record()) == ['code: app/lazy.py']
    (tmp_path / 'app' / 'lazy.py').unlink()
    assert pv.differences(old, record()) == ['code: app/lazy.py']


def test_code_reports_changed_and_old_only_files_together(tmp_path, monkeypatch):
    lazy_file(tmp_path, monkeypatch)
    old = record(code={'app/a.py': 'a1', 'tools/simulate.py': 's1', 'app/lazy.py': 'stale'})
    new = record(code={'app/a.py': 'a2', 'tools/simulate.py': 's1'})
    assert pv.differences(old, new) == ['code: app/a.py, app/lazy.py']


def test_missing_or_null_field_in_old_record_is_a_difference():
    old = record()
    del old['inputs']
    assert pv.differences(old, record()) == ['inputs']
    assert pv.differences(record(inputs=None), record()) == ['inputs']


def test_differences_follow_stable_order_and_list_four_keys_then_ellipsis():
    many = {f'app/m{i}.py': 'x' for i in range(6)}
    new = record(code={**many}, python='3.12.0')
    out = pv.differences(record(code={}), new)
    assert out == ['code: app/m0.py, app/m1.py, app/m2.py, app/m3.py …', 'python']


def test_differences_survive_a_json_round_trip():
    old = json.loads(json.dumps(record()))
    assert pv.differences(old, record()) == []


# ------------------------------------------------------------------ code()

def test_code_lists_project_files_only(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    for rel in ('app/a.py', 'tools/t.py', '.venv/lib/site.py', '.cache/research/x.py', 'data/notes.txt'):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(rel.encode())
    outside = tmp_path.parent / 'outside_provenance_test.py'
    outside.write_bytes(b'x')
    monkeypatch.setattr(pv, 'ROOT', root)
    for name, rel in [('t_app', 'app/a.py'), ('t_tools', 'tools/t.py'), ('t_venv', '.venv/lib/site.py'),
                      ('t_cache', '.cache/research/x.py'), ('t_txt', 'data/notes.txt')]:
        mod = types.ModuleType(name)
        mod.__file__ = str(root / rel)
        monkeypatch.setitem(sys.modules, name, mod)
    mod = types.ModuleType('t_outside')
    mod.__file__ = str(outside)
    monkeypatch.setitem(sys.modules, 't_outside', mod)
    monkeypatch.setitem(sys.modules, 't_nofile', types.ModuleType('t_nofile'))
    try:
        result = pv.code()
    finally:
        outside.unlink()
    assert result == {'app/a.py': sha(b'app/a.py'), 'tools/t.py': sha(b'tools/t.py')}


def test_code_digest_reflects_the_file_on_disk_now_not_the_loaded_version(tmp_path, monkeypatch):
    # provenance.code() is called again at the end of simulate.run() and only fills in modules
    # imported after the first call. A module imported mid-run and edited later is recorded with
    # the edited bytes. This documents that limit.
    root = tmp_path.resolve()
    f = root / 'app' / 'late.py'
    f.parent.mkdir()
    f.write_bytes(b'v1')
    monkeypatch.setattr(pv, 'ROOT', root)
    mod = types.ModuleType('t_late')
    mod.__file__ = str(f)
    monkeypatch.setitem(sys.modules, 't_late', mod)
    before = pv.code()
    f.write_bytes(b'v2')
    assert pv.code() != before


# -------------------------------------------------------- path_for(), write()

def test_path_for_replaces_the_report_suffix(tmp_path):
    assert pv.path_for(tmp_path / 'coach-final.json') == tmp_path / 'coach-final.meta.json'
    assert pv.path_for(tmp_path / 'run.v2.json') == tmp_path / 'run.v2.meta.json'


def test_write_is_atomic_sorted_and_leaves_no_temp_file(tmp_path):
    report = tmp_path / 'r.json'
    pv.write(report, {'b': 1, 'a': {'z': 1, 'y': 2}})
    target = pv.path_for(report)
    assert json.loads(target.read_text()) == {'a': {'y': 2, 'z': 1}, 'b': 1}
    assert target.read_text().index('"a"') < target.read_text().index('"b"')
    pv.write(report, {'c': 3})
    assert json.loads(target.read_text()) == {'c': 3}
    assert sorted(p.name for p in tmp_path.iterdir()) == ['r.meta.json']


def test_snapshot_names_a_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError, match='Missing input models/x.onnx'):
        pv.snapshot({}, {'models/x.onnx': tmp_path / 'x.onnx'})


def test_path_for_is_unique_per_report_name(tmp_path):
    assert pv.path_for(tmp_path / 'x.json') != pv.path_for(tmp_path / 'x.txt')
