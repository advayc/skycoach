import json

import pytest

from tools.dashboard import paired, summarize


def sim_row(*, seed, seat, result, opponent="scripted", mode="coach", level=13,
            deck="main", other="royal-hogs", **counts):
    row = dict(
        seed=seed,
        seat=seat,
        deck=deck,
        other=other,
        level=level,
        opponent=opponent,
        mode=mode,
        result=result,
        plays=0,
        abilities=0,
        decisions=0,
        illegal=0,
        closed=0,
        not_modelled=0,
        refused=0,
    )
    row.update(counts)
    return row


def write_report(path, rows):
    path.write_text(json.dumps(rows))
    return path


def test_summarize_aggregates_simulator_rows_without_counting_orphans_as_pairs(tmp_path):
    rows = [
        sim_row(seed=1, seat=0, result="win", plays=2, decisions=8, closed=1,
                abilities=1, illegal=0, not_modelled=2, refused=1),
        sim_row(seed=1, seat=1, result="loss", plays=3, decisions=9, closed=2,
                abilities=0, illegal=1, not_modelled=1, refused=2),
        sim_row(seed=2, seat=0, result="draw", plays=1, decisions=4, closed=0,
                abilities=2, illegal=0, not_modelled=0, refused=0),
        sim_row(seed=2, seat=1, result="fault", plays=0, decisions=2, closed=1,
                abilities=0, illegal=2, not_modelled=3, refused=1),
        sim_row(seed=3, seat=0, result="win", plays=4, decisions=10, closed=0,
                abilities=1, illegal=0, not_modelled=1, refused=0),
        sim_row(seed=5, seat=0, result="unfinished"),
        sim_row(seed=4, seat=0, result="loss", opponent="kylmaro", mode="sample",
                level=11, deck="bridge-spam"),
    ]
    result = summarize(write_report(tmp_path / "sim.json", rows))
    by_group = {(s["mode"], s["opponent"], s["level"]): s for s in result}

    coach = by_group[("coach", "scripted", 13)]
    assert (coach["n"], coach["wins"], coach["losses"], coach["draws"], coach["faults"]) == (
        6, 2, 1, 1, 2
    )
    assert coach["pairs"] == 2
    assert coach["ci"] is None
    assert (coach["decisions"], coach["played"], coach["blocked"]) == (33, 10, 4)
    assert (coach["abilities"], coach["illegal"], coach["unmodelled"], coach["refused"]) == (
        4, 3, 7, 4
    )
    assert coach["decks"] == 1

    sample = by_group[("sample", "kylmaro", 11)]
    assert (sample["n"], sample["wins"], sample["losses"], sample["faults"]) == (1, 0, 1, 0)
    assert sample["pairs"] == 0 and sample["ci"] is None


def test_summarize_bootstraps_only_when_every_row_is_in_a_complete_pair(tmp_path):
    rows = []
    for seed in range(5):
        rows.extend([
            sim_row(seed=seed, seat=0, result="win" if seed % 2 == 0 else "loss"),
            sim_row(seed=seed, seat=1, result="draw" if seed == 0 else "loss"),
        ])
    report = write_report(tmp_path / "paired.json", rows)

    first = summarize(report)[0]
    assert first["pairs"] == 5
    assert len(first["ci"]) == 2 and first["ci"][0] <= first["ci"][1]
    assert summarize(report)[0]["ci"] == first["ci"]

    rows.append(sim_row(seed=99, seat=0, result="win"))
    incomplete = summarize(write_report(tmp_path / "incomplete.json", rows))[0]
    assert incomplete["pairs"] == 5 and incomplete["ci"] is None


def test_summarize_reports_absent_or_empty_input_as_no_rows(tmp_path):
    assert summarize(tmp_path / "missing.json") == []
    assert summarize(write_report(tmp_path / "empty.json", [])) == []


def paired_rows(opponent):
    before, after = [], []
    for seed in range(20):
        for seat in (0, 1):
            old = "loss"
            new = "win" if seed < 10 and seat == 0 else "loss"
            before.append(sim_row(seed=seed, seat=seat, result=old, opponent=opponent))
            after.append(sim_row(seed=seed, seat=seat, result=new, opponent=opponent, mode="projection"))

    # Incomplete or invalid games must not change the 20 complete, valid pairs.
    before.append(sim_row(seed=30, seat=0, result="win", opponent=opponent))
    after.append(sim_row(seed=30, seat=0, result="win", opponent=opponent, mode="projection"))
    for seat in (0, 1):
        before.append(sim_row(seed=31, seat=seat, result="fault", opponent=opponent))
        after.append(sim_row(seed=31, seat=seat, result="unfinished", opponent=opponent,
                             mode="projection"))
    return before, after


def test_paired_resamples_complete_seat_pairs_and_excludes_invalid_games():
    before, after = [], []
    for opponent in ("scripted", "kylmaro"):
        old, new = paired_rows(opponent)
        before.extend(old)
        after.extend(new)

    summary = paired(before, list(reversed(after)))
    assert [row["opponent"] for row in summary] == ["scripted", "kylmaro"]
    for row in summary:
        assert (row["n"], row["pairs"]) == (40, 20)
        assert (row["control"], row["coach"], row["gained"], row["lost"]) == (0, 10, 10, 0)
        assert row["delta"] == 0.25
        assert len(row["ci"]) == 2 and row["ci"][0] <= row["delta"] <= row["ci"][1]
    assert paired(before, list(reversed(after))) == summary


@pytest.mark.parametrize("pair_count", [19, 21])
def test_paired_only_emits_the_expected_complete_pair_count(pair_count):
    before, after = [], []
    for seed in range(pair_count):
        for seat in (0, 1):
            before.append(sim_row(seed=seed, seat=seat, result="loss"))
            after.append(sim_row(seed=seed, seat=seat, result="win", mode="projection"))
    assert paired(before, after) == []


def test_paired_rejects_duplicate_simulator_rows():
    row = sim_row(seed=1, seat=0, result="win")
    with pytest.raises(ValueError, match="Duplicated simulation row"):
        paired([row, row], [])
