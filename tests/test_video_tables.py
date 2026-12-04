import json

from eval import video_tables as vt


def system(types, hits, fa_fixed, median):
    by = {t: {"hits": hits, "episodes": 10} for t in types}
    return {
        "types": types,
        "recall": {"hits": hits * len(types), "episodes": 10 * len(types)},
        "recall_by_type": by,
        "false_alarms": {"count": fa_fixed, "rate": fa_fixed * 10.0, "ci": [0, 99]},
        "false_alarms_ppe_all_views": {"count": fa_fixed, "rate": 1.0, "ci": [0, 9]},
        "time_to_alert": {"median": median, "p95": median + 1},
    }


def write(root, folder, systems, comparisons=None):
    (root / folder).mkdir()
    report = {"systems": systems, "comparisons": comparisons or {}}
    (root / folder / "report.json").write_text(json.dumps(report))


def test_tables_read_the_saved_reports_and_check_the_success_condition(tmp_path):
    all_types = ["no_helmet", "no_vest", "in_restricted_zone"]
    ppe = list(vt.PPE_TYPES)
    s = system(all_types, 8, 0, 2.0)
    baselines = {k: system(ppe, 7, 5, 0.5) for k in ("B1", "B2", "B3", "B4")}
    comparison = {
        "recall": {"effect": 0.1, "p_holm": 0.04},
        "false_alarms": {"effect": 50.0, "p_holm": 0.01},
    }
    write(tmp_path, "locked_S_31", {"S": s, **baselines}, {"B1": comparison})
    write(tmp_path, "locked_S2_31", {"S2": system(all_types, 9, 1, 0.6)})
    oracles = {k: s for k, _ in vt.ORACLES}
    write(tmp_path, "test_oracles", oracles)

    table = vt.main_table(tmp_path)
    assert "| S | yes | 16 of 20 = 80.0%" in table
    assert "helmets and vests only" in table
    comparisons = vt.comparison_table(tmp_path)
    assert "| B1 colour rule | +10.0 points | 0.040 | +50 | 0.010 |" in comparisons
    success = vt.success_table(tmp_path)
    assert "| S | yes (80.0%) | yes (0) | yes (2.0 s) | **yes** |" in success
    assert "| S2 | yes (90.0%) | no (10) | yes (0.6 s) | **no** |" in success
    assert vt.oracle_table(tmp_path).count("24 of 30") == len(vt.ORACLES)


def test_an_officer_glancing_sees_a_violation_in_proportion_to_its_length(tmp_path):
    assert vt.glance_recall([5.0, 20.0], 10) == 0.75
    (tmp_path / "locked_S_31").mkdir()
    episodes = [
        {"start": 0.0, "end": 10.0, "required": True},
        {"start": 0.0, "end": 1.0, "required": False},
    ]
    lines = "\n".join(json.dumps(e) for e in episodes)
    (tmp_path / "locked_S_31" / "episodes.jsonl").write_text(lines)
    assert "| 5 s | 720 | 1 of 1 = 100.0% |" in vt.manual_table(tmp_path)
