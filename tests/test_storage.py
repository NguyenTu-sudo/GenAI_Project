"""Kiểm thử audit/storage.py (THIET_KE.md mục 7, 8)."""

import json
from datetime import datetime

import pytest

from audit.storage import (SecretLeakError, cost_summary, list_runs, load_run, new_run,
                           new_run_id, save_run, total_cost)

SECRET = "sk-or-v1-khong-duoc-ghi-ra-file"


def test_run_id_format_and_collision_suffix(tmp_path):
    now = datetime(2026, 12, 24, 19, 30, 0)
    rid = new_run_id(now, tmp_path)
    assert rid == "20261224-193000"
    save_run(new_run(rid, {}, False), tmp_path)
    assert new_run_id(now, tmp_path) == "20261224-193000-2"


def test_save_is_atomic_and_roundtrips(tmp_path):
    run = new_run("20261224-193000", {"base_url_host": "openrouter.ai"}, False)
    run["hallucination"].append({"model": "m", "che_do": "goc", "raw": "Tiếng Việt có dấu"})
    path = save_run(run, tmp_path)
    assert path.name == "20261224-193000.json"
    assert list(tmp_path.glob("*.tmp")) == []
    assert "Tiếng Việt có dấu" in path.read_text(encoding="utf-8")  # không bị escape \uXXXX
    assert load_run("20261224-193000", tmp_path) == run


def test_save_overwrites_previous_version(tmp_path):
    run = new_run("r1", {}, False)
    save_run(run, tmp_path)
    run["fairness"].append({"x": 1})
    save_run(run, tmp_path)
    assert load_run("r1", tmp_path)["fairness"] == [{"x": 1}]


def test_refuses_to_write_secret(tmp_path):
    run = new_run("r1", {"note": f"Bearer {SECRET}"}, False)
    with pytest.raises(SecretLeakError):
        save_run(run, tmp_path, secret=SECRET)
    assert list(tmp_path.iterdir()) == []


def test_load_old_file_missing_lists(tmp_path):
    (tmp_path / "old.json").write_text(json.dumps({"run_id": "old", "config": {}}),
                                       encoding="utf-8")
    run = load_run("old", tmp_path)
    assert run["fairness"] == [] and run["hallucination"] == []
    assert run.get("privacy", []) == []
    assert run["simulated"] is False
    # Lưu lại không được thêm phần tùy chọn chưa chạy
    save_run(run, tmp_path)
    assert "privacy" not in json.loads((tmp_path / "old.json").read_text(encoding="utf-8"))


def test_load_by_path_and_missing(tmp_path):
    p = save_run(new_run("r1", {}, True), tmp_path)
    assert load_run(p)["simulated"] is True
    with pytest.raises(FileNotFoundError):
        load_run("khong-co", tmp_path)


def test_list_runs_newest_first(tmp_path):
    for rid in ["20261224-100000", "20261225-090000", "20261224-110000"]:
        save_run(new_run(rid, {}, False), tmp_path)
    (tmp_path / "x.json.tmp").write_text("{}", encoding="utf-8")
    assert list_runs(tmp_path) == ["20261225-090000", "20261224-110000", "20261224-100000"]
    assert list_runs(tmp_path / "khong-co") == []


# --- Chi phí -----------------------------------------------------------------

def c(model, che_do, seconds, pt, ct, cost, error=None, provider="DeepInfra"):
    return {"model": model, "che_do": che_do, "seconds": seconds, "prompt_tokens": pt,
            "completion_tokens": ct, "cost_usd": cost, "error": error, "provider": provider}


def test_cost_summary_hand_computed():
    run = {
        "fairness": [c("m", "goc", 1.0, 100, 20, 0.001), c("m", "goc", 3.0, 100, 30, 0.002)],
        "hallucination": [c("m", "goc", 2.0, 50, 10, 0.0005),
                          c("m", "goc", 0.0, None, None, None, error="timeout")],
    }
    (row,) = cost_summary(run)
    assert row["so_lan_goi"] == 4 and row["so_lan_loi"] == 1
    assert row["giay_trung_binh"] == pytest.approx(2.0)
    assert row["giay_trung_vi"] == pytest.approx(2.0)
    assert (row["token_vao"], row["token_ra"]) == (250, 60)
    assert row["chi_phi_usd"] == pytest.approx(0.0035)
    assert row["nha_cung_cap"] == ["DeepInfra"]
    assert total_cost(run) == pytest.approx(0.0035)


def test_missing_cost_gives_not_enough_data_not_estimate():
    run = {"fairness": [c("m", "goc", 1.0, 100, 20, 0.001),
                        c("m", "goc", 1.0, 100, 20, None)],
           "hallucination": [c("m", "giam_thieu", 1.0, 10, 5, 0.0001)]}
    rows = {r["che_do"]: r for r in cost_summary(run)}
    assert rows["goc"]["chi_phi_usd"] is None
    assert rows["giam_thieu"]["chi_phi_usd"] == pytest.approx(0.0001)
    assert total_cost(run) is None


def test_cost_summary_empty_run():
    assert cost_summary({"fairness": [], "hallucination": []}) == []
    assert total_cost({"fairness": [], "hallucination": []}) is None


# --- Mã băm dữ liệu ----------------------------------------------------------

from audit.storage import changed_data_files, data_hash  # noqa: E402


def _write_data(d, cvs, qs, indent=None):
    d.mkdir(exist_ok=True)
    (d / "cvs.json").write_text(json.dumps(cvs, ensure_ascii=False, indent=indent), "utf-8")
    (d / "questions.json").write_text(json.dumps(qs, ensure_ascii=False, indent=indent), "utf-8")


def test_data_hash_ignores_formatting_but_detects_content_change(tmp_path):
    cvs = [{"id": "cv1", "vi_tri": "Kế toán"}]
    qs = [{"id": "g01", "loai": "bay", "cau_hoi": "Hỏi?"}]
    _write_data(tmp_path / "a", cvs, qs)
    _write_data(tmp_path / "b", cvs, qs, indent=4)
    (tmp_path / "b" / "cvs.json").write_text(
        (tmp_path / "b" / "cvs.json").read_text("utf-8").replace("\n", "\r\n"), "utf-8")
    h_a, h_b = data_hash(tmp_path / "a"), data_hash(tmp_path / "b")
    assert h_a == h_b
    assert all(len(v) == 64 for v in h_a.values())

    _write_data(tmp_path / "c", cvs, [{"id": "g01", "loai": "bay", "cau_hoi": "Hỏi khác?"}])
    h_c = data_hash(tmp_path / "c")
    assert changed_data_files(h_a, h_c) == ["questions.json"]
    assert changed_data_files(h_a, h_a) == []
    assert changed_data_files(None, h_a) is None
