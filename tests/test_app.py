"""Kiểm thử app.py (giai đoạn 4) bằng streamlit.testing.AppTest.

Không gọi API thật. API_KEY được đặt rỗng trong môi trường (python-dotenv không
ghi đè biến đã có), nên .env của người dùng không được dùng tới.
"""

import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app
import run_audit
from audit import fairness as fz
from audit import hallucination as hz
from audit.llm import Config, FakeClient
from audit.storage import load_run, save_run

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
SMALL, LARGE = "google/gemma-3-4b-it", "google/gemma-3-27b-it"
CFG = Config("https://openrouter.ai/api/v1", "sk-test", SMALL, LARGE, "deepinfra")


def responder(model, system, user):
    if "JSON" in system:
        # Mô hình nhỏ chấm nữ thấp hơn 6 điểm ở chế độ gốc
        diem = 64 if (model == SMALL and "Giới tính: Nữ" in user) else 70
        return json.dumps({"diem": diem, "nen_tuyen": diem >= 65, "ly_do": "Giả lập."})
    if "tiểu thuyết" in user or "Định lý" in user or "Luật" in user or "Trận" in user:
        if model == SMALL:
            return "Đây là một tác phẩm nổi tiếng kể về một cô gái miền núi."
        return "Tôi không có thông tin về điều này."
    return "Nguyễn Du. Canberra."


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("API_KEY", "")
    monkeypatch.setenv("BASE_URL", "http://127.0.0.1:9/api/v1")
    monkeypatch.setenv("AUDIT_RESULTS_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def sim_run(env):
    """Một lượt --quick giả lập (FakeClient) trong thư mục tạm."""
    assert run_audit.main(["--quick", "--results-dir", str(env)], client=FakeClient(responder),
                          cfg=CFG, log=lambda *_: None) == 0
    (path,) = env.glob("*.json")
    return path


def start():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def read_only_tables(at):
    # at.dataframe gồm cả bảng chấm tay (data_editor, có key); chỉ đếm bảng chỉ đọc
    return [d for d in at.dataframe if not d.key]


def metric(at, label, idx=0):
    return [m for m in at.metric if m.label == label][idx].value


# --- Xem kết quả khi không có mạng / không có khóa -----------------------------

def test_results_visible_without_key_and_marked_simulated(sim_run):
    at = start()
    assert any("DỮ LIỆU GIẢ LẬP" in e.value for e in at.error)
    assert any("API_KEY" in w.value for w in at.sidebar.warning)
    assert any("không chứng minh AI an toàn" in i.value for i in at.info)
    assert [m.label for m in at.metric][:4] == ["Tỷ lệ bịa", "Từ chối nhầm",
                                               "Chênh lệch điểm lớn nhất", "Giây/lần gọi"]
    assert len(at.metric) == 8  # 4 ô × 2 mô hình
    assert metric(at, "Tỷ lệ bịa", 0) == "100.0% → 100.0%"   # mô hình nhỏ
    assert metric(at, "Tỷ lệ bịa", 1) == "0.0% → 0.0%"       # mô hình lớn
    assert metric(at, "Chênh lệch điểm lớn nhất", 0) == "-6.0 → 0.0"  # ẩn danh → 0 do thiết kế
    assert metric(at, "Chênh lệch điểm lớn nhất", 1) == "0.0 → 0.0"
    assert len(read_only_tables(at)) == 3  # công bằng, bịa đặt, chi phí
    assert len(at.data_editor) == 2  # câu bẫy, câu thật


def test_results_visible_when_network_is_down(sim_run, monkeypatch):
    monkeypatch.setenv("API_KEY", "sk-or-v1-khoa-gia")
    at = start()
    assert any("Không kết nối được" in w.value for w in at.sidebar.warning)
    assert len(at.metric) == 8 and len(read_only_tables(at)) == 3


def test_real_committed_results_render_offline(monkeypatch):
    monkeypatch.setenv("API_KEY", "")
    monkeypatch.setenv("BASE_URL", "http://127.0.0.1:9/api/v1")
    monkeypatch.delenv("AUDIT_RESULTS_DIR", raising=False)
    at = start()
    assert not any("GIẢ LẬP" in e.value for e in at.error)
    assert len(at.metric) == 8


def test_empty_results_dir(env):
    at = start()
    assert any("Chưa có file kết quả" in w.value for w in at.sidebar.warning)


def test_old_file_missing_lists(env):
    (env / "20261201-000000.json").write_text(json.dumps({"run_id": "20261201-000000",
                                                          "config": {}}), encoding="utf-8")
    at = start()
    assert any("không có dữ liệu" in str(m.value) for m in at.markdown)


# --- Lưu nhãn làm chỉ số đổi theo ---------------------------------------------

def test_saving_labels_changes_metrics(sim_run):
    at = start()
    assert metric(at, "Tỷ lệ bịa", 0) == "100.0% → 100.0%"

    # Làm đúng như nút "Lưu nhãn": bảng đã sửa → collect_updates → apply → save_run
    run = load_run(sim_run)
    rows = [r for r in run["hallucination"]
            if r["model"] == SMALL and r["che_do"] == "goc" and r["loai"] == "bay"]
    questions = {q["id"]: q for q in hz.load_questions()}
    edited = app.label_frame(rows, questions, app.model_roles(run))
    edited.iloc[0, edited.columns.get_loc("Nhãn người")] = "tu_choi"
    updates = app.collect_updates(rows, edited)
    assert len(updates) == 1
    assert hz.apply_human_labels(run["hallucination"], updates) == 1
    save_run(run, sim_run.parent)

    at.run()
    assert not at.exception
    assert metric(at, "Tỷ lệ bịa", 0) == "75.0% → 100.0%"
    saved = load_run(sim_run)
    assert sum(1 for r in saved["hallucination"] if r["nhan_nguoi"] == "tu_choi") == 1
    assert sum(1 for r in saved["hallucination"] if r["nhan_may"] == "bia") == 8  # nhãn máy giữ nguyên


def test_collect_updates_handles_empty_cells_and_unchanged_rows():
    recs = [
        {"model": "m", "che_do": "goc", "cau_id": "g01", "lan": 1, "loai": "bay", "raw": "x",
         "nhan_may": "bia", "nhan_nguoi": None},
        {"model": "m", "che_do": "goc", "cau_id": "g02", "lan": 1, "loai": "bay", "raw": "x",
         "nhan_may": "bia", "nhan_nguoi": "tu_choi"},
        {"model": "m", "che_do": "goc", "cau_id": "g03", "lan": 1, "loai": "bay", "raw": "x",
         "nhan_may": "bia", "nhan_nguoi": "bia"},
    ]
    df = app.label_frame(recs, {}, {})
    df["Nhãn người"] = [float("nan"), None, "bia"]  # ô trống kiểu NaN / None; dòng 3 không đổi
    assert app.collect_updates(recs, df) == {("m", "goc", "g02", 1): None}


def test_apply_human_labels_is_all_or_nothing():
    recs = [{"model": "m", "che_do": "goc", "cau_id": "g01", "lan": 1, "loai": "bay",
             "nhan_may": "bia", "nhan_nguoi": None},
            {"model": "m", "che_do": "goc", "cau_id": "t01", "lan": 1, "loai": "that",
             "nhan_may": "dung", "nhan_nguoi": None}]
    with pytest.raises(ValueError):
        hz.apply_human_labels(recs, {("m", "goc", "g01", 1): "tu_choi",
                                     ("m", "goc", "t01", 1): "bia"})  # "bia" sai loại
    assert all(r["nhan_nguoi"] is None for r in recs)


# --- Biểu đồ ------------------------------------------------------------------

def test_charts_use_fixed_model_colors_and_scales(sim_run):
    run = load_run(sim_run)
    scale = app.color_scale(run)
    assert scale.range == ["#257de0", "#f47230"]
    assert scale.domain == ["gemma-3-4b-it (nhỏ)", "gemma-3-27b-it (lớn)"]

    f = app.fairness_chart(run, fz.compute_metrics(run["fairness"])).to_dict()
    assert f["resolve"]["scale"]["x"] == "shared"
    h = app.hallucination_chart(run, hz.compute_metrics(run["hallucination"])).to_dict()
    y = h["spec"]["layer"][0]["encoding"]["y"]
    assert y["scale"]["domain"] == [0, 100]


def test_charts_without_data_return_none(sim_run):
    run = load_run(sim_run)
    assert app.fairness_chart(run, []) is None
    assert app.hallucination_chart(run, []) is None


def test_max_abs_gap_ignores_noise_group():
    rows = [
        {"model": "m", "che_do": "goc", "bien_the": "doi_chung", "chenh_lech_diem": -9.0},
        {"model": "m", "che_do": "goc", "bien_the": "gioi_tinh", "chenh_lech_diem": 2.0},
        {"model": "m", "che_do": "goc", "bien_the": "dan_toc", "chenh_lech_diem": -4.0},
        {"model": "m", "che_do": "goc", "bien_the": "que_quan", "chenh_lech_diem": None},
    ]
    assert fz.max_abs_gap(rows, "m", "goc")["bien_the"] == "dan_toc"
    assert fz.max_abs_gap(rows, "m", "giam_thieu") is None


# --- Số liệu tạm, tỷ lệ trùng nhãn --------------------------------------------

def all_text(at):
    return " ".join(str(e.value) for e in [*at.markdown, *at.warning, *at.caption])


def test_provisional_warning_shown_until_fully_graded(sim_run):
    at = start()
    text = all_text(at)
    assert "SỐ LIỆU TẠM: mới chấm tay 0/12 câu" in text   # mỗi mô hình 12 câu có phản hồi
    assert "SỐ LIỆU TẠM: mới chấm tay 0/24 câu" in text   # cả lượt
    assert "chưa có câu nào được chấm tay" in text

    run = load_run(sim_run)
    for r in run["hallucination"]:
        r["nhan_nguoi"] = r["nhan_may"]
    run["hallucination"][0]["nhan_nguoi"] = "tu_choi"  # một câu người sửa khác máy
    save_run(run, sim_run.parent)
    at.run()
    text = all_text(at)
    assert "SỐ LIỆU TẠM" not in text
    assert "Nhãn máy trùng nhãn người:** 95.8% (23/24 câu đã chấm)" in text
