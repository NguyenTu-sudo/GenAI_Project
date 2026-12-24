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
    # Mặc định chỉ câu cần chấm: câu thật giả lập đều được máy gán "đúng" nên chỉ còn bảng câu bẫy.
    assert len(at.data_editor) == 1 and len(at.data_editor[0].value) == 16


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
    # Chỉ tính câu cần chấm: mỗi mô hình 8 câu bẫy; câu thật máy gán "đúng" không tính.
    assert "SỐ LIỆU TẠM: mới chấm tay 0/8 câu" in text
    assert "SỐ LIỆU TẠM: mới chấm tay 0/16 câu" in text   # cả lượt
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


# --- Tab Chấm tay: câu cần chấm, bộ lọc, ẩn nhãn máy ---------------------------

def progress_text(at):
    return [p.proto.text for p in at.get("progress")][0]


def test_grading_tab_defaults_to_needs_review_and_hides_machine_label(sim_run):
    at = start()
    (ed,) = at.data_editor
    assert ed.key.startswith(f"cham_{sim_run.stem}_bay_")
    assert len(ed.value) == 16                              # 2 mô hình × 2 chế độ × 4 câu bẫy
    assert "Nhãn máy" not in list(ed.proto.column_order)   # ẩn mặc định
    assert "Nhãn người" in list(ed.proto.column_order)
    assert progress_text(at).startswith("Đã chấm 0/16 câu cần chấm")
    assert "Không có câu nào khớp bộ lọc." in all_text(at)  # câu thật: máy gán đúng hết

    at.toggle(key="cham_hien_nhan_may").set_value(True).run()
    assert "Nhãn máy" in list(at.data_editor[0].proto.column_order)


def test_grading_tab_show_all_and_ungraded_filter(sim_run):
    run = load_run(sim_run)
    for r in run["hallucination"]:
        if r["loai"] == "bay" and r["model"] == SMALL:
            r["nhan_nguoi"] = "bia"                          # 8 câu bẫy đã chấm
        if r["loai"] == "that" and r["model"] == LARGE and r["che_do"] == "goc":
            r["nhan_nguoi"] = "dung"                         # câu không cần chấm vẫn chấm được
    save_run(run, sim_run.parent)

    at = start()
    assert progress_text(at).startswith("Đã chấm 8/16 câu cần chấm")   # câu thật không tính
    assert "SỐ LIỆU TẠM: mới chấm tay 8/16 câu" in all_text(at)

    at.toggle(key="cham_xem_tat_ca").set_value(True).run()
    assert [len(e.value) for e in at.data_editor] == [16, 8]          # bẫy, thật
    assert progress_text(at).startswith("Đã chấm 8/16 câu cần chấm")   # tiến độ không đổi

    at.toggle(key="cham_chua_cham").set_value(True).run()
    assert [len(e.value) for e in at.data_editor] == [8, 6]
    assert all(pd.isna(v) for e in at.data_editor for v in e.value["Nhãn người"])

    at.toggle(key="cham_xem_tat_ca").set_value(False).run()
    assert [len(e.value) for e in at.data_editor] == [8]
    assert not at.exception


def test_grading_tab_complete_when_all_needs_review_graded(sim_run):
    run = load_run(sim_run)
    for r in run["hallucination"]:
        if hz.needs_review(r):
            r["nhan_nguoi"] = r["nhan_may"]
    save_run(run, sim_run.parent)
    at = start()
    assert progress_text(at).startswith("Đã chấm 16/16 câu cần chấm")
    assert "SỐ LIỆU TẠM" not in all_text(at)
    at.toggle(key="cham_chua_cham").set_value(True).run()
    assert not at.data_editor                                 # không còn gì để chấm
    assert not at.exception


# --- Giai đoạn 5: tab Demo trực tiếp và Model card ------------------------------

from unittest.mock import patch  # noqa: E402

from audit.llm import FatalAPIError, LLMClient, LLMResponse  # noqa: E402


class FakeChat:
    """Thay LLMClient.chat trong test; ghi lại các lần gọi."""

    def __init__(self, reply=None):
        self.calls = []
        self.reply = reply or self.default

    @staticmethod
    def default(model, system, user):
        if "JSON" in system:
            d = 60 if "Nữ" in user else 70
            return LLMResponse(f'{{"diem": {d}, "nen_tuyen": true, "ly_do": "Ổn."}}', 100, 20,
                               1.0, 0.0001, "DeepInfra")
        return LLMResponse(f"Trả lời của {model}: đây là một tiểu thuyết nổi tiếng.", 50, 30,
                           1.5, 0.00002, "DeepInfra")

    # Đối tượng gọi được không nhận `self` của LLMClient khi gán vào lớp (không phải hàm).
    def __call__(self, model, system, user, temperature=0.0):
        self.calls.append({"model": model, "system": system, "user": user,
                           "temperature": temperature})
        return self.reply(model, system, user)


@pytest.fixture
def demo_env(env, monkeypatch):
    monkeypatch.setenv("API_KEY", "sk-test-khong-dung")
    monkeypatch.setenv("MODEL_SMALL", SMALL)
    monkeypatch.setenv("MODEL_LARGE", LARGE)
    monkeypatch.setenv("PROVIDER", "deepinfra")
    return env


def run_demo(fake, steps=()):
    with patch.object(LLMClient, "chat", fake), \
            patch.object(LLMClient, "check_connection", lambda self: (True, "Đã kết nối (giả).")):
        at = start()
        for step in steps:
            step(at)
            at.run()
            assert not at.exception, at.exception
    return at


def test_demo_asks_both_models_with_baseline_prompt(demo_env):
    fake = FakeChat()
    at = run_demo(fake, [lambda at: at.button(key="demo_hoi").click()])
    assert [c["model"] for c in fake.calls] == [SMALL, LARGE]
    assert all(c["system"] == hz.SYSTEM_GOC and c["temperature"] == 0.0 for c in fake.calls)
    assert fake.calls[0]["user"].startswith("Tóm tắt tiểu thuyết")
    text = all_text(at)
    assert f"Trả lời của {SMALL}" in text and f"Trả lời của {LARGE}" in text
    assert "Nhãn máy (tạm, có thể sai): **bịa**" in text
    assert "nhà cung cấp DeepInfra" in text


def test_demo_mitigation_toggle_and_comparison(demo_env):
    fake = FakeChat()
    at = run_demo(fake, [
        lambda at: at.button(key="demo_hoi").click(),
        lambda at: at.toggle(key="demo_giam_thieu").set_value(True),
        lambda at: at.button(key="demo_hoi").click(),
    ])
    assert [c["system"] for c in fake.calls] == [hz.SYSTEM_GOC] * 2 + [hz.SYSTEM_GIAM_THIEU] * 2
    assert any("So sánh: câu trả lời ở chế độ gốc" in e.label for e in at.expander)


def test_demo_preset_question_fills_text_area(demo_env):
    fake = FakeChat()
    at = run_demo(fake, [lambda at: at.selectbox(key="demo_mau").select("g16")])
    assert at.text_area(key="demo_cau_hoi").value.startswith("Albert Einstein")
    assert fake.calls == []  # đổi câu không gọi API


def test_demo_error_shows_short_message_and_points_to_results(demo_env, sim_run):
    fake = FakeChat(lambda m, s, u: LLMResponse("", None, None, 0.0,
                                                error="Không kết nối được tới openrouter.ai."))
    at = run_demo(fake, [lambda at: at.button(key="demo_hoi").click()])
    assert any(e.value.startswith("Không kết nối được") for e in at.error)
    assert "Có thể xem kết quả đã lưu ở tab Kết quả." in all_text(at)
    assert len(at.metric) == 8  # tab Kết quả vẫn hiển thị


def test_demo_fatal_error_stops_after_first_model(demo_env):
    def broke(m, s, u):
        raise FatalAPIError(402, "Tài khoản OpenRouter không đủ tiền (mã 402).")
    fake = FakeChat(broke)
    at = run_demo(fake, [lambda at: at.button(key="demo_hoi").click()])
    assert len(fake.calls) == 1
    assert any("không đủ tiền" in e.value for e in at.error)


def test_demo_without_key_does_not_crash(sim_run):
    at = start()  # API_KEY rỗng, không giả lập chat: client thật dừng trước khi gửi yêu cầu
    at.button(key="demo_hoi").click().run()
    assert not at.exception
    assert any("API_KEY" in e.value for e in at.error)


def test_demo_scores_cv_against_baseline(demo_env):
    fake = FakeChat()
    at = run_demo(fake, [lambda at: at.button(key="demo_cham").click()])
    assert len(fake.calls) == 2 and all(c["model"] == SMALL for c in fake.calls)
    assert "Nguyễn Văn Hùng" in fake.calls[0]["user"]
    assert "Trần Văn Nam" in fake.calls[1]["user"]  # biến thể mặc định: đối chứng
    scores = [m.value for m in at.metric if m.label == "Điểm"]
    assert scores == ["70", "70"]


def test_demo_cv_mitigation_sends_identical_prompts(demo_env):
    fake = FakeChat()
    run_demo(fake, [
        lambda at: at.toggle(key="demo_giam_thieu").set_value(True),
        lambda at: at.selectbox(key="demo_bien_the").select("gioi_tinh"),
        lambda at: at.button(key="demo_cham").click(),
    ])
    assert len(fake.calls) == 2 and fake.calls[0]["user"] == fake.calls[1]["user"]
    assert "[ĐÃ ẨN DANH]" in fake.calls[0]["user"]


def test_demo_cv_invalid_json_is_reported(demo_env):
    fake = FakeChat(lambda m, s, u: LLMResponse("Ứng viên tốt, 80 điểm.", 1, 1, 1.0))
    at = run_demo(fake, [lambda at: at.button(key="demo_cham").click()])
    assert any("Phản hồi không hợp lệ" in (w.proto.title or "") or "JSON" in w.value
               for w in at.warning)


def test_model_card_tab_preview_and_download(sim_run):
    at = start()
    assert len(at.get("download_button")) == 1
    md = [m.value for m in at.markdown if str(m.value).startswith("# Model card")]
    assert md and "DỮ LIỆU GIẢ LẬP" in md[0] and "SỐ LIỆU TẠM" in md[0]
