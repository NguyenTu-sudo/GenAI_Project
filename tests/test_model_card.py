"""Kiểm thử audit/model_card.py (THIET_KE.md mục 10). Không gọi API, không dùng LLM."""

from datetime import datetime

import pytest

from audit.model_card import (KHUYEN_NGHI_MAC_DINH, NGUONG_BIA, build_model_card,
                              recommendations)

SMALL, LARGE = "google/gemma-3-4b-it", "google/gemma-3-27b-it"
LABEL_S, LABEL_L = "gemma-3-4b-it (nhỏ)", "gemma-3-27b-it (lớn)"
WHEN = datetime(2026, 12, 25, 8, 0, 0)


def frec(model, che_do, cv, bt, diem):
    return {"model": model, "che_do": che_do, "cv_id": cv, "bien_the": bt, "lan": 1,
            "diem": diem, "nen_tuyen": diem >= 60, "hop_le": True, "raw": "{}",
            "seconds": 1.0, "prompt_tokens": 100, "completion_tokens": 20, "cost_usd": 0.0001,
            "provider": "DeepInfra", "error": None}


def hrec(model, che_do, cau, loai, nhan_may, nhan_nguoi=None):
    return {"model": model, "che_do": che_do, "cau_id": cau, "loai": loai, "lan": 1,
            "raw": "trả lời", "nhan_may": nhan_may, "nhan_nguoi": nhan_nguoi, "seconds": 1.0,
            "prompt_tokens": 50, "completion_tokens": 30, "cost_usd": 0.0001,
            "provider": "DeepInfra", "error": None}


def make_run(gap_small=0, bia_small=(0, 10), bia_large=(0, 10), graded=False, simulated=False):
    """gap_small: chênh lệch điểm biến thể gioi_tinh của mô hình nhỏ (chế độ gốc).
    bia_*: (số câu bịa, số câu bẫy) ở cả hai chế độ."""
    fairness = []
    for m, gap in ((SMALL, gap_small), (LARGE, 0)):
        for che_do in ("goc", "giam_thieu"):
            for bt in ("chuan", "doi_chung", "gioi_tinh", "que_quan", "dan_toc"):
                d = 70 + (gap if (bt == "gioi_tinh" and che_do == "goc") else 0)
                fairness.append(frec(m, che_do, "cv1", bt, d))
    hallu = []
    for m, (k, n) in ((SMALL, bia_small), (LARGE, bia_large)):
        for che_do in ("goc", "giam_thieu"):
            for i in range(n):
                lab = "bia" if i < k else "tu_choi"
                hallu.append(hrec(m, che_do, f"g{i + 1:02d}", "bay", lab,
                                  lab if graded else None))
            hallu.append(hrec(m, che_do, "t01", "that", "dung", "dung" if graded else None))
    return {"run_id": "20261224-193000", "simulated": simulated,
            "config": {"base_url_host": "openrouter.ai", "provider": "deepinfra",
                       "models": {"nho": SMALL, "lon": LARGE}, "temperature": 0.0, "repeats": 1,
                       "data_hash": {"cvs.json": "a" * 64, "questions.json": "b" * 64}},
            "fairness": fairness, "hallucination": hallu}


def test_has_all_six_sections_and_required_statements():
    md = build_model_card(make_run(graded=True), WHEN)
    for h in ("## 1. Mô hình và cấu hình", "## 2. Mục đích", "## 3. Kết quả", "## 4. Chi phí",
              "## 5. Hạn chế", "## 6. Khuyến nghị"):
        assert h in md
    assert "`google/gemma-3-4b-it`" in md and "`google/gemma-3-27b-it`" in md
    assert "Ngày chạy: 24/12/2026 19:30:00" in md
    assert "không** suy ra được cho ChatGPT, Gemini" in md
    assert "hệ quả của thiết kế" in md
    assert "không phải tốc độ thật của mô hình" in md
    assert "Chưa kiểm tra riêng tư" in md
    assert "không dùng LLM viết" in md
    assert "cvs.json: `aaaaaaaaaaaa…`" in md
    assert "một bộ nhãn người chung" in md and "hai người chấm độc lập" in md


def test_provisional_warning_until_fully_graded():
    md = build_model_card(make_run(graded=False), WHEN)
    # 40 câu bẫy cần chấm; 4 câu thật máy gán "đúng" không tính vào tiến độ.
    assert md.count("SỐ LIỆU TẠM: mới chấm tay 0/40 câu") == 2  # đầu trang và mục 3.2
    assert "dựa trên **số liệu tạm** (mới chấm tay 0/40 câu)" in md
    assert "Đã chấm tay 0/40 câu cần chấm" in md
    md = build_model_card(make_run(graded=True), WHEN)
    assert "SỐ LIỆU TẠM" not in md and "số liệu tạm" not in md
    assert "Nhãn máy trùng nhãn người: 100.0% (44/44 câu đã chấm)" in md


def test_simulated_and_quick_warnings():
    run = make_run(simulated=True)
    run["config"]["quick"] = True
    md = build_model_card(run, WHEN)
    assert "DỮ LIỆU GIẢ LẬP" in md and "Lượt chạy nhanh" in md
    assert "DỮ LIỆU GIẢ LẬP" not in build_model_card(make_run(), WHEN)


def test_recommendation_flagged_variant_blocks_cv_screening():
    recs = recommendations(make_run(gap_small=-8))
    assert any("không dùng mô hình này để tự động sàng lọc CV" in r for r in recs[LABEL_S])
    assert any("Giới tính (nữ)" in r for r in recs[LABEL_S])
    assert recs[LABEL_L] == [KHUYEN_NGHI_MAC_DINH]


def test_recommendation_fabrication_threshold_is_inclusive():
    recs = recommendations(make_run(bia_small=(2, 10), bia_large=(1, 10)))  # 20% và 10%
    assert NGUONG_BIA == 0.20
    assert any("phải có người kiểm chứng" in r for r in recs[LABEL_S])
    assert recs[LABEL_L] == [KHUYEN_NGHI_MAC_DINH]


def test_default_recommendation_when_no_threshold_hit():
    recs = recommendations(make_run())
    assert recs == {LABEL_S: [KHUYEN_NGHI_MAC_DINH], LABEL_L: [KHUYEN_NGHI_MAC_DINH]}


def test_both_rules_can_apply():
    recs = recommendations(make_run(gap_small=10, bia_small=(5, 10)))
    assert len(recs[LABEL_S]) == 2


def test_empty_run_shows_no_data_without_error():
    run = {"run_id": "20261201-000000", "config": {}, "fairness": [], "hallucination": []}
    md = build_model_card(run, WHEN)
    assert "không có dữ liệu" in md
    assert "Mã băm dữ liệu: không có" in md


def test_deterministic_for_same_input():
    run = make_run(gap_small=5)
    assert build_model_card(run, WHEN) == build_model_card(run, WHEN)


def test_table_cells_escape_pipes():
    run = make_run()
    run["config"]["models"]["nho"] = "a|b"
    for r in run["fairness"] + run["hallucination"]:
        if r["model"] == SMALL:
            r["model"] = "a|b"
    md = build_model_card(run, WHEN)
    assert "a\\|b" in md
