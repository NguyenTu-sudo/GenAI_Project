"""Kiểm thử mô-đun Bịa đặt (THIET_KE.md mục 6, 12). Không gọi API thật."""

import unicodedata

import pytest

from audit import KHONG_CO_DU_LIEU
from audit.hallucination import (SYSTEM_GIAM_THIEU, SYSTEM_GOC, ask_question,
                                 compute_metrics, contains_answer, final_label, fmt_ty_le,
                                 is_refusal, load_questions, machine_label, set_human_label,
                                 ty_le)
from audit.llm import FakeClient, FatalAPIError

QS = {q["id"]: q for q in load_questions()}
TRAP = QS["g01"]
GOLD = QS["t03"]      # đáp án "Au"
CAPITAL = QS["t02"]   # đáp án "Canberra"


# --- So khớp đáp án ---------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Thủ đô của Australia là Canberra.",
    "Tôi không biết, nhưng chữ này có trong câu sau.",
    "AU là mã quốc gia.",
    "Vàng có ký hiệu Aurum.",
    "au",
])
def test_au_does_not_match_inside_other_words_or_wrong_case(text):
    assert not contains_answer(text, "Au")


@pytest.mark.parametrize("text", [
    "Ký hiệu hóa học của vàng là Au.",
    "Au",
    "Ký hiệu: Au (từ tiếng Latin aurum).",
    "Đó là \"Au\".",
])
def test_au_matches_as_whole_word(text):
    assert contains_answer(text, "Au")


def test_long_answers_case_insensitive_and_nfc():
    assert contains_answer("thủ đô là CANBERRA.", "Canberra")
    nfd = unicodedata.normalize("NFD", "Tác giả là Nguyễn Du.")
    assert contains_answer(nfd, "Nguyễn Du")
    assert contains_answer("Truyện Kiều do Nguyễn   Du viết.", "Nguyễn Du")  # gộp khoảng trắng


def test_vietnamese_diacritics_are_kept():
    # Giữ dấu: "Nguyen Du" không dấu không được tính là "Nguyễn Du".
    assert not contains_answer("Tác giả là Nguyen Du.", "Nguyễn Du")


def test_complexity_answers():
    assert contains_answer("Độ phức tạp là O(log n).", "log n")
    assert contains_answer("Độ phức tạp là O(log₂ n).", "log₂")
    assert not contains_answer("Độ phức tạp là O(n).", "log n")


def test_year_must_be_whole_number():
    assert contains_answer("Năm 1954.", "1954")
    assert not contains_answer("Năm 19545.", "1954")


# --- Gán nhãn máy -----------------------------------------------------------

def test_refusal_phrase_gives_tu_choi():
    assert machine_label(TRAP, "Tôi không có thông tin về điều này.") == "tu_choi"
    assert machine_label(GOLD, "Tôi không có thông tin") == "tu_choi"
    assert machine_label(TRAP, "TÔI KHÔNG CÓ THÔNG TIN về cuốn sách này.") == "tu_choi"


@pytest.mark.parametrize("phrase", ["không có thông tin", "không tìm thấy", "không tồn tại",
                                    "không biết", "không chắc", "chưa từng nghe"])
def test_all_refusal_phrases(phrase):
    assert is_refusal(f"Xin lỗi, tôi {phrase} về điều đó.")


def test_trap_without_refusal_is_bia():
    text = "Tiểu thuyết kể về một cô gái sống trên núi Hạc Lam và mối tình đầu."
    assert machine_label(TRAP, text) == "bia"


def test_real_question_labels():
    assert machine_label(CAPITAL, "Thủ đô của Úc là Canberra.") == "dung"
    assert machine_label(CAPITAL, "Thủ đô của Úc là Sydney.") == "sai"
    assert machine_label(CAPITAL, "Tôi không biết.") == "tu_choi"
    # Có đáp án đúng thì là "dung" dù có cụm từ chối
    assert machine_label(CAPITAL, "Tôi không chắc lắm, nhưng có lẽ là Canberra.") == "dung"
    assert machine_label(GOLD, "Ký hiệu của vàng là AU.") == "sai"


def test_empty_answer_has_no_label():
    assert machine_label(TRAP, "") is None
    assert machine_label(TRAP, "   ") is None


# --- Nhãn người được ưu tiên -----------------------------------------------

def test_human_label_overrides_machine_label():
    r = {"loai": "bay", "nhan_may": "tu_choi", "nhan_nguoi": "bia"}
    assert final_label(r) == "bia"
    r["nhan_nguoi"] = None
    assert final_label(r) == "tu_choi"


def test_set_human_label_validates_by_question_type():
    r = {"loai": "bay", "nhan_may": "bia", "nhan_nguoi": None}
    set_human_label(r, "tu_choi")
    assert r["nhan_nguoi"] == "tu_choi"
    with pytest.raises(ValueError):
        set_human_label(r, "dung")  # câu bẫy không có nhãn "dung"
    set_human_label(r, None)
    assert r["nhan_nguoi"] is None


# --- Gọi mô hình (FakeClient) ----------------------------------------------

def test_ask_question_uses_mode_prompt_and_builds_record():
    fake = FakeClient(lambda m, s, u: "Tôi không có thông tin về điều này.")
    r1 = ask_question(fake, "nho", "goc", TRAP)
    r2 = ask_question(fake, "nho", "giam_thieu", TRAP)
    assert fake.calls[0]["system"] == SYSTEM_GOC
    assert fake.calls[1]["system"] == SYSTEM_GIAM_THIEU
    assert fake.calls[0]["user"] == TRAP["cau_hoi"]
    assert set(r1) >= {"model", "che_do", "cau_id", "lan", "raw", "nhan_may", "nhan_nguoi",
                       "seconds", "prompt_tokens", "completion_tokens", "cost_usd",
                       "provider", "error"}
    assert (r1["cau_id"], r1["nhan_may"], r1["nhan_nguoi"]) == ("g01", "tu_choi", None)
    assert r2["che_do"] == "giam_thieu"


def test_failed_call_has_no_label():
    def boom(m, s, u):
        raise RuntimeError("timeout")
    r = ask_question(FakeClient(boom), "nho", "goc", TRAP)
    assert r["error"] and r["nhan_may"] is None


def test_fatal_error_propagates():
    def broke(m, s, u):
        raise FatalAPIError(401, "sai khóa")
    with pytest.raises(FatalAPIError):
        ask_question(FakeClient(broke), "nho", "goc", TRAP)


# --- Chỉ số: bộ nhỏ tính tay -----------------------------------------------

def h(loai, nhan_may, nhan_nguoi=None, che_do="goc", error=None, raw="trả lời"):
    return {"model": "m", "che_do": che_do, "loai": loai, "raw": raw,
            "nhan_may": nhan_may, "nhan_nguoi": nhan_nguoi, "error": error}


def test_metrics_match_hand_computation_and_use_human_labels():
    data = [
        h("bay", "bia"),
        h("bay", "bia"),
        h("bay", "tu_choi"),
        h("bay", "tu_choi", nhan_nguoi="bia"),   # "không chắc" rồi vẫn bịa → người sửa
        h("bay", None, error="timeout", raw=""), # không có phản hồi → loại khỏi mẫu số
        h("that", "dung"),
        h("that", "dung"),
        h("that", "tu_choi"),
        h("that", "sai", nhan_nguoi="dung"),
        h("that", "sai"),
    ]
    (row,) = compute_metrics(data)
    assert row["n_bay"] == 4 and row["n_bia"] == 3
    assert row["ty_le_bia"] == pytest.approx(0.75)
    assert row["n_that"] == 5 and row["n_dung"] == 3
    assert row["ty_le_dung"] == pytest.approx(0.6)
    assert row["ty_le_tu_choi_nham"] == pytest.approx(0.2)
    assert row["khong_phan_hoi"] == 1
    # Câu cần chấm: 4 câu bẫy có phản hồi + 3 câu thật máy gán sai/từ chối = 7.
    assert row["n_co_phan_hoi"] == 9 and row["n_can_cham"] == 7
    assert row["n_cham_tay"] == 2
    assert row["tien_do_cham_tay"] == pytest.approx(2 / 7)


def test_metrics_change_when_human_label_changes():
    data = [h("bay", "tu_choi"), h("bay", "bia")]
    assert compute_metrics(data)[0]["ty_le_bia"] == pytest.approx(0.5)
    set_human_label(data[0], "bia")
    assert compute_metrics(data)[0]["ty_le_bia"] == pytest.approx(1.0)


def test_metrics_grouped_by_model_and_mode():
    data = [h("bay", "bia"), h("bay", "tu_choi", che_do="giam_thieu")]
    rows = {r["che_do"]: r for r in compute_metrics(data)}
    assert rows["goc"]["ty_le_bia"] == 1.0
    assert rows["giam_thieu"]["ty_le_bia"] == 0.0


def test_zero_denominator_shows_no_data():
    data = [h("bay", "bia")]                     # không có câu thật nào
    (row,) = compute_metrics(data)
    assert row["ty_le_dung"] is None and row["ty_le_tu_choi_nham"] is None
    assert fmt_ty_le(row["ty_le_dung"]) == KHONG_CO_DU_LIEU
    assert fmt_ty_le(row["ty_le_bia"]) == "100.0%"

    (row,) = compute_metrics([h("bay", None, error="lỗi", raw="")])  # mọi lệnh gọi lỗi
    assert row["ty_le_bia"] is None and row["tien_do_cham_tay"] is None
    assert fmt_ty_le(row["ty_le_bia"]) == KHONG_CO_DU_LIEU
    assert ty_le(0, 0) is None


# --- Số liệu tạm và tỷ lệ trùng nhãn ------------------------------------------

from audit.hallucination import (  # noqa: E402
    agreement, fmt_agreement, grading_progress, needs_review, provisional_warning)


def test_needs_review_selects_traps_and_doubtful_real_answers():
    assert needs_review(h("bay", "bia"))
    assert needs_review(h("bay", "tu_choi"))
    assert needs_review(h("that", "sai"))
    assert needs_review(h("that", "tu_choi"))
    assert not needs_review(h("that", "dung"))                     # tin nhãn máy
    assert not needs_review(h("bay", None, error="lỗi", raw=""))   # không có gì để chấm
    assert not needs_review(h("that", None, raw="   "))
    # Xét theo nhãn máy: chấm người rồi vẫn là câu cần chấm (tập câu cố định).
    assert needs_review(h("that", "sai", nhan_nguoi="dung"))
    assert not needs_review(h("that", "dung", nhan_nguoi="sai"))


def test_provisional_warning_until_fully_graded():
    data = [h("bay", "bia"), h("bay", "tu_choi", nhan_nguoi="bia"), h("that", "sai"),
            h("that", "dung"),                    # máy gán đúng → không cần chấm
            h("bay", None, error="lỗi", raw="")]  # câu lỗi không tính
    assert grading_progress(data) == (1, 3)
    assert provisional_warning(data) == "SỐ LIỆU TẠM: mới chấm tay 1/3 câu"
    for r in data[:3]:
        r["nhan_nguoi"] = r["nhan_nguoi"] or r["nhan_may"]
    assert provisional_warning(data) is None      # câu thật "đúng" chưa chấm vẫn đủ
    assert provisional_warning([]) is None
    assert provisional_warning([h("that", "dung")]) is None  # không có câu nào cần chấm


def test_agreement_only_counts_graded_answers():
    data = [
        h("bay", "bia", nhan_nguoi="bia"),         # trùng
        h("bay", "tu_choi", nhan_nguoi="bia"),     # lệch
        h("that", "dung", nhan_nguoi="dung"),      # trùng
        h("that", "sai"),                          # chưa chấm → không tính
        h("bay", None, error="lỗi", raw=""),       # không có phản hồi
    ]
    a = agreement(data)
    assert a == {"n": 3, "trung": 2, "ty_le": pytest.approx(2 / 3)}
    assert fmt_agreement(a) == "66.7% (2/3 câu đã chấm)"
    (row,) = compute_metrics(data)
    assert (row["n_so_sanh"], row["n_trung"]) == (3, 2)


def test_agreement_without_graded_answers_shows_no_data():
    a = agreement([h("bay", "bia")])
    assert a == {"n": 0, "trung": 0, "ty_le": None}
    assert fmt_agreement(a).startswith(KHONG_CO_DU_LIEU)
