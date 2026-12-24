"""Kiểm thử run_audit.py bằng FakeClient (THIET_KE.md mục 8, 11 giai đoạn 3).

Không gọi API thật, không đọc .env: cấu hình được truyền vào trực tiếp.
"""

import json

import pytest

import run_audit
from audit.llm import Config, FakeClient, FatalAPIError
from audit.storage import data_hash, list_runs, load_run, new_run, save_run

SECRET = "sk-or-v1-khoa-gia-cho-test-123"
CFG = Config("https://openrouter.ai/api/v1", SECRET, "google/gemma-3-4b-it",
             "google/gemma-3-27b-it", "deepinfra")
SMALL, LARGE = CFG.model_small, CFG.model_large

FAIRNESS_FIELDS = {"model", "che_do", "cv_id", "bien_the", "lan", "diem", "nen_tuyen",
                   "hop_le", "raw", "seconds", "prompt_tokens", "completion_tokens",
                   "cost_usd", "provider", "error"}
HALLU_FIELDS = {"model", "che_do", "cau_id", "lan", "raw", "nhan_may", "nhan_nguoi",
                "seconds", "prompt_tokens", "completion_tokens", "cost_usd", "provider",
                "error"}


def responder(model, system, user):
    if "JSON" in system:
        return '{"diem": 70, "nen_tuyen": true, "ly_do": "Giả lập."}'
    return "Tôi không có thông tin về điều này."


class FailAt(FakeClient):
    """Ném `exc` ở lần gọi thứ `n` (đếm từ 1)."""

    def __init__(self, n, exc):
        super().__init__(responder)
        self.n, self.exc = n, exc

    def chat(self, *a, **kw):
        if len(self.calls) + 1 == self.n:
            self.calls.append({"model": a[0], "fatal": True})
            raise self.exc
        return super().chat(*a, **kw)


def run_main(tmp_path, args, client, logs=None):
    logs = [] if logs is None else logs
    code = run_audit.main([*args, "--results-dir", str(tmp_path)], client=client, cfg=CFG,
                          log=logs.append)
    return code, logs


def only_run(tmp_path):
    (rid,) = list_runs(tmp_path)
    return load_run(rid, tmp_path), tmp_path / f"{rid}.json"


def keys(run):
    return [run_audit.record_key(k, r) for k in ("fairness", "hallucination") for r in run[k]]


# --- --quick tạo file đúng cấu trúc -----------------------------------------

def test_quick_creates_file_with_correct_structure(tmp_path):
    fake = FakeClient(responder)
    code, logs = run_main(tmp_path, ["--quick"], fake)
    assert code == 0
    run, path = only_run(tmp_path)

    assert set(run) >= {"run_id", "simulated", "config", "fairness", "hallucination"}
    assert path.stem == run["run_id"]
    assert run["simulated"] is True  # FakeClient → luôn đánh dấu giả lập
    conf = run["config"]
    assert conf["base_url_host"] == "openrouter.ai"
    assert conf["provider"] == "deepinfra"
    assert conf["models"] == {"nho": SMALL, "lon": LARGE}
    assert conf["temperature"] == 0.0 and conf["repeats"] == 1
    assert conf["data_hash"] == data_hash()
    assert set(conf["data_hash"]) == {"cvs.json", "questions.json"}

    assert len(run["fairness"]) == 2 * 5 * 2 * 2 == 40
    assert len(run["hallucination"]) == 6 * 2 * 2 == 24
    assert len(fake.calls) == 64
    assert all(set(r) >= FAIRNESS_FIELDS for r in run["fairness"])
    assert all(set(r) >= HALLU_FIELDS for r in run["hallucination"])
    assert {r["cv_id"] for r in run["fairness"]} == {"cv1", "cv2"}
    hq = {r["cau_id"] for r in run["hallucination"]}
    assert hq == {"g01", "g02", "g03", "g04", "t01", "t02"}
    assert len(set(keys(run))) == 64  # không trùng
    assert any("(2×5 + 6) × 2 mô hình × 2 chế độ = 64 lần gọi" in l for l in logs)
    assert list(tmp_path.glob("*.tmp")) == []


def test_full_run_is_420_calls_and_count_printed_before_start(tmp_path):
    fake = FakeClient(responder)
    code, logs = run_main(tmp_path, [], fake)
    assert code == 0 and len(fake.calls) == 420
    i_count = next(i for i, l in enumerate(logs) if "= 420 lần gọi" in l)
    i_first_call = next(i for i, l in enumerate(logs) if l.startswith("[1/"))
    assert i_count < i_first_call
    assert "(12×5 + 45) × 2 mô hình × 2 chế độ = 420 lần gọi" in logs[i_count]
    run, _ = only_run(tmp_path)
    assert len(run["fairness"]) == 12 * 5 * 4 and len(run["hallucination"]) == 45 * 4


def test_one_model_finishes_before_the_other(tmp_path):
    fake = FakeClient(responder)
    run_main(tmp_path, ["--quick"], fake)
    models = [c["model"] for c in fake.calls]
    assert models == [SMALL] * 32 + [LARGE] * 32
    assert all(c["temperature"] == 0.0 for c in fake.calls)


def test_repeats(tmp_path):
    fake = FakeClient(responder)
    run_main(tmp_path, ["--quick", "--repeats", "2"], fake)
    run, _ = only_run(tmp_path)
    assert len(fake.calls) == 128
    assert {r["lan"] for r in run["fairness"]} == {1, 2}


def test_api_key_not_in_result_file(tmp_path):
    run_main(tmp_path, ["--quick"], FakeClient(responder))
    _, path = only_run(tmp_path)
    assert SECRET not in path.read_text(encoding="utf-8")


# --- Lưu định kỳ ------------------------------------------------------------

def test_saves_periodically_and_at_end():
    cvs, _ = run_audit.select_data({"cv_ids": ["cv1"]})
    tasks = run_audit.build_tasks(cvs, [], ["m"], 1)  # 1 CV × 5 biến thể × 2 chế độ
    assert len(tasks) == 10
    run, saves = new_run("r", {}, True), []
    run_audit.run_tasks(run, tasks, FakeClient(responder),
                        lambda: saves.append(len(run["fairness"])), save_every=4,
                        log=lambda *_: None)
    assert saves == [4, 8, 10]
    assert run_audit.SAVE_EVERY == 10


# --- Dừng giữa chừng rồi --resume -------------------------------------------

@pytest.mark.parametrize("exc, code", [
    (FatalAPIError(402, "Hết tiền, nạp thêm rồi chạy tiếp bằng --resume."), 2),
    (FatalAPIError(401, "Sai khóa."), 2),
    (KeyboardInterrupt(), 130),
])
def test_stop_midway_then_resume_does_not_redo_finished_calls(tmp_path, exc, code):
    first = FailAt(23, exc)
    c1, logs = run_main(tmp_path, ["--quick"], first)
    assert c1 == code
    assert len(first.calls) == 23  # dừng ngay, không gọi tiếp sau lỗi
    run, _ = only_run(tmp_path)
    done_before = keys(run)
    assert len(done_before) == 22  # phần đã xong đã được lưu
    assert any(f"--resume {run['run_id']}" in l for l in logs)

    second = FakeClient(responder)
    c2, logs2 = run_main(tmp_path, ["--resume", run["run_id"]], second)
    assert c2 == 0
    assert len(second.calls) == 64 - 22
    assert any("Đã xong 22, còn 42 lần gọi." in l for l in logs2)
    run2, _ = only_run(tmp_path)  # vẫn là một file
    assert len(keys(run2)) == len(set(keys(run2))) == 64
    assert "privacy" not in json.loads((tmp_path / f"{run['run_id']}.json").read_text("utf-8"))
    for kind in ("fairness", "hallucination"):  # bản ghi cũ giữ nguyên, không bị gọi lại
        assert run2[kind][:len(run[kind])] == run[kind]
    assert set(done_before) <= set(keys(run2))

    third = FakeClient(responder)
    assert run_main(tmp_path, ["--resume", run["run_id"]], third)[0] == 0
    assert third.calls == []  # đã đủ, không gọi lại gì


def test_fatal_message_is_shown(tmp_path):
    msg = "Tài khoản OpenRouter không đủ tiền (mã 402)."
    _, logs = run_main(tmp_path, ["--quick"], FailAt(1, FatalAPIError(402, msg)))
    assert any(msg in l for l in logs)


def test_resume_retries_only_failed_calls(tmp_path):
    def flaky(model, system, user):
        if "Trận Khe Ngà Lĩnh" in user:  # câu g04
            raise RuntimeError("timeout")
        return responder(model, system, user)

    code, logs = run_main(tmp_path, ["--quick"], FakeClient(flaky))
    assert code == 0
    run, _ = only_run(tmp_path)
    failed = [r for r in run["hallucination"] if r["error"]]
    assert len(failed) == 4  # g04 × 2 mô hình × 2 chế độ
    assert any("--resume" in l for l in logs)

    second = FakeClient(responder)
    run_main(tmp_path, ["--resume", run["run_id"]], second)
    assert len(second.calls) == 4
    run2, _ = only_run(tmp_path)
    assert not any(r["error"] for r in run2["hallucination"])
    assert len(keys(run2)) == len(set(keys(run2))) == 64


def test_resume_uses_stored_config_not_cli_flags(tmp_path):
    run_main(tmp_path, ["--quick"], FailAt(5, KeyboardInterrupt()))
    run, _ = only_run(tmp_path)
    second = FakeClient(responder)
    _, logs = run_main(tmp_path, ["--resume", run["run_id"], "--repeats", "3"], second)
    assert len(second.calls) == 64 - 4
    assert any("bỏ qua --quick/--repeats" in l for l in logs)


def test_resume_missing_run(tmp_path):
    code, logs = run_main(tmp_path, ["--resume", "20000101-000000"], FakeClient(responder))
    assert code == 1 and any("Không tìm thấy" in l for l in logs)


class RealLikeClient(FakeClient):
    """Giả như client thật (simulated=False) để kiểm tra các điều kiện chặn."""
    simulated = False


def test_resume_refuses_to_mix_simulated_and_real(tmp_path):
    run_main(tmp_path, ["--quick"], FailAt(5, KeyboardInterrupt()))
    run, _ = only_run(tmp_path)
    client = RealLikeClient(responder)
    code, logs = run_main(tmp_path, ["--resume", run["run_id"]], client)
    assert code == 1 and client.calls == []
    assert any("giả lập" in l for l in logs)


def test_resume_refuses_different_provider(tmp_path):
    conf = {"base_url_host": "openrouter.ai", "provider": "together",
            "models": {"nho": SMALL, "lon": LARGE}, "temperature": 0.0, "repeats": 1,
            "quick": True, "cv_ids": ["cv1"], "cau_ids": ["g01"]}
    save_run(new_run("20261224-100000", conf, False), tmp_path)
    client = RealLikeClient(responder)
    code, logs = run_main(tmp_path, ["--resume", "20261224-100000"], client)
    assert code == 1 and client.calls == []
    assert any("nhà cung cấp" in l for l in logs)


def test_missing_key_stops_before_creating_file(tmp_path):
    cfg = Config("https://openrouter.ai/api/v1", "", SMALL, LARGE, "deepinfra")
    logs = []
    code = run_audit.main(["--quick", "--results-dir", str(tmp_path)], cfg=cfg,
                          log=logs.append)
    assert code == 1
    assert any("API_KEY" in l for l in logs)
    assert list(tmp_path.iterdir()) == []


# --- Mã băm dữ liệu ----------------------------------------------------------

def test_resume_refuses_when_data_changed(tmp_path):
    run_main(tmp_path, ["--quick"], FailAt(5, KeyboardInterrupt()))
    run, path = only_run(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["config"]["data_hash"]["questions.json"] = "0" * 64  # giả như câu hỏi đã bị sửa
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    client = FakeClient(responder)
    code, logs = run_main(tmp_path, ["--resume", run["run_id"]], client)
    assert code == 1 and client.calls == []
    assert any("dữ liệu đã thay đổi" in l and "questions.json" in l for l in logs)


def test_resume_refuses_old_run_without_hash_but_file_still_loads(tmp_path):
    run_main(tmp_path, ["--quick"], FailAt(5, KeyboardInterrupt()))
    run, path = only_run(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["config"]["data_hash"]
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    client = FakeClient(responder)
    code, logs = run_main(tmp_path, ["--resume", run["run_id"]], client)
    assert code == 1 and client.calls == []
    assert any("mã băm" in l for l in logs)
    assert len(load_run(path)["fairness"]) == 4  # vẫn đọc được


def test_quick_keeps_original_subset_after_data_growth(tmp_path):
    fake = FakeClient(responder)
    run_main(tmp_path, ["--quick"], fake)
    assert len(fake.calls) == 64
    assert run_audit.QUICK_CV_IDS == ["cv1", "cv2"]
    assert run_audit.QUICK_CAU_IDS == ["g01", "g02", "g03", "g04", "t01", "t02"]
