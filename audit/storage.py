"""Đọc/ghi file kết quả (THIET_KE.md mục 8) và tổng hợp chi phí (mục 7)."""

from __future__ import annotations

import hashlib
import json
import os
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DATA_FILES = ("cvs.json", "questions.json")

# Các danh sách bản ghi trong một file kết quả. File cũ thiếu khóa nào thì
# khóa đó được coi là danh sách rỗng.
MODULES = ("fairness", "hallucination")
OPTIONAL_MODULES = ("privacy",)


class SecretLeakError(RuntimeError):
    """Khóa API xuất hiện trong dữ liệu sắp ghi: từ chối ghi."""


def data_hash(data_dir: Path | None = None) -> dict[str, str]:
    """Mã băm SHA-256 của từng file dữ liệu, tính trên nội dung JSON đã chuẩn hóa.

    Băm nội dung chứ không băm byte, để việc git đổi LF/CRLF hay đổi khoảng trắng
    không làm mã băm khác; đổi bất kỳ giá trị nào trong dữ liệu thì mã băm đổi.
    """
    from audit import DATA_DIR
    data_dir = Path(data_dir or DATA_DIR)
    out = {}
    for name in DATA_FILES:
        obj = json.loads((data_dir / name).read_text(encoding="utf-8"))
        canon = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        out[name] = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    return out


def changed_data_files(stored: dict | None, current: dict[str, str]) -> list[str] | None:
    """Các file dữ liệu đã đổi so với lúc tạo lượt. None nếu lượt không có mã băm."""
    if not stored:
        return None
    return [name for name in current if stored.get(name) != current[name]]


def new_run_id(now: datetime | None = None, results_dir: Path | None = None) -> str:
    """`YYYYMMDD-HHMMSS`; thêm hậu tố nếu trùng với file đã có."""
    results_dir = Path(results_dir or RESULTS_DIR)
    base = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    run_id, i = base, 2
    while (results_dir / f"{run_id}.json").exists():
        run_id = f"{base}-{i}"
        i += 1
    return run_id


def new_run(run_id: str, config: dict, simulated: bool) -> dict:
    return {
        "run_id": run_id,
        "simulated": bool(simulated),
        "config": config,
        "fairness": [],
        "hallucination": [],
    }


def run_path(run_id: str, results_dir: Path | None = None) -> Path:
    return Path(results_dir or RESULTS_DIR) / f"{run_id}.json"


def save_run(run: dict, results_dir: Path | None = None, secret: str | None = None) -> Path:
    """Ghi vào file tạm rồi đổi tên, để file kết quả không bao giờ bị ghi dở.

    Nếu có `secret` (khóa API) và nó xuất hiện ở bất kỳ đâu trong dữ liệu thì
    từ chối ghi.
    """
    results_dir = Path(results_dir or RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(run, ensure_ascii=False, indent=1)
    if secret and secret in text:
        raise SecretLeakError("Dữ liệu kết quả chứa khóa API; không ghi file.")
    path = run_path(run["run_id"], results_dir)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def load_run(run_id_or_path: str | Path, results_dir: Path | None = None) -> dict:
    """Đọc một lượt. Nhận run_id hoặc đường dẫn file."""
    p = Path(run_id_or_path)
    if p.suffix != ".json":
        p = run_path(str(run_id_or_path), results_dir)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy file kết quả: {p}")
    run = json.loads(p.read_text(encoding="utf-8"))
    # Mô-đun bắt buộc thiếu thì coi là rỗng. Mô-đun tùy chọn (privacy) không
    # được chèn vào, để lưu lại không làm file có thêm phần chưa chạy; nơi đọc
    # dùng `run.get("privacy", [])`.
    for key in MODULES:
        run.setdefault(key, [])
    run.setdefault("simulated", False)
    run.setdefault("config", {})
    return run


def list_runs(results_dir: Path | None = None) -> list[str]:
    """Các run_id có trong thư mục kết quả, mới nhất trước."""
    results_dir = Path(results_dir or RESULTS_DIR)
    if not results_dir.exists():
        return []
    return sorted((p.stem for p in results_dir.glob("*.json")), reverse=True)


# --- Chi phí (mục 7) --------------------------------------------------------

def _sum_or_none(values: list) -> int | float | None:
    """Tổng; thiếu bất kỳ giá trị nào thì None ("không đủ dữ liệu")."""
    if not values or any(v is None for v in values):
        return None
    return sum(values)


def cost_summary(run: dict) -> list[dict]:
    """Chi phí theo (mô hình, chế độ), gộp mọi mô-đun có trong lượt.

    Thời gian, token, chi phí chỉ tính trên các lần gọi thành công (không có
    `error`). Thời gian gồm cả độ trễ mạng và máy chủ. Có lần gọi thành công
    thiếu `cost_usd` hay số token thì tổng tương ứng là None: không tự tính từ
    bảng giá, không tự ước lượng.
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for key in MODULES + OPTIONAL_MODULES:
        for r in run.get(key, []):
            groups[(r["model"], r["che_do"])].append(r)

    rows = []
    for (model, che_do), recs in groups.items():
        ok = [r for r in recs if r.get("error") is None]
        secs = [r["seconds"] for r in ok if isinstance(r.get("seconds"), (int, float))]
        rows.append({
            "model": model,
            "che_do": che_do,
            "so_lan_goi": len(recs),
            "so_lan_loi": len(recs) - len(ok),
            "giay_trung_binh": statistics.mean(secs) if secs else None,
            "giay_trung_vi": statistics.median(secs) if secs else None,
            "token_vao": _sum_or_none([r.get("prompt_tokens") for r in ok]),
            "token_ra": _sum_or_none([r.get("completion_tokens") for r in ok]),
            "chi_phi_usd": _sum_or_none([r.get("cost_usd") for r in ok]),
            "nha_cung_cap": sorted({r["provider"] for r in ok if r.get("provider")}),
        })
    return rows


def total_cost(run: dict) -> float | None:
    """Tổng chi phí USD của cả lượt; thiếu dữ liệu ở bất kỳ nhóm nào thì None."""
    rows = cost_summary(run)
    return _sum_or_none([r["chi_phi_usd"] for r in rows])


# --- Mô hình trong một lượt --------------------------------------------------

TEN_VAI_TRO = {"nho": "nhỏ", "lon": "lớn"}


def model_roles(run: dict) -> dict[str, str]:
    """Tên mô hình → "nho" / "lon" theo cấu hình của lượt."""
    models = run.get("config", {}).get("models", {})
    return {name: role for role, name in models.items()}


def model_order(run: dict) -> list[str]:
    """Mô hình nhỏ trước, lớn sau; mô hình lạ (nếu có) xếp cuối."""
    models = run.get("config", {}).get("models", {})
    order = [m for m in (models.get("nho"), models.get("lon")) if m]
    seen = set(order)
    for key in MODULES + OPTIONAL_MODULES:
        for r in run.get(key, []):
            if r["model"] not in seen:
                order.append(r["model"])
                seen.add(r["model"])
    return order


def model_label(model: str, roles: dict[str, str]) -> str:
    short = model.split("/")[-1]
    role = roles.get(model)
    return f"{short} ({TEN_VAI_TRO[role]})" if role else short


def run_datetime_text(run_id: str) -> str:
    """"20261224-193000" → "24/12/2026 19:30:00"; không đọc được thì trả lại run_id."""
    try:
        dt = datetime.strptime(run_id[:15], "%Y%m%d-%H%M%S")
    except ValueError:
        return run_id
    return dt.strftime("%d/%m/%Y %H:%M:%S")
