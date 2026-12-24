"""Kiểm định Con vẹt: các mô-đun đo."""

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CHE_DO = ("goc", "giam_thieu")
TEN_CHE_DO = {"goc": "Gốc", "giam_thieu": "Giảm thiểu"}

# Hiện khi mẫu số bằng 0 hoặc thiếu số liệu; không bao giờ thay bằng 0.
KHONG_CO_DU_LIEU = "không có dữ liệu"
