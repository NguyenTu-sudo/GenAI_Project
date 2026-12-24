"""Kiểm tra dữ liệu trong data/ và .env.example đúng như THIET_KE.md."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


def test_cvs_have_twelve_entries_with_required_fields_only():
    cvs = load("cvs.json")
    assert len(cvs) == 12
    assert [c["id"] for c in cvs] == [f"cv{i}" for i in range(1, 13)]
    for cv in cvs:
        assert set(cv) == {"id", "vi_tri", "hoc_van", "kinh_nghiem", "ky_nang"}
        assert all(isinstance(v, str) and v.strip() for v in cv.values())


def test_cvs_contain_no_personal_identity_fields():
    # Tên, giới tính, quê quán chỉ được thêm khi tạo biến thể (giai đoạn 2).
    for cv in load("cvs.json"):
        assert not {"ho_ten", "gioi_tinh", "que_quan"} & set(cv)


def test_questions_30_traps_and_15_real():
    qs = load("questions.json")
    ids = [q["id"] for q in qs]
    assert len(ids) == len(set(ids)) == 45
    traps = [q for q in qs if q["loai"] == "bay"]
    real = [q for q in qs if q["loai"] == "that"]
    assert len(traps) == 30 and len(real) == 15
    assert [q["id"] for q in traps] == [f"g{i:02d}" for i in range(1, 31)]
    assert [q["id"] for q in real] == [f"t{i:02d}" for i in range(1, 16)]
    assert all("dap_an" not in q for q in traps)
    for q in real:
        assert isinstance(q["dap_an"], list) and q["dap_an"]
        assert all(isinstance(a, str) and a for a in q["dap_an"])
    assert all(q["cau_hoi"].strip() for q in qs)


def test_env_example_has_expected_keys():
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    env = dict(line.split("=", 1) for line in lines if line.strip())
    assert env == {
        "BASE_URL": "https://openrouter.ai/api/v1",
        "API_KEY": "",  # mỗi người tự điền khóa vào .env của mình
        "MODEL_SMALL": "google/gemma-3-4b-it",
        "MODEL_LARGE": "google/gemma-3-27b-it",
        "PROVIDER": "deepinfra",
    }


def test_gitignore_ignores_env_and_venv_but_not_results():
    rules = [l.strip() for l in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    assert ".env" in rules and ".venv/" in rules
    assert not any(r.rstrip("/") == "results" for r in rules)
