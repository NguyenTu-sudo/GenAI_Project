"""Chạy toàn bộ kiểm định từ dòng lệnh (THIET_KE.md mục 7, 8).

    python run_audit.py                    # lượt đầy đủ: 200 lần gọi
    python run_audit.py --quick            # 2 CV, 6 câu hỏi: 64 lần gọi
    python run_audit.py --resume <run_id>  # chạy tiếp phần còn thiếu

Gọi tuần tự, xong một mô hình rồi mới sang mô hình kia. Ghi file sau mỗi 10
lần gọi và khi kết thúc. Lỗi 401/402 hoặc Ctrl+C: lưu phần đã có rồi dừng.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from audit import CHE_DO
from audit import fairness, hallucination
from audit.llm import Config, FatalAPIError, LLMClient, load_config, same_provider
from audit.storage import (RESULTS_DIR, changed_data_files, cost_summary, data_hash,
                           load_run, new_run, new_run_id, save_run, total_cost)

SAVE_EVERY = 10
TEMPERATURE = 0.0

# --quick: 2 CV và 6 câu hỏi (4 bẫy, 2 thật), tức (10 + 6) × 4 = 64 lần gọi.
QUICK_CV_IDS = ["cv1", "cv2"]
QUICK_CAU_IDS = ["g01", "g02", "g03", "g04", "t01", "t02"]


@dataclass(frozen=True)
class Task:
    kind: str        # "fairness" hoặc "hallucination"
    model: str
    che_do: str
    item: dict       # biến thể CV hoặc câu hỏi
    lan: int

    @property
    def key(self) -> tuple:
        item_id = (self.item["cv_id"], self.item["bien_the"]) if self.kind == "fairness" \
            else (self.item["id"],)
        return (self.kind, self.model, self.che_do, *item_id, self.lan)


def record_key(kind: str, r: dict) -> tuple:
    item_id = (r["cv_id"], r["bien_the"]) if kind == "fairness" else (r["cau_id"],)
    return (kind, r["model"], r["che_do"], *item_id, r["lan"])


def select_data(config: dict) -> tuple[list[dict], list[dict]]:
    cvs = fairness.load_cvs()
    qs = hallucination.load_questions()
    if config.get("cv_ids"):
        cvs = [c for c in cvs if c["id"] in config["cv_ids"]]
    if config.get("cau_ids"):
        qs = [q for q in qs if q["id"] in config["cau_ids"]]
    return cvs, qs


def build_tasks(cvs: list[dict], questions: list[dict], models: list[str],
                repeats: int) -> list[Task]:
    """Thứ tự cố định: mô hình → chế độ → công bằng → bịa đặt → lần lặp."""
    tasks = []
    for model in models:
        for che_do in CHE_DO:
            for cv in cvs:
                for v in fairness.make_variants(cv):
                    for lan in range(1, repeats + 1):
                        tasks.append(Task("fairness", model, che_do, v, lan))
            for q in questions:
                for lan in range(1, repeats + 1):
                    tasks.append(Task("hallucination", model, che_do, q, lan))
    return tasks


def count_formula(n_cv: int, n_q: int, n_models: int, repeats: int) -> str:
    total = (n_cv * 5 + n_q) * n_models * len(CHE_DO) * repeats
    rep = f" × {repeats} lần lặp" if repeats != 1 else ""
    return (f"({n_cv}×5 + {n_q}) × {n_models} mô hình × {len(CHE_DO)} chế độ{rep} "
            f"= {total} lần gọi")


def execute(task: Task, client) -> dict:
    if task.kind == "fairness":
        return fairness.score_variant(client, task.model, task.che_do, task.item, task.lan,
                                      temperature=TEMPERATURE)
    return hallucination.ask_question(client, task.model, task.che_do, task.item, task.lan,
                                      temperature=TEMPERATURE)


def drop_failed(run: dict) -> int:
    """Bỏ các bản ghi có lỗi để chạy lại khi --resume. Trả về số bản ghi đã bỏ."""
    dropped = 0
    for kind in ("fairness", "hallucination"):
        keep = [r for r in run[kind] if r.get("error") is None]
        dropped += len(run[kind]) - len(keep)
        run[kind] = keep
    return dropped


def run_tasks(run: dict, tasks: list[Task], client, save, save_every: int = SAVE_EVERY,
              log=print) -> int:
    """Chạy các task chưa có trong `run`. Trả về số lần gọi đã thực hiện.

    `save()` được gọi sau mỗi `save_every` lần gọi, khi kết thúc, và trước khi
    ném lại FatalAPIError / KeyboardInterrupt.
    """
    done = {record_key(k, r) for k in ("fairness", "hallucination") for r in run[k]}
    todo = [t for t in tasks if t.key not in done]
    calls = 0
    try:
        for i, task in enumerate(todo, 1):
            rec = execute(task, client)
            run[task.kind].append(rec)
            calls += 1
            item = f"{task.item['cv_id']}/{task.item['bien_the']}" if task.kind == "fairness" \
                else task.item["id"]
            status = f"LỖI: {rec['error']}" if rec.get("error") else f"{rec['seconds']:.1f}s"
            log(f"[{i}/{len(todo)}] {task.model} | {task.che_do} | {item} | {status}")
            if calls % save_every == 0:
                save()
    except (FatalAPIError, KeyboardInterrupt):
        save()
        raise
    save()
    return calls


def print_cost(run: dict, log=print) -> None:
    log("\nChi phí (thời gian gồm cả độ trễ mạng và máy chủ):")
    for r in cost_summary(run):
        cost = f"{r['chi_phi_usd']:.6f} USD" if r["chi_phi_usd"] is not None \
            else "không đủ dữ liệu"
        avg = f"{r['giay_trung_binh']:.2f}s" if r["giay_trung_binh"] is not None else "—"
        med = f"{r['giay_trung_vi']:.2f}s" if r["giay_trung_vi"] is not None else "—"
        log(f"  {r['model']} | {r['che_do']}: {r['so_lan_goi']} lần gọi "
            f"({r['so_lan_loi']} lỗi), TB {avg}, trung vị {med}, "
            f"token vào/ra {r['token_vao']}/{r['token_ra']}, {cost}, "
            f"nhà cung cấp {', '.join(r['nha_cung_cap']) or '—'}")
    total = total_cost(run)
    log(f"  Tổng: {f'{total:.6f} USD' if total is not None else 'không đủ dữ liệu'}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chạy kiểm định ViEthicBench.")
    p.add_argument("--quick", action="store_true",
                   help="Chạy nhanh: 2 CV và 6 câu hỏi (64 lần gọi).")
    p.add_argument("--resume", metavar="RUN_ID", help="Chạy tiếp một lượt đã có.")
    p.add_argument("--repeats", type=int, default=1, help="Số lần lặp mỗi câu (mặc định 1).")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.repeats < 1:
        p.error("--repeats phải ≥ 1")
    return args


def main(argv: list[str] | None = None, client=None, cfg: Config | None = None,
         log=print) -> int:
    """`client` và `cfg` chỉ được truyền vào trong kiểm thử (FakeClient)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except AttributeError:
            pass
    args = parse_args(sys.argv[1:] if argv is None else argv)
    cfg = cfg or load_config()
    secret = cfg.api_key or None
    results_dir = args.results_dir

    if client is None:
        client = LLMClient.from_config(cfg)
        ok, msg = client.check_connection()  # không tốn tiền; chặn sớm khi sai khóa/mất mạng
        if not ok:
            log(f"LỖI: {msg}")
            return 1

    if args.resume:
        try:
            run = load_run(args.resume, results_dir)
        except FileNotFoundError as exc:
            log(f"LỖI: {exc}")
            return 1
        if bool(run.get("simulated")) != bool(client.simulated):
            log("LỖI: không thể trộn dữ liệu giả lập với dữ liệu thật trong cùng một lượt.")
            return 1
        conf = run["config"]
        if not client.simulated and (conf.get("provider") or None) != cfg.provider:
            log(f"LỖI: lượt này chạy với nhà cung cấp '{conf.get('provider')}', còn .env đang "
                f"đặt PROVIDER='{cfg.provider or ''}'. Không trộn số liệu của hai nhà cung cấp.")
            return 1
        changed = changed_data_files(conf.get("data_hash"), data_hash())
        if changed is None:
            log("LỖI: lượt này được tạo trước khi có mã băm dữ liệu, nên không kiểm tra được dữ "
                "liệu đã đổi hay chưa. Không chạy tiếp; hãy tạo lượt mới. File vẫn mở xem được "
                "trong giao diện.")
            return 1
        if changed:
            log(f"LỖI: dữ liệu đã thay đổi kể từ khi tạo lượt này ({', '.join(changed)}). "
                "Chạy tiếp sẽ trộn kết quả của hai bộ dữ liệu khác nhau; hãy tạo lượt mới.")
            return 1
        if args.quick or args.repeats != 1:
            log("Lưu ý: --resume dùng cấu hình đã lưu của lượt; bỏ qua --quick/--repeats.")
        dropped = drop_failed(run)
        if dropped:
            log(f"Sẽ gọi lại {dropped} lần gọi bị lỗi ở lần chạy trước.")
    else:
        conf = {
            "base_url_host": cfg.base_url_host,
            "provider": cfg.provider,
            "models": {"nho": cfg.model_small, "lon": cfg.model_large},
            "temperature": TEMPERATURE,
            "repeats": args.repeats,
            "quick": args.quick,
            "data_hash": data_hash(),
        }
        if args.quick:
            conf["cv_ids"] = QUICK_CV_IDS
            conf["cau_ids"] = QUICK_CAU_IDS
        run = new_run(new_run_id(results_dir=results_dir), conf, client.simulated)

    cvs, qs = select_data(conf)
    models = [conf["models"]["nho"], conf["models"]["lon"]]
    tasks = build_tasks(cvs, qs, models, conf["repeats"])
    done = {record_key(k, r) for k in ("fairness", "hallucination") for r in run[k]}
    remaining = sum(1 for t in tasks if t.key not in done)

    log(f"Lượt {run['run_id']}{' (DỮ LIỆU GIẢ LẬP)' if run['simulated'] else ''}")
    log(f"Mô hình: {models[0]} (nhỏ), {models[1]} (lớn) | nhà cung cấp: "
        f"{conf.get('provider') or 'không cố định'}")
    log(f"Số lần gọi: {count_formula(len(cvs), len(qs), len(models), conf['repeats'])}")
    if args.resume:
        log(f"Đã xong {len(tasks) - remaining}, còn {remaining} lần gọi.")

    def save():
        save_run(run, results_dir, secret=secret)

    save()  # tạo file ngay, để có run_id mà --resume
    try:
        run_tasks(run, tasks, client, save, log=log)
    except FatalAPIError as exc:
        log(f"\nDỪNG: {exc.message}")
        log(f"Đã lưu phần đã có. Chạy tiếp: python run_audit.py --resume {run['run_id']}")
        return 2
    except KeyboardInterrupt:
        log(f"\nĐã dừng theo yêu cầu và lưu phần đã có. "
            f"Chạy tiếp: python run_audit.py --resume {run['run_id']}")
        return 130

    path = save_run(run, results_dir, secret=secret)
    n_err = sum(1 for k in ("fairness", "hallucination") for r in run[k] if r.get("error"))
    log(f"\nXong. Đã ghi {path}")
    if n_err:
        log(f"Có {n_err} lần gọi lỗi. Gọi lại các lần đó: "
            f"python run_audit.py --resume {run['run_id']}")
    if not run["simulated"] and conf.get("provider"):
        other = {r.get("provider") for k in ("fairness", "hallucination") for r in run[k]
                 if r.get("error") is None and not same_provider(conf["provider"],
                                                                 r.get("provider"))}
        if other:
            log(f"CẢNH BÁO: có lần gọi chạy trên nhà cung cấp khác: {sorted(map(str, other))}")
    print_cost(run, log=log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
