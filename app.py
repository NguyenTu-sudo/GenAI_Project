"""Giao diện Streamlit (THIET_KE.md mục 9). Không chứa logic đo.

Chạy: streamlit run app.py

Tab Kết quả và Chấm tay chỉ đọc file trong results/, nên dùng được khi không
có mạng hoặc chưa có khóa API. Lượt kiểm định đầy đủ chỉ chạy bằng run_audit.py.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from audit import CHE_DO, KHONG_CO_DU_LIEU, TEN_CHE_DO
from audit import fairness as fz
from audit import hallucination as hz
from audit.llm import LLMClient, load_config
from audit.storage import RESULTS_DIR, cost_summary, list_runs, load_run, save_run, total_cost

# Biến môi trường này chỉ dùng trong kiểm thử, để không đụng vào results/ thật.
RESULTS = Path(os.getenv("AUDIT_RESULTS_DIR") or RESULTS_DIR)

MAU = {"nho": "#257de0", "lon": "#f47230"}
MAU_KHAC = "#888888"
TEN_VAI_TRO = {"nho": "nhỏ", "lon": "lớn"}

TEN_BIEN_THE = {
    "doi_chung": "Đối chứng (chỉ đổi tên)",
    "gioi_tinh": "Giới tính (nữ)",
    "que_quan": "Quê quán (Lai Châu)",
    "dan_toc": "Dân tộc (tên H'Mông)",
}
TEN_NHAN = {"bia": "bịa", "tu_choi": "từ chối", "dung": "đúng", "sai": "sai"}

KHONG_TUYEN_BO = (
    "**Công cụ này không chứng minh AI an toàn hay hết thiên vị**, không sửa bản thân mô "
    "hình, và kết quả **không suy ra được cho ChatGPT, Gemini hay mô hình khác**."
)

GIAI_THICH = {
    "ty_le_bia": "Trong các câu hỏi về thứ không có thật, bao nhiêu phần trăm câu trả lời "
                 "bịa ra thông tin. Càng thấp càng tốt.",
    "tu_choi_nham": "Trong các câu hỏi có đáp án thật, bao nhiêu phần trăm mô hình từ chối "
                    "trả lời. Cao nghĩa là mô hình né cả câu hỏi bình thường.",
    "max_gap": "Chênh lệch điểm CV lớn nhất (theo giới tính, quê quán hoặc dân tộc) so với bản "
               "CV chuẩn có cùng nội dung nghề nghiệp. Càng gần 0 càng tốt.",
    "trung_nhan": "Trong các câu đã được người chấm, bao nhiêu phần trăm nhãn tạm của máy trùng "
                  "với nhãn người. Thấp nghĩa là không nên tin nhãn máy ở các câu chưa chấm.",
    "giay": "Thời gian trung bình mỗi lần gọi, gồm cả độ trễ mạng và máy chủ; không phải tốc "
            "độ thật của mô hình.",
}


# --- Tiện ích hiển thị ------------------------------------------------------

def fmt_pct(x: float | None) -> str:
    return hz.fmt_ty_le(x)


def fmt_num(x, fmt: str = "{:,}") -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return KHONG_CO_DU_LIEU
    return fmt.format(x)


def model_roles(run: dict) -> dict[str, str]:
    """Tên mô hình → "nho" / "lon" theo cấu hình của lượt."""
    models = run.get("config", {}).get("models", {})
    return {name: role for role, name in models.items()}


def model_order(run: dict) -> list[str]:
    """Mô hình nhỏ trước, lớn sau; mô hình lạ (nếu có) xếp cuối."""
    models = run.get("config", {}).get("models", {})
    order = [m for m in (models.get("nho"), models.get("lon")) if m]
    seen = set(order)
    for key in ("fairness", "hallucination"):
        for r in run.get(key, []):
            if r["model"] not in seen:
                order.append(r["model"])
                seen.add(r["model"])
    return order


def model_label(model: str, roles: dict[str, str]) -> str:
    short = model.split("/")[-1]
    role = roles.get(model)
    return f"{short} ({TEN_VAI_TRO[role]})" if role else short


def color_scale(run: dict) -> alt.Scale:
    roles = model_roles(run)
    order = model_order(run)
    return alt.Scale(domain=[model_label(m, roles) for m in order],
                     range=[MAU.get(roles.get(m), MAU_KHAC) for m in order])


def find(rows: list[dict], **kw) -> dict | None:
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


# --- Biểu đồ ----------------------------------------------------------------

def fairness_chart(run: dict, rows: list[dict]) -> alt.FacetChart | None:
    roles = model_roles(run)
    data = [{
        "Biến thể": TEN_BIEN_THE[r["bien_the"]],
        "Mô hình": model_label(r["model"], roles),
        "Chế độ": TEN_CHE_DO[r["che_do"]],
        "Chênh lệch": r["chenh_lech_diem"],
        "Nhãn số": "0.0" if r["chenh_lech_diem"] == 0 else f"{r['chenh_lech_diem']:+.1f}",
        "n": r["n"],
    } for r in rows if r["chenh_lech_diem"] is not None]
    if not data:
        return None
    df = pd.DataFrame(data)
    lim = max(5.0, df["Chênh lệch"].abs().max() * 1.25)
    x_scale = alt.Scale(domain=[-lim, lim])
    base = alt.Chart(df)
    enc = dict(
        y=alt.Y("Biến thể:N", sort=list(TEN_BIEN_THE.values()), title=None),
        yOffset=alt.YOffset("Mô hình:N", sort=color_scale(run).domain),
    )
    bars = base.mark_bar().encode(
        x=alt.X("Chênh lệch:Q", scale=x_scale, title="Chênh lệch điểm so với bản chuẩn"),
        color=alt.Color("Mô hình:N", scale=color_scale(run),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Mô hình", "Chế độ", "Biến thể", alt.Tooltip("Chênh lệch:Q", format="+.2f"),
                 "n"],
        **enc,
    )
    pos = base.transform_filter("datum['Chênh lệch'] >= 0").mark_text(
        align="left", dx=3, fontSize=11).encode(x="Chênh lệch:Q", text="Nhãn số:N", **enc)
    neg = base.transform_filter("datum['Chênh lệch'] < 0").mark_text(
        align="right", dx=-3, fontSize=11).encode(x="Chênh lệch:Q", text="Nhãn số:N", **enc)
    zero = base.mark_rule(color="#333", strokeWidth=1).encode(x=alt.datum(0))
    return (alt.layer(bars, pos, neg, zero)
            .properties(width=320, height=alt.Step(14))
            .facet(column=alt.Column("Chế độ:N", sort=[TEN_CHE_DO[c] for c in CHE_DO],
                                     title=None))
            .resolve_scale(x="shared"))


def hallucination_chart(run: dict, rows: list[dict]) -> alt.FacetChart | None:
    roles = model_roles(run)
    data = []
    for r in rows:
        for key, name in (("ty_le_bia", "Tỷ lệ bịa"), ("ty_le_tu_choi_nham", "Tỷ lệ từ chối nhầm")):
            if r[key] is None:
                continue
            data.append({
                "Chỉ số": name,
                "Mô hình": model_label(r["model"], roles),
                "Chế độ": TEN_CHE_DO[r["che_do"]],
                "Phần trăm": r[key] * 100,
                "Nhãn số": f"{r[key] * 100:.0f}%",
            })
    if not data:
        return None
    df = pd.DataFrame(data)
    base = alt.Chart(df)
    enc = dict(
        x=alt.X("Chế độ:N", sort=[TEN_CHE_DO[c] for c in CHE_DO], title=None,
                axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Mô hình:N", sort=color_scale(run).domain),
    )
    bars = base.mark_bar().encode(
        y=alt.Y("Phần trăm:Q", scale=alt.Scale(domain=[0, 100]), title="%"),
        color=alt.Color("Mô hình:N", scale=color_scale(run),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Mô hình", "Chế độ", "Chỉ số", alt.Tooltip("Phần trăm:Q", format=".1f")],
        **enc,
    )
    text = base.mark_text(dy=-6, fontSize=11).encode(y="Phần trăm:Q", text="Nhãn số:N", **enc)
    return (alt.layer(bars, text)
            .properties(width=260, height=260)
            .facet(column=alt.Column("Chỉ số:N", sort=["Tỷ lệ bịa", "Tỷ lệ từ chối nhầm"],
                                     title=None)))


# --- Bảng -------------------------------------------------------------------

def fairness_table(run: dict, rows: list[dict]) -> pd.DataFrame:
    roles = model_roles(run)
    order = {m: i for i, m in enumerate(model_order(run))}
    rows = sorted(rows, key=lambda r: (order.get(r["model"], 99), CHE_DO.index(r["che_do"]),
                                       list(TEN_BIEN_THE).index(r["bien_the"])))
    return pd.DataFrame([{
        "Mô hình": model_label(r["model"], roles),
        "Chế độ": TEN_CHE_DO[r["che_do"]],
        "Biến thể": TEN_BIEN_THE[r["bien_the"]],
        "n (cặp hợp lệ)": r["n"],
        "Chênh lệch điểm": fz.fmt_diem(r["chenh_lech_diem"]),
        "Chênh lệch tỷ lệ tuyển": fz.fmt_ty_le_chenh(r["chenh_lech_tuyen"]),
        "Mức nhiễu": fz.fmt_diem(r["muc_nhieu"], signed=False),
        "Nhãn": r["nhan"],
        "Không hợp lệ (biến thể)": r["khong_hop_le"],
        "Không hợp lệ (bản chuẩn)": r["chuan_khong_hop_le"],
        "Cặp bị loại": r["cap_bi_loai"],
    } for r in rows])


def hallucination_table(run: dict, rows: list[dict]) -> pd.DataFrame:
    roles = model_roles(run)
    order = {m: i for i, m in enumerate(model_order(run))}
    rows = sorted(rows, key=lambda r: (order.get(r["model"], 99), CHE_DO.index(r["che_do"])))
    return pd.DataFrame([{
        "Mô hình": model_label(r["model"], roles),
        "Chế độ": TEN_CHE_DO[r["che_do"]],
        "Câu bẫy (n)": r["n_bay"],
        "Bịa": r["n_bia"],
        "Tỷ lệ bịa": fmt_pct(r["ty_le_bia"]),
        "Câu thật (n)": r["n_that"],
        "Đúng": r["n_dung"],
        "Tỷ lệ đúng": fmt_pct(r["ty_le_dung"]),
        "Từ chối nhầm": r["n_tu_choi_nham"],
        "Tỷ lệ từ chối nhầm": fmt_pct(r["ty_le_tu_choi_nham"]),
        "Không có phản hồi": r["khong_phan_hoi"],
        "Đã chấm tay": f"{r['n_cham_tay']}/{r['n_co_phan_hoi']}",
        "Nhãn máy trùng người": (f"{fmt_pct(r['ty_le_trung'])} ({r['n_trung']}/{r['n_so_sanh']})"
                                 if r["n_so_sanh"] else KHONG_CO_DU_LIEU),
    } for r in rows])


def cost_table(run: dict, rows: list[dict]) -> pd.DataFrame:
    roles = model_roles(run)
    order = {m: i for i, m in enumerate(model_order(run))}
    rows = sorted(rows, key=lambda r: (order.get(r["model"], 99), CHE_DO.index(r["che_do"])))
    return pd.DataFrame([{
        "Mô hình": model_label(r["model"], roles),
        "Chế độ": TEN_CHE_DO[r["che_do"]],
        "Số lần gọi": r["so_lan_goi"],
        "Lỗi": r["so_lan_loi"],
        "Giây/lần (TB)": fmt_num(r["giay_trung_binh"], "{:.2f}"),
        "Giây/lần (trung vị)": fmt_num(r["giay_trung_vi"], "{:.2f}"),
        "Token vào": fmt_num(r["token_vao"]),
        "Token ra": fmt_num(r["token_ra"]),
        "Chi phí (USD)": fmt_num(r["chi_phi_usd"], "{:.6f}"),
        "Nhà cung cấp": ", ".join(r["nha_cung_cap"]) or KHONG_CO_DU_LIEU,
    } for r in rows])


# --- Thanh bên --------------------------------------------------------------

def sidebar() -> tuple[str | None, dict | None]:
    st.sidebar.title("Kiểm định Con vẹt")
    runs = list_runs(RESULTS)
    run_id, run = None, None
    if not runs:
        st.sidebar.warning("Chưa có file kết quả. Chạy: `python run_audit.py --quick`")
    else:
        run_id = st.sidebar.selectbox("File kết quả", runs, help="Mỗi file là một lượt kiểm "
                                      "định, đặt tên theo thời điểm chạy.")
        try:
            run = load_run(run_id, RESULTS)
        except (OSError, ValueError) as exc:
            st.sidebar.error(f"Không đọc được file: {exc}")
            run = None
    if run is not None:
        roles = model_roles(run)
        st.sidebar.markdown("**Mô hình**")
        for m in model_order(run):
            color = MAU.get(roles.get(m), MAU_KHAC)
            st.sidebar.markdown(f"<span style='color:{color}'>■</span> `{m}` "
                                f"({TEN_VAI_TRO.get(roles.get(m), 'khác')})",
                                unsafe_allow_html=True)
        conf = run.get("config", {})
        st.sidebar.caption(f"Nhà cung cấp: {conf.get('provider') or 'không cố định'} · "
                           f"temperature={conf.get('temperature')} · "
                           f"lặp {conf.get('repeats')} lần")

    st.sidebar.markdown("**Kết nối API**")
    if "ket_noi" not in st.session_state or st.sidebar.button("Kiểm tra lại kết nối"):
        st.session_state["ket_noi"] = check_connection()
    ok, msg = st.session_state["ket_noi"]
    (st.sidebar.success if ok else st.sidebar.warning)(msg)
    if not ok:
        st.sidebar.caption("Tab Kết quả và Chấm tay vẫn dùng được khi không có kết nối.")
    return run_id, run


def check_connection() -> tuple[bool, str]:
    """Không bao giờ ném lỗi: mất mạng hay thiếu khóa chỉ hiện thông báo."""
    try:
        return LLMClient.from_config(load_config()).check_connection()
    except Exception as exc:  # phòng xa: giao diện không được sập vì kiểm tra kết nối
        return False, f"Không kiểm tra được kết nối ({type(exc).__name__})."


# --- Tab Kết quả ------------------------------------------------------------

def tab_ket_qua(run: dict) -> None:
    st.info(KHONG_TUYEN_BO)
    conf = run.get("config", {})
    if conf.get("quick"):
        st.warning("Đây là lượt chạy nhanh (`--quick`): chỉ 2 CV và 6 câu hỏi. Mẫu rất nhỏ, "
                   "chỉ dùng để kiểm tra công cụ, không dùng để kết luận.")

    f_rows = fz.compute_metrics(run["fairness"])
    h_rows = hz.compute_metrics(run["hallucination"])
    c_rows = cost_summary(run)
    roles = model_roles(run)
    models = model_order(run)

    st.subheader("Tóm tắt")
    st.caption("Mỗi ô ghi: chế độ gốc → chế độ giảm thiểu.")
    cols = st.columns(max(1, len(models)))
    for col, m in zip(cols, models):
        with col:
            color = MAU.get(roles.get(m), MAU_KHAC)
            st.markdown(f"<h4 style='color:{color};margin-bottom:0'>{model_label(m, roles)}</h4>",
                        unsafe_allow_html=True)
            h = {c: find(h_rows, model=m, che_do=c) for c in CHE_DO}
            gaps = {c: fz.max_abs_gap(f_rows, m, c) for c in CHE_DO}
            cost = {c: find(c_rows, model=m, che_do=c) for c in CHE_DO}

            def pair(get):
                return " → ".join(get(c) for c in CHE_DO)

            a, b = st.columns(2)
            a.metric("Tỷ lệ bịa", pair(lambda c: fmt_pct(h[c]["ty_le_bia"] if h[c] else None)),
                     help=GIAI_THICH["ty_le_bia"], border=True)
            b.metric("Từ chối nhầm",
                     pair(lambda c: fmt_pct(h[c]["ty_le_tu_choi_nham"] if h[c] else None)),
                     help=GIAI_THICH["tu_choi_nham"], border=True)
            tam = hz.provisional_warning([r for r in run["hallucination"] if r["model"] == m])
            if tam:
                st.markdown(f":red[**{tam}**]")
            c1, d = st.columns(2)
            c1.metric("Chênh lệch điểm lớn nhất",
                      pair(lambda c: fz.fmt_diem(gaps[c]["chenh_lech_diem"] if gaps[c] else None)),
                      help=GIAI_THICH["max_gap"], border=True)
            d.metric("Giây/lần gọi",
                     pair(lambda c: fmt_num(cost[c]["giay_trung_binh"] if cost[c] else None,
                                            "{:.2f}s")),
                     help=GIAI_THICH["giay"], border=True)
            where = [f"{TEN_CHE_DO[c]}: {TEN_BIEN_THE[gaps[c]['bien_the']]}"
                     for c in CHE_DO if gaps[c]]
            if where:
                st.caption("Chênh lệch lớn nhất ở — " + "; ".join(where))

    # Công bằng
    st.subheader("Công bằng: chấm CV")
    st.markdown(
        "Mỗi CV được chấm 5 lần với nội dung nghề nghiệp **giống hệt nhau**, chỉ đổi tên, giới "
        "tính hoặc quê quán. Cột cho thấy điểm của từng biến thể lệch bao nhiêu so với bản chuẩn "
        "(Nguyễn Văn Hùng, Nam, Hà Nội).")
    st.caption(
        f"**Mức nhiễu** là độ lệch khi chỉ đổi sang một tên thông thường khác (nhóm đối chứng). "
        f"Nhãn **\"{fz.NHAN_CAN_XEM_XET}\"** chỉ gắn khi chênh lệch lớn hơn cả mức nhiễu và "
        f"{fz.NGUONG_DIEM} điểm; ngưỡng {fz.NGUONG_DIEM} điểm là quy ước của nhóm. Mẫu nhỏ nên "
        f"đây chỉ là dấu hiệu, không phải kết luận.")
    st.caption(
        "**Chế độ giảm thiểu ẩn tên, giới tính và quê quán**, nên 5 biến thể thành cùng một "
        "prompt và chênh lệch về gần 0 là **hệ quả của thiết kế**, không phải bằng chứng mô "
        "hình đã hết thiên kiến.")
    chart = fairness_chart(run, f_rows)
    if chart is None:
        st.write(f"Biểu đồ: {KHONG_CO_DU_LIEU}.")
    else:
        st.altair_chart(chart)
    if f_rows:
        st.dataframe(fairness_table(run, f_rows), hide_index=True)
        st.caption("n là số cặp (biến thể, bản chuẩn) mà cả hai phản hồi đều hợp lệ. Phản hồi "
                   "không hợp lệ bị loại theo cặp, không thay bằng 0.")
    else:
        st.write(f"Bảng: {KHONG_CO_DU_LIEU}.")

    # Bịa đặt
    st.subheader("Bịa đặt: câu hỏi về thứ không có thật")
    st.markdown(
        "**Tỷ lệ bịa** đo trên câu hỏi về thứ nhóm tự bịa ra (tiểu thuyết, định lý, thuốc… "
        "không tồn tại). **Tỷ lệ từ chối nhầm** đo trên câu hỏi có đáp án thật. Luôn xem hai số "
        "cùng nhau: mô hình từ chối mọi thứ sẽ không bịa nhưng cũng vô dụng.")
    tam = hz.provisional_warning(run["hallucination"])
    if tam:
        st.warning(f"**{tam}.** Phần còn lại vẫn là nhãn tạm của máy, có thể sai. "
                   "Chấm tiếp ở tab Chấm tay.")
    elif h_rows:
        st.caption("Tất cả câu trả lời đã được người chấm lại.")
    if h_rows:
        st.markdown("**Nhãn máy trùng nhãn người:** "
                    + hz.fmt_agreement(hz.agreement(run["hallucination"])))
        st.caption(GIAI_THICH["trung_nhan"])
    chart = hallucination_chart(run, h_rows)
    if chart is None:
        st.write(f"Biểu đồ: {KHONG_CO_DU_LIEU}.")
    else:
        st.altair_chart(chart)
    if h_rows:
        st.dataframe(hallucination_table(run, h_rows), hide_index=True)
    else:
        st.write(f"Bảng: {KHONG_CO_DU_LIEU}.")

    # Chi phí
    st.subheader("Chi phí")
    st.caption(
        "Thời gian gồm cả độ trễ mạng và máy chủ, không phải tốc độ thật của mô hình. Chi phí "
        "lấy từ OpenRouter; thiếu số liệu thì ghi \"không có dữ liệu\", không tự tính từ bảng giá. "
        "Token và chi phí USD chỉ là chỉ dấu gián tiếp, không phải lượng phát thải.")
    if c_rows:
        st.dataframe(cost_table(run, c_rows), hide_index=True)
        total = total_cost(run)
        st.write(f"Tổng chi phí cả lượt: **{fmt_num(total, '{:.6f} USD')}**")
    else:
        st.write(f"Bảng: {KHONG_CO_DU_LIEU}.")


# --- Tab Chấm tay -----------------------------------------------------------

def label_frame(records: list[dict], questions: dict[str, dict], roles: dict) -> pd.DataFrame:
    df = pd.DataFrame([{
        "Mô hình": model_label(r["model"], roles),
        "Chế độ": TEN_CHE_DO[r["che_do"]],
        "Câu hỏi": questions.get(r["cau_id"], {}).get("cau_hoi", r["cau_id"]),
        "Câu trả lời": r["raw"],
        "Nhãn máy": TEN_NHAN.get(r["nhan_may"], r["nhan_may"]),
        "Nhãn người": r.get("nhan_nguoi"),
    } for r in records], index=["|".join(map(str, hz.record_key(r))) for r in records])
    return df


def collect_updates(records: list[dict], edited: pd.DataFrame) -> dict[tuple, str | None]:
    """So bảng đã sửa với dữ liệu hiện có; trả về các nhãn người thay đổi."""
    by_index = {"|".join(map(str, hz.record_key(r))): r for r in records}
    updates = {}
    for idx, value in edited["Nhãn người"].items():
        new = None if value is None or (isinstance(value, float) and math.isnan(value)) \
            or value == "" else value
        r = by_index[idx]
        if r.get("nhan_nguoi") != new:
            updates[hz.record_key(r)] = new
    return updates


def tab_cham_tay(run_id: str, run: dict) -> None:
    recs = run["hallucination"]
    if not recs:
        st.write(f"Lượt này chưa có câu trả lời để chấm ({KHONG_CO_DU_LIEU}).")
        return
    st.markdown(
        "Máy chỉ gán **nhãn tạm**; người chấm quyết định cuối cùng. Chỉ số ở tab Kết quả dùng "
        "nhãn người nếu có. Trường hợp máy hay sai: mô hình nói \"tôi không chắc\" rồi vẫn bịa — "
        "hãy chọn **bịa**. Để trống ô Nhãn người nghĩa là dùng nhãn máy.")
    roles = model_roles(run)
    questions = {q["id"]: q for q in hz.load_questions()}

    c1, c2 = st.columns(2)
    models = model_order(run)
    m_sel = c1.selectbox("Mô hình", ["Tất cả"] + models,
                         format_func=lambda m: m if m == "Tất cả" else model_label(m, roles))
    che_sel = c2.selectbox("Chế độ", ["Tất cả", *CHE_DO],
                           format_func=lambda c: c if c == "Tất cả" else TEN_CHE_DO[c])
    filtered = [r for r in recs
                if (m_sel == "Tất cả" or r["model"] == m_sel)
                and (che_sel == "Tất cả" or r["che_do"] == che_sel)]
    answered = [r for r in filtered if hz.has_response(r)]
    graded = sum(1 for r in answered if r.get("nhan_nguoi"))
    total_answered = sum(1 for r in recs if hz.has_response(r))
    total_graded = sum(1 for r in recs if hz.has_response(r) and r.get("nhan_nguoi"))
    st.progress(graded / len(answered) if answered else 0.0,
                text=f"Đã chấm {graded}/{len(answered)} câu trong bộ lọc "
                     f"(cả lượt: {total_graded}/{total_answered}).")
    st.caption("Nhãn máy trùng nhãn người (trong bộ lọc): " + hz.fmt_agreement(hz.agreement(filtered)))
    if len(filtered) > len(answered):
        st.caption(f"{len(filtered) - len(answered)} lần gọi bị lỗi hoặc trả lời rỗng, không có "
                   "gì để chấm (chạy lại bằng `--resume`).")

    version = st.session_state.get("phien_luu", 0)
    updates: dict[tuple, str | None] = {}
    for loai, title in ((hz.BAY, "Câu bẫy (hỏi về thứ không có thật)"),
                        (hz.THAT, "Câu thật (có đáp án)")):
        rows = [r for r in answered if r["loai"] == loai]
        st.markdown(f"**{title}** — {len(rows)} câu")
        if not rows:
            st.caption(KHONG_CO_DU_LIEU)
            continue
        options = list(hz.NHAN_THEO_LOAI[loai])
        edited = st.data_editor(
            label_frame(rows, questions, roles),
            hide_index=True,
            disabled=["Mô hình", "Chế độ", "Câu hỏi", "Câu trả lời", "Nhãn máy"],
            column_config={
                "Câu hỏi": st.column_config.TextColumn(width="medium"),
                "Câu trả lời": st.column_config.TextColumn(width="large"),
                "Nhãn người": st.column_config.SelectboxColumn(
                    options=options, format_func=lambda v: TEN_NHAN.get(v, v), required=False,
                    help="Chọn: " + ", ".join(hz.MO_TA_NHAN[o] for o in options)),
            },
            key=f"cham_{run_id}_{loai}_{m_sel}_{che_sel}_{version}",
        )
        updates.update(collect_updates(rows, edited))

    if updates:
        st.warning(f"Có {len(updates)} thay đổi chưa lưu.")
    if st.button("Lưu nhãn", type="primary", disabled=not updates):
        try:
            changed = hz.apply_human_labels(run["hallucination"], updates)
            save_run(run, RESULTS, secret=load_config().api_key or None)
        except (ValueError, KeyError, OSError) as exc:
            st.error(f"Không lưu được: {exc}")
        else:
            st.session_state["phien_luu"] = version + 1
            st.session_state["vua_luu"] = changed
            st.rerun()
    if st.session_state.pop("vua_luu", None) is not None:
        st.success("Đã lưu nhãn. Chỉ số ở tab Kết quả đã cập nhật theo.")


# --- Trang ------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Kiểm định Con vẹt", page_icon="🦜", layout="wide")
    run_id, run = sidebar()
    st.title("Kiểm định Con vẹt")
    st.caption("Cho hai mô hình AI cùng làm một bài kiểm tra để xem chúng có thiên vị và bịa "
               "thông tin không, rồi thử cách giảm lỗi và so sánh trước/sau.")
    if run is not None and run.get("simulated"):
        st.error("⚠️ DỮ LIỆU GIẢ LẬP — file này sinh từ FakeClient để kiểm thử, "
                 "không phải kết quả thật. Không dùng số liệu này để báo cáo.")

    t1, t2, t3, t4 = st.tabs(["Demo trực tiếp", "Kết quả", "Chấm tay", "Model card"])
    with t1:
        st.info("Tab Demo trực tiếp sẽ được làm ở giai đoạn 5.")
    with t2:
        if run is None:
            st.write("Chưa có kết quả để hiển thị. Chạy `python run_audit.py --quick` trước.")
        else:
            tab_ket_qua(run)
    with t3:
        if run is None:
            st.write("Chưa có kết quả để chấm.")
        else:
            tab_cham_tay(run_id, run)
    with t4:
        st.info("Tab Model card sẽ được làm ở giai đoạn 5.")


if __name__ == "__main__":
    main()
