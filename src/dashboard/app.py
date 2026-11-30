"""Learner dashboard: python -m streamlit run src/dashboard/app.py"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core  # noqa: E402

CORRECT, WRONG, NEUTRAL = "#2166ac", "#d95f02", "#8a8f98"
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}
STATUS = {core.SEEN: "Đã làm trong đoạn này", core.EARLIER_SEGMENT: "Đã làm ở đoạn trước (mô hình không còn thấy)",
          core.NOT_SEEN: "Chưa làm tính đến bước này (suy luận)"}
SYMBOL = {core.SEEN: "square", core.EARLIER_SEGMENT: "square-dot", core.NOT_SEEN: "square"}

st.set_page_config(page_title="Theo dõi tri thức", page_icon="📈", layout="wide")
st.markdown("<style>.block-container{padding-top:2rem}[data-testid=stMetricValue]{font-size:1.45rem}</style>",
            unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_bundle(root: str) -> core.Bundle:
    return core.Bundle(root)


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def get_model(root: str, variant: str):
    model, payload = core.load_model(get_bundle(root), variant)
    return model, payload, core.initial_probability(model)


@st.cache_data(show_spinner="Đang tính trạng thái tri thức...", max_entries=64)
def get_trace(root: str, variant: str, student: int) -> list[np.ndarray]:
    return core.trace_student(get_model(root, variant)[0], get_bundle(root), student)


ROOT = os.environ.get("GKT_BUNDLE", core.DEFAULT_BUNDLE)
OUT_ARG = ' --out "$GKT_BUNDLE"' if os.environ.get("GKT_BUNDLE") else ""
if not os.path.exists(os.path.join(ROOT, "test.npz")):
    st.error(f"Chưa có dữ liệu bundle. Chạy `python src/dashboard/export_bundle.py data --data-dir <thư mục dữ liệu>{OUT_ARG}`.")
    st.stop()
bundle = get_bundle(ROOT)
variants = bundle.available_variants()
if not variants:
    st.error(f"Bundle chưa có weight. Chạy `python src/dashboard/export_bundle.py models{OUT_ARG}` (cần `WANDB_API_KEY`).")
    st.stop()

report_cases = bundle.report_cases()
case_by_id = {row["id"]: row for row in report_cases}
CASE_NONE = "— Không chọn ca báo cáo —"

ss = st.session_state


def last_step(student: int, segment: int) -> int:
    return len(bundle.segments(student)[segment][0]) - 1


def go_to(step: int, follow_concept: bool = True) -> None:
    clear_report_case()
    c = bundle.segments(ss.student)[ss.segment][0]
    ss.step = int(np.clip(step, 0, len(c) - 1))
    if follow_concept:
        ss.concept = int(c[ss.step])
    ss.nonce += 1



if "student" not in ss:
    ss.student, ss.segment, ss.nonce = 0, 0, 0
    ss.step = last_step(0, 0)
    ss.concept = int(bundle.segments(0)[0][0][ss.step])


def clear_report_case() -> None:
    if ss.get("report_case") not in (None, CASE_NONE):
        ss.report_case = CASE_NONE


def on_report_case() -> None:
    row = case_by_id.get(ss.report_case)
    if row is None:
        return
    ss.student = row["student_idx"]
    ss.segment = row["segment_idx"]
    ss.step = row["step_idx"]
    ss.concept = bundle.names.index(row["concept"])
    if "trans" in variants:
        ss.variant = "trans"
    ss.nonce += 1


def on_model() -> None:
    clear_report_case()


def on_student() -> None:
    clear_report_case()
    ss.segment = 0
    go_to(last_step(ss.student, 0))


def on_segment() -> None:
    clear_report_case()
    go_to(last_step(ss.student, ss.segment))


def on_slider(key: str) -> None:
    clear_report_case()
    go_to(ss[key] - 1)


def on_points(key: str, follow_concept: bool = True) -> None:
    points = ss[key].selection.points
    if points:
        clear_report_case()
        go_to(int(points[0]["customdata"][0]), follow_concept)


def on_grid(key: str) -> None:
    points = ss[key].selection.points
    if points:
        clear_report_case()
        ss.concept = int(points[0]["customdata"][0])
        ss.nonce += 1


def on_table(key: str) -> None:
    rows = ss[key].selection.rows
    if rows:
        clear_report_case()
        go_to(int(rows[0]))


def on_concept() -> None:
    clear_report_case()
    ss.concept = ss.concept_select


# ------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Chọn người học")
    if report_cases:
        ss.setdefault("report_case", CASE_NONE)

        def case_label(case_id: str) -> str:
            if case_id == CASE_NONE:
                return case_id
            group = "Mô hình dự đoán đúng" if case_id.startswith("T") else "Mô hình dự đoán sai"
            return f"{case_id} · {group}"

        st.selectbox("Ca trong báo cáo", [CASE_NONE] + [row["id"] for row in report_cases],
                     key="report_case", format_func=case_label, on_change=on_report_case)
        st.caption("T/X là số thứ tự trong báo cáo; chỉ số điều hướng bên dưới là zero-based.")
    ss.setdefault("variant", variants[0])
    variant = st.selectbox("Mô hình", variants, key="variant", format_func=lambda v: core.VARIANTS[v],
                           on_change=on_model)
    model, payload, p_init = get_model(bundle.root, variant)
    auc = payload["summary"].get("test/auc")
    if auc is not None:
        st.caption(f"AUC trên toàn tập test (fold {bundle.manifest.get('fold', 0)}): **{auc:.4f}**")

    def student_label(s: int) -> str:
        info = bundle.student_summary(s)
        return f"HS {s + 1:03d} · {info['n']} lượt · đúng {info['correct']:.0%}"

    st.selectbox("Học sinh", range(bundle.num_students), key="student", format_func=student_label,
                 on_change=on_student)
    n_segments = len(bundle.rows[ss.student])
    st.selectbox("Đoạn lịch sử", range(n_segments), key="segment", on_change=on_segment,
                 format_func=lambda i: f"Đoạn {i + 1}/{n_segments}", disabled=n_segments == 1)
    st.caption("Lịch sử dài được cắt thành các đoạn tối đa 200 lượt. Mô hình bắt đầu lại từ đầu ở mỗi đoạn, "
               "đúng như lúc đánh giá.")

student, segment = ss.student, ss.segment
c, r = bundle.segments(student)[segment]
ss.step = min(ss.step, len(c) - 1)
step = ss.step
P = get_trace(ROOT, variant, student)[segment]
before = core.predictions_before(P, c, p_init)
status = core.concept_status(bundle, student, segment, step)
state = P[step]
gap = state - bundle.train_rate
no_data = np.isnan(bundle.train_rate)  # never practised in the training folds: P is not meaningful
info = bundle.student_summary(student)

selected_case = case_by_id.get(ss.get("report_case"))
if selected_case is not None:
    group = "Tốt: mô hình dự đoán đúng" if selected_case["id"].startswith("T") else "Xấu: mô hình dự đoán sai"
    st.subheader(f"Ca {selected_case['id']} · {group}")
    st.caption(f"Bảng III: HS {selected_case['student_idx']}, đoạn {selected_case['segment_idx']}, bước {selected_case['step_idx']} "
               "(đếm từ 0; giao diện đếm từ 1).")
    case_cols = st.columns(5)
    case_cols[0].metric("P_GKT trước trả lời", f"{selected_case['p_gkt']:.3f}")
    case_cols[1].metric("P_DKT trước trả lời", f"{selected_case['p_dkt']:.3f}")
    case_cols[2].metric("y thực tế", "1 · đúng" if r[step] else "0 · sai")
    case_cols[3].metric("KC đã làm đúng", f"{selected_case['prior_correct']}/{selected_case['prior_attempts']}")
    case_cols[4].metric("Concept", bundle.names[c[step]])
    st.info(f"Minh chứng: {selected_case['evidence']}")

# ------------------------------------------------------------------------- header
st.title(f"Học sinh {student + 1:03d}")
if bundle.manifest.get("demo"):
    st.warning("Bundle minh hoạ: weight chỉ huấn luyện rất ngắn, không dùng các số liệu này để đánh giá.")
cols = st.columns(4)
cols[0].metric("Tổng lượt làm", info["n"])
cols[1].metric("Tỉ lệ đúng", f"{info['correct']:.1%}")
cols[2].metric("Concept đã làm", f"{info['concepts']}/{bundle.num_c}")
cols[3].metric("Số đoạn", info["segments"])

# ------------------------------------------------------------------------- history
st.subheader("Lịch sử làm bài và xác suất dự đoán")
st.caption("Mỗi điểm là một lượt làm. Trục tung là xác suất mô hình dự đoán **trước khi** thấy câu trả lời. "
           "Bấm vào một điểm để xem lượt đó.")
x = np.arange(len(c))
hover = "<b>Bước %{customdata[1]}</b><br>%{customdata[2]}<br>P dự đoán: %{y:.3f}<br>%{customdata[3]}<extra></extra>"
custom = np.array([[int(t), int(t) + 1, bundle.names[c[t]], "Đúng" if r[t] else "Sai"] for t in x], dtype=object)
fig = go.Figure()
fig.add_scatter(x=x + 1, y=before, mode="lines", line={"color": NEUTRAL, "width": 1}, hoverinfo="skip", showlegend=False)
for mask, name, color, symbol in ((r == 1, "Đúng", CORRECT, "circle"), (r == 0, "Sai", WRONG, "x")):
    mask = mask & (x > 0)
    fig.add_scatter(x=x[mask] + 1, y=before[mask], customdata=custom[mask], mode="markers", name=name,
                    marker={"color": color, "symbol": symbol, "size": 8}, hovertemplate=hover,
                    unselected={"marker": {"opacity": 1}})
fig.add_scatter(x=[1], y=[before[0]], customdata=custom[:1], mode="markers", name="Bước đầu (không chấm)",
                marker={"color": NEUTRAL, "symbol": "diamond", "size": 9}, hovertemplate=hover,
                unselected={"marker": {"opacity": 1}})
fig.add_vline(x=step + 1, line={"color": "#6b4fbb", "width": 2})
fig.update_layout(height=300, margin={"l": 8, "r": 8, "t": 8, "b": 8}, dragmode=False, hovermode="closest",
                  legend={"orientation": "h", "y": 1.08, "x": 0}, xaxis_title="Bước trong đoạn",
                  yaxis={"title": "P(đúng)", "range": [0, 1.02]})
key = f"history_{ss.nonce}"
st.plotly_chart(fig, key=key, on_select=lambda: on_points(key), selection_mode="points", width="stretch",
                config=PLOT_CONFIG)

nav = st.columns([1, 1, 8])
nav[0].button("◀ Trước", on_click=go_to, args=(step - 1,), disabled=step == 0, width="stretch")
nav[1].button("Sau ▶", on_click=go_to, args=(step + 1,), disabled=step == len(c) - 1, width="stretch")
slider_key = f"slider_{ss.nonce}"
nav[2].slider("Bước", 1, len(c), step + 1, key=slider_key, on_change=on_slider, args=(slider_key,),
              label_visibility="collapsed")

# ------------------------------------------------------------------------- selected step
st.subheader(f"Bước {step + 1}: {bundle.names[c[step]]}")
cols = st.columns(4)
cols[0].metric("Kết quả thực tế", "Đúng" if r[step] else "Sai")
cols[1].metric("P trước khi trả lời", f"{before[step]:.3f}" if step else "Chưa chấm",
               help="Bước đầu của mỗi đoạn chưa có lịch sử nên không tính vào AUC." if not step else None)
cols[2].metric("P sau khi trả lời", f"{P[step, c[step]]:.3f}",
               f"{P[step, c[step]] - before[step]:+.3f}" if step else None)
if step < len(c) - 1:
    next_c = c[step + 1]
    cols[3].metric("Dự đoán lượt kế", f"{P[step, next_c]:.3f}", help=f"Concept kế tiếp: {bundle.names[next_c]}")
    st.caption(f"Lượt kế tiếp là **{bundle.names[next_c]}**; thực tế học sinh làm "
               f"**{'đúng' if r[step + 1] else 'sai'}**.")
else:
    cols[3].metric("Dự đoán lượt kế", "Hết đoạn")

# ------------------------------------------------------------------------- knowledge state + concept
left, right = st.columns([1.15, 1], gap="large")
with left:
    st.subheader("Trạng thái tri thức ước lượng")
    opts = st.columns(2)
    mode = opts[0].radio("Màu ô", ["So với mức chung", "Xác suất"], horizontal=True)
    order = opts[1].selectbox("Sắp xếp", ["Theo mã concept", "Xác suất giảm dần", "Chênh lệch tăng dần"])
    idx = {"Theo mã concept": np.arange(bundle.num_c), "Xác suất giảm dần": np.argsort(-np.where(no_data, -np.inf, state)),
           "Chênh lệch tăng dần": np.argsort(np.where(no_data, np.inf, gap))}[order]
    per_row = 17
    px, py = np.arange(len(idx)) % per_row, -(np.arange(len(idx)) // per_row)
    pos = {int(k): i for i, k in enumerate(idx)}
    grid = go.Figure()
    color = gap if mode == "So với mức chung" else state
    scale = {"colorscale": "RdBu", "cmin": -0.3, "cmax": 0.3} if mode == "So với mức chung" \
        else {"colorscale": "Blues", "cmin": 0, "cmax": 1}
    title = "P − mức chung" if mode == "So với mức chung" else "P(đúng)"
    ink = "#f2f3f5" if st.context.theme.type == "dark" else "#20242c"
    TILE_LINE = {core.SEEN: {"width": 2.2, "color": ink}, core.EARLIER_SEGMENT: {"width": 1, "color": ink},
                 core.NOT_SEEN: {"width": 1, "color": "#b9bec6"}}
    first = True
    for s in (core.SEEN, core.EARLIER_SEGMENT, core.NOT_SEEN):
        ids = idx[(status[idx] == s) & ~no_data[idx]]
        if not len(ids):
            continue
        at = np.array([pos[int(k)] for k in ids])
        data = np.array([[int(k), bundle.names[k], float(state[k]), float(gap[k]), STATUS[s]] for k in ids], dtype=object)
        marker = {"symbol": SYMBOL[s], "size": 20, "color": color[ids], "line": TILE_LINE[s],
                  "showscale": first, "colorbar": {"title": title, "thickness": 10, "len": .9}, **scale}
        grid.add_scatter(x=px[at], y=py[at], customdata=data, mode="markers", name=STATUS[s].split(" (")[0],
                         marker=marker, unselected={"marker": {"opacity": 1}},
                         hovertemplate="<b>%{customdata[1]}</b><br>P: %{customdata[2]:.3f}<br>"
                                       "So với mức chung: %{customdata[3]:+.3f}<br>%{customdata[4]}<extra></extra>")
        first = False
    ids = idx[no_data[idx]]
    if len(ids):
        at = np.array([pos[int(k)] for k in ids])
        grid.add_scatter(x=px[at], y=py[at], customdata=[[int(k), bundle.names[k]] for k in ids], mode="markers",
                         name="Không có dữ liệu train", unselected={"marker": {"opacity": 1}},
                         marker={"symbol": "square-x", "size": 20, "color": "#e3e5e9", "line": {"width": 1, "color": "#8a8f98"}},
                         hovertemplate="<b>%{customdata[1]}</b><br>Không có dữ liệu train<extra></extra>")
    grid.add_scatter(x=[px[pos[ss.concept]]], y=[py[pos[ss.concept]]], mode="markers", hoverinfo="skip", showlegend=False,
                     marker={"symbol": "square-open", "size": 27, "color": "#6b4fbb", "line": {"width": 3}})
    grid.update_layout(height=330, margin={"l": 4, "r": 4, "t": 4, "b": 4}, dragmode=False, hovermode="closest",
                       legend={"orientation": "h", "y": -0.02, "x": 0, "font": {"size": 11}},
                       xaxis={"visible": False, "range": [-.7, per_row - .3]},
                       yaxis={"visible": False, "range": [py.min() - .7, .7]})
    grid_key = f"grid_{ss.nonce}"
    st.plotly_chart(grid, key=grid_key, on_select=lambda: on_grid(grid_key), selection_mode="points",
                    width="stretch", config=PLOT_CONFIG)
    st.caption("P là xác suất làm đúng một câu của concept ở lượt kế, không phải mức thành thạo. "
               "Mức chung là tỉ lệ đúng của concept trên tập train.")

with right:
    st.subheader("Chi tiết concept")
    ss.concept_select = ss.concept
    st.selectbox("Concept", range(bundle.num_c), key="concept_select", on_change=on_concept,
                 format_func=lambda k: bundle.names[k], label_visibility="collapsed")
    k = ss.concept
    attempts, correct = core.attempts_until(bundle, student, segment, step, k)
    if no_data[k]:
        st.info("Concept này không xuất hiện trong tập train nên mô hình không có cơ sở để ước lượng.")
    else:
        m = st.columns(3)
        m[0].metric("P hiện tại", f"{state[k]:.3f}")
        m[1].metric("So với mức chung", "—" if np.isnan(gap[k]) else f"{gap[k]:+.3f}")
        m[2].metric("Đúng / đã làm", f"{correct}/{attempts}")
        n_train = bundle.concept_info[k]["train_n"]
        note = f"{STATUS[int(status[k])]} · mức chung dựa trên {n_train} lượt trong tập train"
        st.caption(note + (" (ít dữ liệu, nên đọc thận trọng)" if n_train < 30 else ""))
        line = go.Figure()
        line.add_scatter(x=x + 1, y=P[:, k], mode="lines", name="P theo thời gian", line={"color": "#6b4fbb", "width": 2},
                         hovertemplate="Bước %{x}<br>P: %{y:.3f}<extra></extra>")
        if not np.isnan(bundle.train_rate[k]):
            line.add_hline(y=float(bundle.train_rate[k]), line={"color": NEUTRAL, "dash": "dot"},
                           annotation_text="mức chung", annotation_position="top right")
        hit = np.flatnonzero(c == k)
        for val, name, col, sym in ((1, "Làm đúng", CORRECT, "circle"), (0, "Làm sai", WRONG, "x")):
            pts = hit[r[hit] == val]
            if len(pts):
                line.add_scatter(x=pts + 1, y=P[pts, k], customdata=custom[pts], mode="markers", name=name,
                                 marker={"color": col, "symbol": sym, "size": 9}, unselected={"marker": {"opacity": 1}},
                                 hovertemplate="Bước %{customdata[1]}<br>P sau trả lời: %{y:.3f}<br>%{customdata[3]}<extra></extra>")
        line.add_vline(x=step + 1, line={"color": "#6b4fbb", "width": 1})
        line.update_layout(height=250, margin={"l": 8, "r": 8, "t": 8, "b": 8}, dragmode=False, hovermode="closest",
                           legend={"orientation": "h", "y": 1.14, "x": 0}, xaxis_title="Bước trong đoạn",
                           yaxis={"title": "P(đúng)", "range": [0, 1.02]})
        line_key = f"concept_{ss.nonce}"
        st.plotly_chart(line, key=line_key, on_select=lambda: on_points(line_key, False), selection_mode="points",
                        width="stretch", config=PLOT_CONFIG)

# ------------------------------------------------------------------------- table
st.subheader("Bảng lịch sử của đoạn")
table = pd.DataFrame({"Bước": x + 1, "Concept": [bundle.names[i] for i in c],
                      "Kết quả": ["Đúng" if v else "Sai" for v in r],
                      "P trước khi trả lời": np.r_[np.nan, before[1:].astype(float)],
                      "P sau khi trả lời": P[x, c].astype(float)})
table_key = f"table_{ss.nonce}"
styled = table.style.format({"P trước khi trả lời": "{:.3f}", "P sau khi trả lời": "{:.3f}"}, na_rep="Chưa chấm")
st.dataframe(styled, key=table_key, on_select=lambda: on_table(table_key), selection_mode="single-row",
             hide_index=True, height=300, width="stretch")
