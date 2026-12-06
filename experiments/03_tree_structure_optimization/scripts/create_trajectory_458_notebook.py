#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""성인 458 단일-노드 국소 탐색 궤적(T_0 -> T*) & LLM 단계별 검증 시각화 노트북 생성기."""

import json
from pathlib import Path

from create_opt_notebook import code_cell, make_notebook, md_cell


def build_trajectory_notebook():
    cells = []

    cells.append(md_cell("""# 📈 Phase 4: 성인 '20주 이상의 임신 (458)' 단일-노드 국소 탐색 ($T_0 \\to T^*$) & LLM 궤적 검증
### 100% 논리적 동치성 + Recency Bias 벌점 기반 국소 탐색 및 `Qwen2.5-32B-Instruct` 단계별 성능 변화 분석

* **대상 주호소**: 성인 `20주 이상의 임신 (NACRS 458)` — 전체 326개 주호소 중 최대 병목(21규칙, 순차 깊이 23)
* **최적화 궤적**: $T_0$ (21노드) $\\to T_1 \\to \\dots \\to T^*$ ($T_{14}$, 11노드, 매 스텝 2,637건 100% 동치성 검증 통과)
* **LLM 검증**: 모델 재학습 없이 `T_0`, `T_4`, `T_9`, `T* (T_14)` 4개 핵심 체크포인트를 정형(25건) + 비정형 노이즈(25건)로 평가"""))

    cells.append(md_cell("""---
## Step 1. 국소 탐색 수렴 곡선 ($T_0 \\to T_1 \\to \\dots \\to T^*$) 시각화"""))

    cells.append(code_cell(r"""# Step 1: 14스텝 단일 노드 국소 탐색 수렴 곡선 및 변형 궤적 테이블
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

CWD = Path.cwd()
EXP_ROOT = CWD if (CWD / "src" / "benchmark").exists() else (
    CWD.parent if (CWD.parent / "src" / "benchmark").exists() else Path("/home/meisteryi/문서/KTAS-LLM/experiments/03_tree_structure_optimization")
)
sys.path.insert(0, str(EXP_ROOT / "src" / "benchmark"))

from run_llm_benchmark import compute_metrics, mcnemar_pvalue, wilcoxon_pvalue
from run_trajectory_458_eval import select_checkpoints

plt.rcParams["font.family"] = "Noto Sans CJK KR"
plt.rcParams["axes.unicode_minus"] = False

REPORTS_DIR = EXP_ROOT / "reports"
with (EXP_ROOT / "data" / "optimized" / "trajectory_458.json").open("r", encoding="utf-8") as f:
    traj_data = json.load(f)

traj = traj_data["trajectory"]
df_traj = pd.DataFrame([
    {
        "Step": t["step"],
        "Label": t["label"],
        "Move": t["move_type"],
        "Description": t["move_desc"],
        "Score": t["metrics"]["score"],
        "Nodes": t["metrics"]["num_nodes"],
        "Axis_Switches": t["metrics"]["axis_switches"],
        "Tokens": t["metrics"]["tokens"],
        "Recency_Violations": t["metrics"]["cross_tier_inversions"] + t["metrics"]["mixed_tier_nodes"],
    }
    for t in traj
])
display(df_traj)

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), dpi=140)
axes[0].plot(df_traj["Step"], df_traj["Score"], marker="o", color="#2ecc71", lw=2.2)
axes[0].set_title("1. 목적함수 점수 수렴 곡선 (↑)", fontweight="bold")
axes[0].set_xlabel("Optimization Step (k)")
axes[0].set_ylabel("Objective Score")
axes[0].grid(alpha=0.3)

axes[1].plot(df_traj["Step"], df_traj["Nodes"], marker="s", color="#3498db", lw=2.2, label="노드 수")
axes[1].plot(df_traj["Step"], df_traj["Axis_Switches"], marker="^", color="#e67e22", lw=2.0, label="임상 축 전환")
axes[1].set_title("2. 노드 압축 & 축 전환 감소 (↓)", fontweight="bold")
axes[1].set_xlabel("Optimization Step (k)")
axes[1].legend()
axes[1].grid(alpha=0.3)

axes[2].plot(df_traj["Step"], df_traj["Tokens"], marker="D", color="#9b59b6", lw=2.2)
axes[2].set_title("3. Qwen2.5 직렬화 토큰 변화 (↓)", fontweight="bold")
axes[2].set_xlabel("Optimization Step (k)")
axes[2].set_ylabel("Prompt Tokens")
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(REPORTS_DIR / "local_search_458_convergence.png", bbox_inches="tight", dpi=150)
plt.show()"""))

    cells.append(md_cell("""---
## Step 2. 궤적 핵심 체크포인트 (`T_0 -> T_4 -> T_9 -> T*`) LLM 실증 결과 비교"""))

    cells.append(code_cell(r"""# Step 2: 정형(25건) 및 노이즈(25건) 궤적별 LLM 성능 곡선 시각화
with (EXP_ROOT / "data" / "benchmark" / "p458_clean_cases.json").open("r", encoding="utf-8") as f:
    clean_cases = json.load(f)
with (EXP_ROOT / "data" / "benchmark" / "p458_noisy_cases.json").open("r", encoding="utf-8") as f:
    noisy_cases = json.load(f)

clean_map = {c["case_id"]: c for c in clean_cases}
noisy_map = {c["case_id"]: c for c in noisy_cases}
checkpoints = select_checkpoints(traj)

raw_path = EXP_ROOT / "data" / "benchmark" / "trajectory_458_raw_results.jsonl"
records = []
if raw_path.exists():
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

rows = []
for split_key, cmap in (("clean", clean_map), ("noisy", noisy_map)):
    for ck in checkpoints:
        sub = [r for r in records if r["split"] == split_key and r["step"] == ck["step"] and r["case_id"] in cmap]
        m = compute_metrics(sub, cmap)
        if m:
            rows.append({
                "Split": "정형 (Clean)" if split_key == "clean" else "비정형 노이즈 (Noisy)",
                "Step": ck["step"],
                "Label": ck["label"],
                "Accuracy (%)": round(m["acc"], 2),
                "Crit Under-triage (%)": round(m["crit_under_triage"], 2),
                "1차 활력 확인율 (%)": round(100.0 - m["missing_first_crit"], 2),
                "전체 1차 축 누락률 (%)": round(m["missing_first_all"], 2),
                "총 토큰": round(m["avg_tot"], 1),
            })

df_llm = pd.DataFrame(rows)
display(df_llm)

if not df_llm.empty:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=140)
    metrics_cfg = [
        ("Accuracy (%)", "1. 최종 등급 정확도 변화 (↑)", (60, 105)),
        ("Crit Under-triage (%)", "2. 치명적 과소평가율 (1~2➔3~4, ↓)", (-2, 35)),
        ("1차 활력 확인율 (%)", "3. 핵심 1차 활력징후 확인율 (↑)", (50, 105)),
        ("총 토큰", "4. 환자 1건당 총 소모 토큰 수 (↓)", None),
    ]
    for ax, (col, title, ylim) in zip(axes.flat, metrics_cfg):
        for sp, color, marker in (("정형 (Clean)", "#2980b9", "o"), ("비정형 노이즈 (Noisy)", "#e74c3c", "s")):
            sub_df = df_llm[df_llm["Split"] == sp]
            if not sub_df.empty:
                ax.plot(sub_df["Label"], sub_df[col], marker=marker, lw=2.3, color=color, label=sp)
                for x_lbl, y_val in zip(sub_df["Label"], sub_df[col]):
                    ax.annotate(f"{y_val:.1f}", (x_lbl, y_val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, fontweight="bold")
        ax.set_title(title, fontweight="bold")
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "trajectory_458_llm_dashboard.png", bbox_inches="tight", dpi=150)
    plt.show()"""))

    cells.append(md_cell("""---
## Step 3. $T_0$ vs $T^*$ 대표 방어 사례 비교 뷰어"""))

    cells.append(code_cell(r"""# Step 3: 노이즈 환경에서 T_0 실패 -> T* 성공(또는 토큰 대폭 절감) 대표 사례 출력
s0, s_last = checkpoints[0]["step"], checkpoints[-1]["step"]
n0 = {r["case_id"]: r for r in records if r["split"] == "noisy" and r["step"] == s0}
nl = {r["case_id"]: r for r in records if r["split"] == "noisy" and r["step"] == s_last}

wins = []
for cid in sorted(set(n0) & set(nl)):
    gt = noisy_map[cid]["ground_truth_level"]
    l0 = int(n0[cid]["parsed"].get("final_ktas_level", 0))
    ll = int(nl[cid]["parsed"].get("final_ktas_level", 0))
    if l0 != gt and ll == gt:
        wins.append((0, cid))
    elif l0 == gt and ll == gt:
        wins.append((1, cid))

wins.sort()
for _, cid in wins[:5]:
    c = noisy_map[cid]
    r0, rl = n0[cid], nl[cid]
    print("=" * 88)
    print(f"📌 [{cid}] 정답 KTAS: {c['ground_truth_level']}단계 | 활성 조건: {c['active_conditions']}")
    print(f"   입력: {c['patient_presentation']}")
    print(f"   [T_0] 판정={r0['parsed'].get('final_ktas_level')}단계 | 토큰={r0['input_tokens']+r0['output_tokens']} | 1차축={r0['parsed'].get('checked_first_order_axes')}")
    print(f"   [T* ] 판정={rl['parsed'].get('final_ktas_level')}단계 | 토큰={rl['input_tokens']+rl['output_tokens']} | 1차축={rl['parsed'].get('checked_first_order_axes')}")"""))

    return make_notebook(cells)


if __name__ == "__main__":
    exp_root = Path(__file__).resolve().parents[1]
    nb_path = exp_root / "notebooks" / "03_local_search_458_trajectory.ipynb"
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    with nb_path.open("w", encoding="utf-8") as f:
        json.dump(build_trajectory_notebook(), f, ensure_ascii=False, indent=2)
    print(f"[+] 458 궤적 노트북 생성 완료: {nb_path}")

