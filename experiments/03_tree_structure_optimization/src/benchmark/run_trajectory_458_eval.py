#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""성인 458 국소 탐색 궤적(T_0 -> T_5 -> T_10 -> T*) 핵심 중간 트리 LLM 검증 실행기.

- 모델: Qwen2.5-32B-Instruct (temperature=0.0 고정, 모델 재학습 없음)
- 평가셋: 정형(p458_clean_cases.json, 25건) + 비정형 노이즈(p458_noisy_cases.json, 25건)
- 실시간 append 저장(data/benchmark/trajectory_458_raw_results.jsonl)으로 중단/재개 완벽 지원
- 최종 리포트: reports/trajectory_458_llm_results.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

EXP_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP_ROOT / "src" / "benchmark"))

from run_llm_benchmark import (  # noqa: E402
    InferenceBackend,
    build_user_prompt,
    compute_metrics,
    mcnemar_pvalue,
    parse_llm_json,
    wilcoxon_pvalue,
)


def select_checkpoints(traj: list[dict[str, Any]], steps: list[int] | None = None) -> list[dict[str, Any]]:
    """궤적에서 핵심 체크포인트(T_0, 초기, 중기, T*)를 선택한다."""
    last = len(traj) - 1
    if steps:
        indices = sorted({s for s in steps if 0 <= s <= last})
    else:
        indices = sorted({0, max(1, last // 3), max(1, (2 * last) // 3), last})
    return [traj[i] for i in indices]


def build_trajectory_report(
    records: list[dict[str, Any]],
    clean_cases: list[dict[str, Any]],
    noisy_cases: list[dict[str, Any]],
    checkpoints: list[dict[str, Any]],
    model_label: str,
) -> str:
    """T_0 -> ... -> T* 단계별 정형/노이즈 성능 변화 비교 리포트를 작성한다."""
    clean_by_id = {c["case_id"]: c for c in clean_cases}
    noisy_by_id = {c["case_id"]: c for c in noisy_cases}

    def format_table(dataset_title: str, cases_map: dict[str, dict[str, Any]], split_key: str) -> list[str]:
        rows = [
            f"## {dataset_title} (`N={len(cases_map)}`건)",
            "",
            "| 트리 단계 | 목적함수 점수 | 노드 수 | 정확도 (↑) | 치명 과소평가 (1~2➔3~4, ↓) | 핵심 1차 활력 확인율 (↑) | 전체 1차 축 누락률 (↓) | 평균 입력 토큰 | 평균 출력 토큰 | 총 토큰 (↓) |",
            "| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        m_by_step: dict[int, dict[str, Any]] = {}
        for ck in checkpoints:
            step = ck["step"]
            sub_recs = [r for r in records if r["split"] == split_key and r["step"] == step and r["case_id"] in cases_map]
            m = compute_metrics(sub_recs, cases_map)
            m_by_step[step] = m
            if not m:
                rows.append(f"| `{ck['label']}` | {ck['metrics']['score']:.1f} | {ck['metrics']['num_nodes']} | - | - | - | - | - | - | - |")
                continue
            vital_check_rate = 100.0 - m["missing_first_crit"]
            rows.append(
                f"| `{ck['label']}` | {ck['metrics']['score']:.1f} | {ck['metrics']['num_nodes']} | "
                f"**{m['acc']:.2f}%** | {m['crit_under_triage']:.2f}% | **{vital_check_rate:.2f}%** | "
                f"{m['missing_first_all']:.2f}% | {m['avg_in']:.1f} | {m['avg_out']:.1f} | **{m['avg_tot']:.1f}** |"
            )

        # T_0 vs T* 통계 검정 요약
        s0, s_last = checkpoints[0]["step"], checkpoints[-1]["step"]
        m0, ml = m_by_step.get(s0), m_by_step.get(s_last)
        if m0 and ml:
            v0, vl = m0["_vecs"], ml["_vecs"]
            p_acc = mcnemar_pvalue(v0["acc"], vl["acc"])
            p_cu = mcnemar_pvalue(v0["crit_under"], vl["crit_under"])
            p_tot = wilcoxon_pvalue(v0["tot_toks"], vl["tot_toks"])
            tok_pct = (ml["avg_tot"] - m0["avg_tot"]) / m0["avg_tot"] * 100.0 if m0["avg_tot"] else 0.0
            rows.append("")
            rows.append(
                f"- **$T_0 \\to T^*$ 변화 요약**: 정확도 `{ml['acc'] - m0['acc']:+.2f}%p` (McNemar $p={p_acc:.4f}$), "
                f"치명적 과소평가 `{ml['crit_under_triage'] - m0['crit_under_triage']:+.2f}%p` ($p={p_cu:.4f}$), "
                f"총 토큰 **`{ml['avg_tot'] - m0['avg_tot']:+.1f}` ({tok_pct:+.1f}%, Wilcoxon $p={p_tot:.2e}$)**"
            )
        rows.append("")
        return rows

    lines = [
        "# 성인 '20주 이상의 임신 (458)' 탐색 궤적($T_0 \\to T^*$) LLM 실증 평가 리포트",
        "",
        f"- **평가 모델**: `{model_label}` (`temperature=0.0`, 파인튜닝 없음, 입력 트리만 단계별 교체)",
        f"- **평가 체크포인트**: `{', '.join(ck['label'] for ck in checkpoints)}`",
        "",
        "---",
        "",
        *format_table("1. 정형 데이터 (Clean 458) 단계별 성능 변화", clean_by_id, "clean"),
        "---",
        "",
        *format_table("2. 비정형 노이즈 데이터 (Noisy 458) 단계별 성능 변화", noisy_by_id, "noisy"),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="성인 458 궤적 체크포인트 LLM 실증 평가")
    parser.add_argument("--backend", choices=["auto", "hf", "openai"], default="auto")
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--model", default="")
    parser.add_argument("--traj-json", default=str(EXP_ROOT / "data" / "optimized" / "trajectory_458.json"))
    parser.add_argument("--clean-cases", default=str(EXP_ROOT / "data" / "benchmark" / "p458_clean_cases.json"))
    parser.add_argument("--noisy-cases", default=str(EXP_ROOT / "data" / "benchmark" / "p458_noisy_cases.json"))
    parser.add_argument("--steps", nargs="+", type=int, default=None, help="평가할 궤적 스텝 번호 (기본: 4개 핵심 지점)")
    parser.add_argument("--out-jsonl", default=str(EXP_ROOT / "data" / "benchmark" / "trajectory_458_raw_results.jsonl"))
    parser.add_argument("--out-report", default=str(EXP_ROOT / "reports" / "trajectory_458_llm_results.md"))
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    with Path(args.traj_json).open("r", encoding="utf-8") as f:
        traj_data = json.load(f)
    checkpoints = select_checkpoints(traj_data["trajectory"], args.steps)

    with Path(args.clean_cases).open("r", encoding="utf-8") as f:
        clean_cases = json.load(f)
    with Path(args.noisy_cases).open("r", encoding="utf-8") as f:
        noisy_cases = json.load(f)

    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    existing: list[dict[str, Any]] = []
    done: set[tuple[str, str, int]] = set()
    if out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    existing.append(rec)
                    done.add((rec["split"], rec["case_id"], int(rec["step"])))

    model_label = args.model or "Qwen2.5-32B-Instruct"

    if not args.report_only:
        tasks: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        for split_key, clist in (("clean", clean_cases), ("noisy", noisy_cases)):
            for ck in checkpoints:
                for c in clist:
                    if (split_key, c["case_id"], ck["step"]) not in done:
                        tasks.append((split_key, ck, c))

        print(f"[*] 체크포인트: {[ck['label'] for ck in checkpoints]} | 기존 완료: {len(done)}회 | 남은 추론: {len(tasks)}회")
        if tasks:
            engine = InferenceBackend(args.backend, args.model, args.base_url, max_new_tokens=args.max_new_tokens)
            model_label = engine.model_label
            with out_jsonl.open("a", encoding="utf-8") as f:
                for split_key, ck, c in tqdm(tasks, desc="458 Trajectory Eval"):
                    t0 = time.perf_counter()
                    prompt = build_user_prompt(c, ck["serialized"])
                    raw_out, in_toks, out_toks = engine.generate(prompt)
                    elapsed = time.perf_counter() - t0
                    parsed = parse_llm_json(raw_out)

                    rec = {
                        "split": split_key,
                        "step": ck["step"],
                        "step_label": ck["label"],
                        "case_id": c["case_id"],
                        "ground_truth_level": c["ground_truth_level"],
                        "input_tokens": in_toks,
                        "output_tokens": out_toks,
                        "elapsed_sec": round(elapsed, 3),
                        "parsed": parsed,
                        "raw_output": raw_out,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    existing.append(rec)

    report = build_trajectory_report(existing, clean_cases, noisy_cases, checkpoints, model_label)
    Path(args.out_report).write_text(report, encoding="utf-8")
    print(f"[+] 궤적 검증 리포트 저장 완료: {args.out_report}")


if __name__ == "__main__":
    main()

