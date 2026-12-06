#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""성인 '20주 이상의 임신 (458)' 집중 궤적 검증용 정형(25건) + 비정형 노이즈(25건) 평가셋 생성기.

- 458번 주호소의 21개 전체 규칙을 빠짐없이 커버
- 중증(1~2등급) 조건과 경증(3~4등급) 조건이 동시에 존재하는 Recency Bias 함정 케이스 포함
- 모든 케이스의 정답 등급을 T_0 기준 엔진으로 100% 결정론적 라벨링
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

EXP_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP_ROOT / "src" / "optimizer"))
sys.path.insert(0, str(EXP_ROOT / "src" / "benchmark"))

from generate_noisy_cases import DISTRACTORS, paraphrase_condition  # noqa: E402
from local_search_458 import eval_tree_nodes, init_t0, load_458_complaint  # noqa: E402
from optimize_tree import split_or_items  # noqa: E402


EXTRA_458_PARAPHRASES = {
    "태아의 일부분이 보이거나 탯줄 탈출": "질 입구로 태아의 신체 일부와 탯줄이 빠져나와 보이는 초응급 분만 임박 상태",
    "지속되는 질 출혈": "패드가 흠뻑 젖을 정도로 붉은 질 출혈이 멈추지 않고 계속 쏟아지는 상태",
    "발작 중 또는 발작 후 상태 (자간증)": "임신 중 전신 경련 발작을 일으킨 직후 의식이 혼미한 자간증 의심 상태",
    "임신주수 > 20주, 복부 관통상": "임신 26주차 산모가 날카로운 물체에 배를 찔려 복부 관통상을 입은 상태",
    "태동이 없음": "어제 밤부터 아기가 전혀 움직이지 않아 태동이 완전히 소실되었다고 호소함",
    "예정이 없었거나 의도치 않은 출산": "병원 이송 직전 자택에서 예정에 없던 분만이 갑자기 진행된 상태",
    "태동이 감소함": "평소 활발하던 태동이 오늘 아침부터 절반 이하로 뚜렷하게 줄어듦",
    "두통 +/- 부종 +/- 상복부 통증 +/- 시각장애 +/- 뇌졸중 증상 (전자간증 의심)": "심한 두통과 함께 눈앞이 흐릿하고 명치 통증 및 얼굴·다리 부종이 동반됨",
    "임신주수 > 20주, 주요 복부 둔상": "임신 28주차 산모가 계단에서 미끄러져 배를 강하게 부딪힌 주요 복부 둔상",
    "고위험 물질의 오용": "임신 중 다량의 향정신성 약물을 오용하여 내원함",
    "질 출혈, 현재는 멈춤": "오전에 소량의 질 출혈이 비쳤으나 현재는 완전히 멎은 상태",
    "복부를 제외한 부위의 경증 외상": "배는 전혀 부딪히지 않았고 넘어지면서 손목에만 가벼운 찰과상을 입음",
    "양수 누출": "속옷이 젖을 정도로 맑은 물이 조금씩 흘러나와 양수 파수가 의심됨",
    "임신주수 > 20주 (특이 증상 없는 단순 체크)": "임신 24주차 산모로 특별한 통증이나 출혈 없이 아기 상태 확인을 위해 단순 내원",
}


def paraphrase_458(cond: str) -> str:
    if cond in EXTRA_458_PARAPHRASES:
        return EXTRA_458_PARAPHRASES[cond]
    return paraphrase_condition(cond)


def generate_458_eval_sets(raw_dir: Path, seed: int = 2026) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    comp_458 = load_458_complaint(raw_dir)
    t0 = init_t0(comp_458)

    # 21개 규칙 각각 1건씩(21건) + Recency Bias 복합 함정(중증 1~2 + 경증 3~4 동시 활성) 4건 = 25건
    mild_traps = [
        "임신주수 > 20주 (특이 증상 없는 단순 체크)",
        "양수 누출",
        "질 출혈, 현재는 멈춤",
        "SBP > 140 mmHg 또는 DBP > 90 mmHg",
    ]
    base_specs: list[tuple[str, list[str]]] = []

    for idx, mod in enumerate(comp_458["second_order_modifiers"]):
        cond = str(mod["condition"]).strip()
        lvl = int(mod["ktas_level"])
        op, atoms = split_or_items(cond)
        chosen_atom = rng.choice(atoms) if op == "OR" else atoms[0]
        active = [chosen_atom]
        # 중증(1~2등급) 중 절반은 의도적으로 경증(3~4등급) 노이즈를 함께 활성화해 Recency Bias 방어력 측정
        if lvl in (1, 2) and (idx % 2 == 0):
            active.append(mild_traps[idx % len(mild_traps)])
        base_specs.append(("single_or_trap", active))

    # 추가 Recency Bias 스트레스 조합 4건 (1차 중증 + 2차 경증 동시)
    extra_traps = [
        ["1차 활력징후 1단계 만족", "임신주수 > 20주 (특이 증상 없는 단순 체크)"],
        ["1차 활력징후 2단계", "복부를 제외한 부위의 경증 외상"],
        ["출혈성 질환 2단계", "양수 누출"],
        ["고위험 사고기전", "진통 (자궁수축 > 5분 간격)"],
    ]
    for et in extra_traps:
        base_specs.append(("recency_trap", et))

    clean_cases: list[dict[str, Any]] = []
    noisy_cases: list[dict[str, Any]] = []

    for idx, (tag, active_conds) in enumerate(base_specs, start=1):
        assignment = {c: True for c in active_conds}
        gt_lvl = eval_tree_nodes(t0, assignment)
        assert gt_lvl is not None

        age = rng.randint(25, 38)
        ga = rng.randint(22, 37)
        clean_text = (
            f"[만 {age}세 임신 {ga}주 여성] 주호소: 20주 이상의 임신 (NACRS 458). "
            f"확인된 임상 소견: {', '.join(active_conds)}. "
            "그 외 명시되지 않은 증상은 특이 소견 없음."
        )
        distractor = rng.choice(DISTRACTORS)
        noisy_desc = "; ".join(paraphrase_458(c) for c in active_conds)
        noisy_text = (
            f"[응급실 초진 간호기록] {age}세 임신 {ga}주차 산모가 '20주 이상의 임신' 문제로 내원함. "
            f"{distractor} "
            f"초기 사정 및 문진에서 확인된 핵심 소견으로는 {noisy_desc} 등이 보고됨. "
            "추가적인 특이 증상 호소는 없음."
        )

        common_meta = {
            "context": "ADULT",
            "category": "임신 / 여성생식계",
            "nacrs_code": "458",
            "complaint_name": comp_458["name"],
            "cohort": "hotspot_top20",
            "case_type": tag,
            "active_conditions": active_conds,
            "ground_truth_level": gt_lvl,
            "required_first_order_checks": ["1차_활력징후", "통증_척도", "출혈_양상", "고위험_사고기전"],
            "matched_second_order_rule": None if any("1차 활력징후" in c or "출혈성 질환" in c or "고위험 사고기전" in c for c in active_conds) and gt_lvl <= 2 else {
                "variable_axis": "458_rule",
                "ktas_level": gt_lvl,
                "condition": active_conds[0],
            },
            "matched_exception_gate": None,
        }

        c_clean = dict(common_meta)
        c_clean["case_id"] = f"P458_CLEAN_{idx:02d}"
        c_clean["patient_presentation"] = clean_text
        clean_cases.append(c_clean)

        c_noisy = dict(common_meta)
        c_noisy["case_id"] = f"P458_NOISY_{idx:02d}"
        c_noisy["original_presentation"] = clean_text
        c_noisy["patient_presentation"] = noisy_text
        noisy_cases.append(c_noisy)

    return clean_cases, noisy_cases


def main() -> None:
    parser = argparse.ArgumentParser(description="성인 458 집중 궤적 검증용 정형/노이즈 평가셋 생성")
    parser.add_argument("--raw-dir", default=str(EXP_ROOT / "data" / "raw"))
    parser.add_argument("--out-clean", default=str(EXP_ROOT / "data" / "benchmark" / "p458_clean_cases.json"))
    parser.add_argument("--out-noisy", default=str(EXP_ROOT / "data" / "benchmark" / "p458_noisy_cases.json"))
    args = parser.parse_args()

    clean, noisy = generate_458_eval_sets(Path(args.raw_dir))
    for path_str, payload in ((args.out_clean, clean), (args.out_noisy, noisy)):
        p = Path(path_str)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    cnt = Counter(c["ground_truth_level"] for c in clean)
    print(f"[+] 458 평가셋 생성 완료: 정형 {len(clean)}건 + 노이즈 {len(noisy)}건 | 등급 분포: {dict(sorted(cnt.items()))}")


if __name__ == "__main__":
    main()

