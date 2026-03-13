"""
키워드 사전 자동 확장 파이프라인 - 통합 실행 스크립트
=====================================================

이 스크립트는 키워드 자동 확장의 전체 과정을 단계별로 실행하고
결과를 시각적으로 보여줍니다.

실행 방법:
    cd keyword_expansion_system
    python run_expansion_pipeline.py

전체 플로우:
    ┌──────────────────────────────────────────────────────┐
    │  Step 1: 초기 키워드 사전 로드 (사전학습 데이터)       │
    │          ↓                                            │
    │  Step 2: 인간 검증 완료 문서 데이터 로드               │
    │          ↓                                            │
    │  Step 3: TF-IDF + PMI 모델 학습                       │
    │          ↓                                            │
    │  Step 4: 키워드 후보 자동 추출                         │
    │          ↓                                            │
    │  Step 5: 고신뢰 → 자동승인 / 중신뢰 → 전문가 검토 큐  │
    │          ↓                                            │
    │  Step 6: 전문가 검토 시뮬레이션                        │
    │          ↓                                            │
    │  Step 7: 승인 키워드 사전 반영 + 저장                  │
    │          ↓                                            │
    │  Step 8: 확장된 사전으로 문서 분류 테스트               │
    └──────────────────────────────────────────────────────┘
"""

import sys
import json
import logging
from pathlib import Path
from collections import defaultdict
from fnmatch import fnmatch

# 프로젝트 루트를 path에 추가
sys.path.insert(0, str(Path(__file__).parent))

from configs.taxonomy_config import (
    INITIAL_KEYWORD_DICTIONARY,
    DEFAULT_WEIGHTS,
    EXPANSION_CONFIG,
    TAXONOMY,
)
from data.sample_training_data import generate_sample_documents
from keyword_extractor import CombinedKeywordExtractor, KoreanTokenizer
from keyword_dictionary_manager import KeywordDictionaryManager

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def print_section(title: str, char: str = "="):
    width = 70
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}\n")


def print_table(headers: list[str], rows: list[list], col_widths: list[int] = None):
    """간단한 테이블 출력"""
    if not col_widths:
        col_widths = [max(len(str(h)), max((len(str(r[i])) for r in rows), default=5)) + 2
                      for i, h in enumerate(headers)]

    # 헤더
    header_line = "│".join(str(h).center(w) for h, w in zip(headers, col_widths))
    separator = "┼".join("─" * w for w in col_widths)
    print(f"┌{'┬'.join('─' * w for w in col_widths)}┐")
    print(f"│{header_line}│")
    print(f"├{separator}┤")

    # 데이터
    for row in rows:
        row_line = "│".join(str(r).center(w) for r, w in zip(row, col_widths))
        print(f"│{row_line}│")

    print(f"└{'┴'.join('─' * w for w in col_widths)}┘")


# =====================================================
# 문서 분류기 (Fast Classifier) - 키워드 기반
# =====================================================

class KeywordBasedClassifier:
    """
    키워드 사전을 사용한 규칙 기반 빠른 분류기.
    자동 확장된 키워드도 분류에 활용됩니다.
    """

    def __init__(self, dictionary_manager: KeywordDictionaryManager):
        self.manager = dictionary_manager
        self.tokenizer = KoreanTokenizer()

    def classify(self, filename: str, text: str) -> dict:
        """
        문서를 분류합니다.

        Returns
        -------
        dict
            {category, confidence, matched_keywords, method}
        """
        scores = {}
        match_details = {}

        tokens = set(self.tokenizer.tokenize(text[:5000]))

        for category in self.manager.dictionary.keys():
            keywords = self.manager.get_keywords_for_classification(category)
            score = 0.0
            matched = []

            # Primary 키워드 매칭
            for kw_info in keywords.get("primary", []):
                if kw_info["word"] in tokens:
                    score += kw_info["weight"]
                    matched.append(("primary", kw_info["word"]))

            # Secondary 키워드 매칭
            for kw_info in keywords.get("secondary", []):
                if kw_info["word"] in tokens:
                    score += kw_info["weight"]
                    matched.append(("secondary", kw_info["word"]))

            # 자동 확장 키워드 매칭
            for kw_info in keywords.get("auto_expanded", []):
                if kw_info["word"] in tokens:
                    score += kw_info["weight"]
                    matched.append(("auto_expanded", kw_info["word"]))

            # Negative 키워드 페널티
            for kw_info in keywords.get("negative", []):
                if kw_info["word"] in tokens:
                    score += kw_info["weight"]  # weight가 음수
                    matched.append(("negative", kw_info["word"]))

            # 파일명 패턴 매칭
            config = INITIAL_KEYWORD_DICTIONARY.get(category, {})
            for pattern in config.get("filename_patterns", []):
                if fnmatch(filename.lower(), pattern.lower()):
                    score += DEFAULT_WEIGHTS["filename"]
                    matched.append(("filename_pattern", pattern))

            scores[category] = score
            match_details[category] = matched

        # 최고 점수 카테고리 선택
        if not scores or max(scores.values()) <= 0:
            return {
                "category": "UNCLASSIFIED",
                "confidence": 0.0,
                "matched_keywords": [],
                "method": "RULE_BASED",
            }

        best_category = max(scores, key=scores.get)
        max_score = scores[best_category]

        # Softmax-like 정규화로 신뢰도 계산
        import math
        total = sum(math.exp(s) for s in scores.values() if s > 0)
        confidence = math.exp(max_score) / total if total > 0 else 0

        return {
            "category": best_category,
            "confidence": round(confidence, 4),
            "score": round(max_score, 2),
            "matched_keywords": match_details[best_category],
            "method": "RULE_BASED",
            "all_scores": {k: round(v, 2) for k, v in sorted(scores.items(), key=lambda x: -x[1])[:5]},
        }


# =====================================================
# 메인 실행
# =====================================================

def main():
    print_section("건설 문서 키워드 사전 자동 확장 파이프라인", "═")

    # ─────────────────────────────────────────────
    # Step 1: 초기 키워드 사전 로드
    # ─────────────────────────────────────────────
    print_section("Step 1: 초기 키워드 사전 로드 (사전학습 데이터)")

    manager = KeywordDictionaryManager(storage_dir="./data")
    init_stats = manager.load_initial_dictionary()

    print(f"✓ 로드 완료")
    print(f"  카테고리 수: {init_stats['categories']}개")
    print(f"  총 키워드 수: {init_stats['total_keywords']}개")
    print(f"\n  카테고리별 키워드 수:")

    rows = []
    for cat, count in sorted(init_stats["breakdown"].items()):
        cat_name = cat.split(".")[-1] if "." in cat else cat
        rows.append([cat, cat_name, str(count)])

    print_table(
        ["카테고리 코드", "이름", "키워드 수"],
        rows,
        [30, 20, 12],
    )

    # ─────────────────────────────────────────────
    # Step 2: 인간 검증 완료 문서 데이터 로드
    # ─────────────────────────────────────────────
    print_section("Step 2: 인간 검증 완료 문서 데이터 로드")

    documents = generate_sample_documents(n_per_category=30)
    print(f"✓ {len(documents)}건의 검증 완료 문서 로드")

    # 카테고리별 분포
    cat_dist = defaultdict(int)
    for doc in documents:
        cat_dist[doc["human_verified_category"]] += 1

    print(f"\n  카테고리별 문서 분포:")
    for cat, count in sorted(cat_dist.items()):
        bar = "█" * count
        print(f"    {cat:30s} │ {bar} ({count}건)")

    # ─────────────────────────────────────────────
    # Step 3: TF-IDF + PMI 모델 학습
    # ─────────────────────────────────────────────
    print_section("Step 3: TF-IDF + PMI 모델 학습")

    print("  학습 중...")
    manager.train_extractor(documents)
    print("  ✓ TF-IDF 모델 학습 완료")
    print("  ✓ PMI 통계 수집 완료")
    print(f"\n  학습 데이터: {len(documents)}건 문서")
    print(f"  카테고리 수: {len(cat_dist)}개")

    # TF-IDF 상위 키워드 미리보기
    print(f"\n  [TF-IDF 상위 키워드 미리보기]")
    for category in list(cat_dist.keys())[:3]:
        tfidf_top = manager.extractor.tfidf_extractor.get_top_keywords(category, top_n=5)
        if tfidf_top:
            words = ", ".join(f"{w}({s:.3f})" for w, s in tfidf_top)
            print(f"    {category:30s} → {words}")

    # PMI 상위 연관 키워드 미리보기
    print(f"\n  [PMI 상위 연관 키워드 미리보기]")
    for category in list(cat_dist.keys())[:3]:
        pmi_top = manager.extractor.pmi_analyzer.get_top_associated_words(category, top_n=5, min_count=2)
        if pmi_top:
            words = ", ".join(f"{r['word']}(PMI={r['pmi']:.2f})" for r in pmi_top)
            print(f"    {category:30s} → {words}")

    # ─────────────────────────────────────────────
    # Step 4: 키워드 자동 확장 실행
    # ─────────────────────────────────────────────
    print_section("Step 4: 키워드 자동 확장 사이클 실행")

    expansion_result = manager.run_expansion_cycle(max_candidates_per_category=15)

    print(f"\n  확장 결과 요약:")
    print(f"  ┌─────────────────────────────────────────────┐")
    print(f"  │  자동 승인 (AUTO_APPROVE):  {len(expansion_result['auto_approved']):3d}건        │")
    print(f"  │  전문가 검토 (EXPERT_REVIEW): {len(expansion_result['sent_to_review']):3d}건        │")
    print(f"  │  건너뜀 (LOW_PRIORITY):      {len(expansion_result['low_priority_skipped']):3d}건        │")
    print(f"  └─────────────────────────────────────────────┘")

    # 자동 승인된 키워드 상세
    if expansion_result["auto_approved"]:
        print(f"\n  [자동 승인된 키워드 상세]")
        rows = []
        for kw in expansion_result["auto_approved"][:15]:
            rows.append([
                kw["word"],
                kw["target_category"].split(".")[-1],
                f"{kw['combined_score']:.3f}",
                f"{kw['specificity']:.2f}",
                f"{kw['tfidf_score']:.3f}",
                f"{kw['pmi_score']:.2f}",
            ])
        print_table(
            ["키워드", "카테고리", "종합점수", "특이도", "TF-IDF", "PMI"],
            rows,
            [16, 18, 10, 8, 10, 8],
        )

    # 전문가 검토 대상 키워드
    if expansion_result["sent_to_review"]:
        print(f"\n  [전문가 검토 대기 키워드 (상위 10건)]")
        rows = []
        for kw in expansion_result["sent_to_review"][:10]:
            rows.append([
                kw["word"],
                kw["target_category"].split(".")[-1],
                f"{kw['combined_score']:.3f}",
                f"{kw['specificity']:.2f}",
                "PENDING",
            ])
        print_table(
            ["키워드", "카테고리", "종합점수", "특이도", "상태"],
            rows,
            [16, 18, 10, 8, 10],
        )

    # ─────────────────────────────────────────────
    # Step 5: 전문가 검토 시뮬레이션
    # ─────────────────────────────────────────────
    print_section("Step 5: 전문가 검토 시뮬레이션")

    pending = manager.review_queue.get_pending()
    print(f"  검토 대기 큐: {len(pending)}건")

    # 상위 5건 자동 승인 시뮬레이션
    approved_count = 0
    rejected_count = 0
    for candidate in pending[:5]:
        # 특이도가 0.4 이상이면 승인, 미만이면 거부 (시뮬레이션)
        if candidate.get("specificity", 0) >= 0.4:
            manager.review_queue.approve(
                word=candidate["word"],
                reviewer="김전문가(구조팀)",
                keyword_type="secondary",
                comment="도메인 적합성 확인"
            )
            approved_count += 1
            print(f"  ✓ 승인: '{candidate['word']}' → {candidate['target_category']}")
        else:
            manager.review_queue.reject(
                word=candidate["word"],
                reviewer="김전문가(구조팀)",
                comment="범용적 단어로 판단"
            )
            rejected_count += 1
            print(f"  ✗ 거부: '{candidate['word']}' (사유: 범용적 단어)")

    print(f"\n  검토 결과: 승인 {approved_count}건, 거부 {rejected_count}건")

    # 승인된 키워드 사전에 반영
    apply_result = manager.apply_expert_reviews()
    print(f"  사전 반영: {apply_result['applied']}건")

    # ─────────────────────────────────────────────
    # Step 6: 확장된 사전 통계
    # ─────────────────────────────────────────────
    print_section("Step 6: 확장된 키워드 사전 통계")

    stats = manager.get_dictionary_stats()

    print(f"  사전 버전: {stats['version']}")
    print(f"  총 카테고리: {stats['total_categories']}개")
    print(f"  총 키워드: {stats['total_keywords']}개")
    print(f"\n  키워드 유형별 분포:")
    for kw_type, count in stats["per_type"].items():
        bar = "█" * min(count, 50)
        print(f"    {kw_type:20s} │ {bar} ({count}개)")

    print(f"\n  키워드 출처별 분포:")
    for source, count in stats["per_source"].items():
        print(f"    {source:20s} │ {count}개")

    review_stats = stats["review_queue"]
    print(f"\n  전문가 검토 큐 통계:")
    print(f"    총 제출: {review_stats['total_submitted']}건")
    print(f"    대기 중: {review_stats['pending']}건")
    print(f"    승인: {review_stats['approved']}건")
    print(f"    거부: {review_stats['rejected']}건")
    print(f"    승인율: {review_stats['approval_rate']*100:.0f}%")

    # ─────────────────────────────────────────────
    # Step 7: 확장된 사전으로 문서 분류 테스트
    # ─────────────────────────────────────────────
    print_section("Step 7: 확장된 사전으로 문서 분류 테스트")

    classifier = KeywordBasedClassifier(manager)

    test_cases = [
        {
            "filename": "강남타워_3층_구조평면도_배근상세_rev03.pdf",
            "text": "3층 구조평면도 배근상세입니다. 슬래브 두께 250mm, 상부근 HD16 간격200, "
                    "하부근 HD13 간격200. 보 B1 크기 400x700 주근 8본 HD25 스터럽 HD10 간격150. "
                    "기둥 C1 크기 600x600 주근 12본 HD29. 철근 이음길이 40d 이상.",
            "expected": "DESIGN.STRUCT_DWG",
        },
        {
            "filename": "안전관리계획서_2026년_1분기.pdf",
            "text": "안전관리계획서입니다. 안전보건 조직도와 안전교육 계획을 포함합니다. "
                    "위험작업 안전대책, 보호구 지급기준, 안전점검 체크리스트를 수립하였습니다. "
                    "비상시 연락체계 및 안전수칙 게시 계획.",
            "expected": "SAFETY.SAFETY_PLAN",
        },
        {
            "filename": "콘크리트_압축강도_시험성적서_20260310.pdf",
            "text": "콘크리트 압축강도 시험성적서. 공시체 150x150mm 3본. "
                    "재령 28일 압축강도 평균 30.5MPa. 설계기준강도 27MPa 대비 합격. "
                    "슬럼프 155mm 공기량 4.2%. 배합번호 27-24-15. 양생 표준양생.",
            "expected": "QUALITY.TEST_REPORT",
        },
        {
            "filename": "제5차_기성검사조서.pdf",
            "text": "기성검사조서. 공사명 강남타워 신축공사. 기성기간 2026년 2월. "
                    "금차 기성금액 85억원, 누적 기성율 34%. 출래율 6.8%. "
                    "기성내역 첨부. 기성금 청구서.",
            "expected": "CONTRACT.PAYMENT_CERT",
        },
        {
            "filename": "제42차_공정회의_회의록.pdf",
            "text": "공정회의 회의록. 참석자 발주처 김부장, 감리단 이과장, 시공사 박소장. "
                    "안건: 공정현황 보고, 설계변경 협의, 자재반입 일정. "
                    "결정사항: 외벽 자재 변경안 승인. 후속조치 담당 배정.",
            "expected": "PM.MEETING_MINUTES",
        },
    ]

    print(f"  테스트 문서 {len(test_cases)}건에 대한 분류 결과:\n")

    correct = 0
    for i, tc in enumerate(test_cases, 1):
        result = classifier.classify(tc["filename"], tc["text"])
        is_correct = result["category"] == tc["expected"]
        correct += int(is_correct)

        status = "✓ 정확" if is_correct else "✗ 오분류"
        print(f"  ───── 테스트 #{i} {status} ─────")
        print(f"  파일명:     {tc['filename']}")
        print(f"  정답:       {tc['expected']}")
        print(f"  분류결과:   {result['category']}")
        print(f"  신뢰도:     {result['confidence']:.4f}")
        print(f"  점수:       {result['score']}")

        # 매칭된 키워드 출력
        kw_display = []
        for kw_type, word in result["matched_keywords"][:8]:
            kw_display.append(f"{word}({kw_type[:3]})")
        print(f"  매칭키워드: {', '.join(kw_display)}")

        # 상위 점수
        top_scores = list(result["all_scores"].items())[:3]
        scores_display = " | ".join(f"{cat.split('.')[-1]}={s}" for cat, s in top_scores)
        print(f"  상위점수:   {scores_display}")
        print()

    accuracy = correct / len(test_cases) * 100
    print(f"  {'─' * 50}")
    print(f"  분류 정확도: {correct}/{len(test_cases)} ({accuracy:.0f}%)")

    # ─────────────────────────────────────────────
    # Step 8: 사전 저장
    # ─────────────────────────────────────────────
    print_section("Step 8: 확장된 사전 저장")

    manager.save_dictionary("./data/keyword_dictionary_expanded.json")
    print(f"  ✓ 사전 저장 완료: ./data/keyword_dictionary_expanded.json")

    # ES 동의어 내보내기
    es_synonyms = manager.export_for_elasticsearch()
    with open("./data/elasticsearch_synonyms.json", "w", encoding="utf-8") as f:
        json.dump(es_synonyms, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Elasticsearch 동의어 사전 저장: ./data/elasticsearch_synonyms.json")

    # ─────────────────────────────────────────────
    # 완료
    # ─────────────────────────────────────────────
    print_section("파이프라인 완료", "═")
    print(f"""
  요약:
  ├── 초기 사전: {init_stats['total_keywords']}개 키워드
  ├── 자동 확장: +{len(expansion_result['auto_approved'])}개 (자동승인)
  ├── 전문가 승인: +{apply_result['applied']}개
  ├── 최종 사전: {stats['total_keywords']}개 키워드
  └── 분류 정확도: {accuracy:.0f}% ({correct}/{len(test_cases)}건)

  다음 확장 사이클은 {EXPANSION_CONFIG['expansion_cycle_days']}일 후 자동 실행됩니다.
  전문가 검토 대기: {review_stats['pending']}건
    """)


if __name__ == "__main__":
    main()
