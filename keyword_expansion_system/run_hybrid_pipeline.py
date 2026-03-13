"""
키워드 + ML Hybrid 문서 분류 파이프라인
========================================

3단계 Hybrid 분류 아키텍처:
  Stage A: 파일 메타 + 정규식 (고신뢰 즉시분류)  → 0.001초/건
  Stage B: 키워드 가중 스코어링               → 0.005초/건
  Stage C: ML(sklearn) 검증 + 앙상블           → 0.02초/건

분류 흐름:
  Stage A 신뢰도 ≥ 0.95  → 즉시 확정 (전체 30~40%)
  Stage B 신뢰도 ≥ 0.85  → 키워드 확정 (전체 40~50%)
  나머지                   → Stage C ML 검증 (전체 10~20%)
    ML + 키워드 일치 → 확정
    ML + 키워드 불일치 → 전문가 검토 큐

실행: cd keyword_expansion_system && python run_hybrid_pipeline.py
"""

import sys
import time
import json
import random
import logging
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).parent))

from configs.taxonomy_config import (
    INITIAL_KEYWORD_DICTIONARY,
    DEFAULT_WEIGHTS,
    REGEX_PATTERNS,
    KCS_KDS_CODE_MAP,
    CONSTRUCTION_SYNONYMS,
    TAXONOMY,
)
from run_keyword_only_pipeline import (
    SimpleKoreanTokenizer,
    RegexBooster,
    KeywordOnlyClassifier,
    KeywordFrequencyExpander,
)
from ml_models.sklearn_classifier import SklearnDocClassifier
from data.sample_training_data import generate_sample_documents

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# =====================================================
# 1. Hybrid 분류기 (키워드 + ML 통합)
# =====================================================

class HybridClassifier:
    """
    키워드 기반 분류와 ML 분류를 단계적으로 결합하는 Hybrid 분류기.

    아키텍처:
    ┌──────────────────────────────────────────────────┐
    │  Stage A: 파일 메타 + 정규식 (고신뢰 즉시분류)      │
    │  ├── 파일 확장자(.dwg → 도면)                      │
    │  ├── 파일명 패턴(NCR-*, *기성검사*)                 │
    │  └── 신뢰도 ≥ 0.95 → 즉시 확정                    │
    ├──────────────────────────────────────────────────┤
    │  Stage B: 키워드 가중 스코어링                      │
    │  ├── Primary/Secondary/Negative 키워드 매칭         │
    │  ├── 동의어 확장 + 정규식 부스터                    │
    │  └── 신뢰도 ≥ 0.85 → 키워드 확정                  │
    ├──────────────────────────────────────────────────┤
    │  Stage C: ML 검증 (sklearn TF-IDF + SVM)           │
    │  ├── ML 예측 결과와 키워드 결과 비교                 │
    │  ├── 일치 → 확정                                   │
    │  └── 불일치 → 앙상블 투표 or 전문가 검토 큐          │
    └──────────────────────────────────────────────────┘
    """

    # 신뢰도 임계값
    STAGE_A_THRESHOLD = 0.95   # 정규식/파일명 즉시분류
    STAGE_B_THRESHOLD = 0.85   # 키워드 분류 확정
    ML_CONFIDENCE_MIN = 0.60   # ML 최소 신뢰도
    ENSEMBLE_AGREEMENT = 0.70  # 앙상블 합의 임계값

    def __init__(self, ml_classifier: SklearnDocClassifier = None):
        self.keyword_clf = KeywordOnlyClassifier()
        self.ml_clf = ml_classifier
        self.stats = defaultdict(int)

    @property
    def ml_available(self) -> bool:
        return self.ml_clf is not None and self.ml_clf.is_trained

    def classify(self, filename: str, text: str) -> dict:
        """
        Hybrid 분류 실행.

        Returns
        -------
        dict:
            category: 최종 분류 카테고리
            confidence: 최종 신뢰도 (0~1)
            stage: 분류가 확정된 단계 (A/B/C/EXPERT_REVIEW)
            keyword_result: 키워드 분류 상세
            ml_result: ML 분류 상세 (Stage C 진입 시)
            decision_reason: 분류 결정 근거 설명
        """
        result = {
            "filename": filename,
            "stage": None,
            "category": None,
            "confidence": 0.0,
            "keyword_result": None,
            "ml_result": None,
            "decision_reason": "",
            "processing_time_ms": 0,
        }

        start = time.perf_counter()

        # ── Stage A: 파일 메타 + 정규식 (즉시분류) ──
        stage_a = self._stage_a_meta_regex(filename, text)
        if stage_a and stage_a["confidence"] >= self.STAGE_A_THRESHOLD:
            result.update({
                "stage": "A",
                "category": stage_a["category"],
                "confidence": stage_a["confidence"],
                "keyword_result": stage_a,
                "decision_reason": f"Stage A 확정: 파일메타+정규식 (신뢰도 {stage_a['confidence']:.2f} ≥ {self.STAGE_A_THRESHOLD})",
            })
            self.stats["stage_a"] += 1
            result["processing_time_ms"] = round((time.perf_counter() - start) * 1000, 2)
            return result

        # ── Stage B: 키워드 가중 스코어링 ──
        kw_result = self.keyword_clf.classify(filename, text)
        result["keyword_result"] = kw_result

        if kw_result["confidence"] >= self.STAGE_B_THRESHOLD:
            result.update({
                "stage": "B",
                "category": kw_result["category"],
                "confidence": kw_result["confidence"],
                "decision_reason": f"Stage B 확정: 키워드 스코어링 (신뢰도 {kw_result['confidence']:.2f} ≥ {self.STAGE_B_THRESHOLD})",
            })
            self.stats["stage_b"] += 1
            result["processing_time_ms"] = round((time.perf_counter() - start) * 1000, 2)
            return result

        # ── Stage C: ML 검증 ──
        if self.ml_available:
            ml_result = self.ml_clf.predict(text)
            result["ml_result"] = ml_result

            # 키워드 + ML 일치 → 확정
            if kw_result["category"] == ml_result["category"]:
                # 두 방법 동의 → 신뢰도 부스트
                combined_conf = min(
                    0.5 * kw_result["confidence"] + 0.5 * ml_result["confidence"] + 0.1,
                    1.0,
                )
                result.update({
                    "stage": "C_AGREED",
                    "category": kw_result["category"],
                    "confidence": round(combined_conf, 4),
                    "decision_reason": f"Stage C 합의: 키워드({kw_result['confidence']:.2f}) + ML({ml_result['confidence']:.2f}) 동일 → 확정",
                })
                self.stats["stage_c_agreed"] += 1

            elif ml_result["confidence"] >= self.ENSEMBLE_AGREEMENT:
                # ML이 높은 신뢰도로 다른 결과 → 앙상블 투표
                ensemble_result = self._ensemble_vote(kw_result, ml_result)
                result.update({
                    "stage": "C_ENSEMBLE",
                    "category": ensemble_result["category"],
                    "confidence": ensemble_result["confidence"],
                    "decision_reason": (
                        f"Stage C 앙상블: 키워드={kw_result['category']}({kw_result['confidence']:.2f}) "
                        f"vs ML={ml_result['category']}({ml_result['confidence']:.2f}) → "
                        f"최종={ensemble_result['category']}"
                    ),
                })
                self.stats["stage_c_ensemble"] += 1

            else:
                # ML도 확신 없음 → 전문가 검토 큐
                # 그래도 가장 가능성 높은 결과 제시
                better = kw_result if kw_result["confidence"] >= ml_result["confidence"] else ml_result
                result.update({
                    "stage": "EXPERT_REVIEW",
                    "category": better["category"],
                    "confidence": round(better["confidence"] * 0.8, 4),  # 감점
                    "decision_reason": (
                        f"전문가검토: 키워드={kw_result['category']}({kw_result['confidence']:.2f}) "
                        f"ML={ml_result['category']}({ml_result['confidence']:.2f}) → 확신 부족"
                    ),
                })
                self.stats["expert_review"] += 1

        else:
            # ML 미사용 시 키워드 결과 그대로 (Stage B에서 낮은 신뢰도)
            result.update({
                "stage": "B_LOW",
                "category": kw_result["category"],
                "confidence": kw_result["confidence"],
                "decision_reason": f"Stage B (저신뢰): ML 미사용, 키워드만 (신뢰도 {kw_result['confidence']:.2f})",
            })
            self.stats["stage_b_low"] += 1

        result["processing_time_ms"] = round((time.perf_counter() - start) * 1000, 2)
        return result

    def _stage_a_meta_regex(self, filename: str, text: str) -> dict | None:
        """
        Stage A: 파일 확장자 + 강력한 정규식 패턴으로 즉시 분류.
        → 매우 높은 확신이 있는 경우에만 반환.
        """
        fn_lower = filename.lower()

        # 파일 확장자 기반 1차 필터
        ext_map = {
            ".dwg": ["DESIGN.ARCH_DWG", "DESIGN.STRUCT_DWG", "DESIGN.MEP_DWG", "DESIGN.CIVIL_DWG"],
            ".dxf": ["DESIGN.ARCH_DWG", "DESIGN.STRUCT_DWG", "DESIGN.MEP_DWG", "DESIGN.CIVIL_DWG"],
        }

        # 파일명 + 정규식 결합 매칭
        strong_patterns = [
            # (파일명 키워드, 정규식 패턴명, 카테고리, 신뢰도)
            (["ncr", "부적합", "시정조치"], "ncr_number", "QUALITY.NCR", 0.98),
            (["기성검사", "기성조서", "기성고"], "progress_rate", "CONTRACT.PAYMENT_CERT", 0.97),
            (["설계변경", "설변", "dco"], "design_change_no", "DESIGN.DESIGN_CHANGE", 0.97),
            (["시험성적", "압축강도", "시험보고"], "concrete_strength", "QUALITY.TEST_REPORT", 0.96),
        ]

        for fn_keywords, regex_name, category, conf in strong_patterns:
            fn_match = any(kw in fn_lower for kw in fn_keywords)
            regex_match = bool(REGEX_PATTERNS[regex_name].search(f"{filename} {text[:2000]}"))
            if fn_match and regex_match:
                return {"category": category, "confidence": conf, "method": "STAGE_A_REGEX"}
            if fn_match:
                return {"category": category, "confidence": conf - 0.03, "method": "STAGE_A_FILENAME"}

        return None

    def _ensemble_vote(self, kw_result: dict, ml_result: dict) -> dict:
        """
        키워드와 ML 결과가 다를 때 앙상블 투표.

        가중치:
        - 키워드: 0.4 (설명 가능성 + 도메인 지식)
        - ML: 0.6 (문맥 이해 + 일반화)
        """
        kw_weight = 0.4
        ml_weight = 0.6

        kw_score = kw_result["confidence"] * kw_weight
        ml_score = ml_result["confidence"] * ml_weight

        if ml_score > kw_score:
            return {
                "category": ml_result["category"],
                "confidence": round(ml_score + kw_score * 0.3, 4),
                "winner": "ML",
            }
        else:
            return {
                "category": kw_result["category"],
                "confidence": round(kw_score + ml_score * 0.3, 4),
                "winner": "KEYWORD",
            }

    def classify_batch(self, documents: list[dict]) -> list[dict]:
        """배치 분류 (대량 처리)"""
        results = []
        for doc in documents:
            result = self.classify(doc["filename"], doc["extracted_text"])
            result["doc_id"] = doc.get("doc_id", "")
            result["expected"] = doc.get("human_verified_category", "")
            results.append(result)
        return results

    def get_stats(self) -> dict:
        """분류 단계별 통계"""
        total = sum(self.stats.values())
        if total == 0:
            return {}
        return {
            "total": total,
            "stage_a": f"{self.stats['stage_a']} ({self.stats['stage_a']/total*100:.0f}%)",
            "stage_b": f"{self.stats['stage_b']} ({self.stats['stage_b']/total*100:.0f}%)",
            "stage_c_agreed": f"{self.stats['stage_c_agreed']} ({self.stats['stage_c_agreed']/total*100:.0f}%)",
            "stage_c_ensemble": f"{self.stats['stage_c_ensemble']} ({self.stats['stage_c_ensemble']/total*100:.0f}%)",
            "expert_review": f"{self.stats['expert_review']} ({self.stats['expert_review']/total*100:.0f}%)",
            "stage_b_low": f"{self.stats.get('stage_b_low', 0)} ({self.stats.get('stage_b_low', 0)/total*100:.0f}%)",
        }


# =====================================================
# 2. ML 학습 파이프라인
# =====================================================

class TrainingPipeline:
    """
    ML 모델 학습 + 평가 + 키워드 비교 통합 파이프라인.

    학습 흐름:
    1. 데이터 준비 (인간 검증 문서)
    2. sklearn 모델 학습 (TF-IDF + CalibratedSVC)
    3. 교차 검증 평가
    4. 키워드 전용 vs Hybrid 정확도 비교
    5. 모델 저장
    """

    def __init__(self, model_dir: str = "./ml_models/saved"):
        self.ml_clf = SklearnDocClassifier(model_dir=model_dir)
        self.keyword_clf = KeywordOnlyClassifier()

    def run_training(
        self,
        documents: list[dict],
        test_size: float = 0.2,
    ) -> dict:
        """
        전체 학습 파이프라인 실행.

        Parameters
        ----------
        documents : list[dict]
            인간 검증 문서 [{extracted_text, human_verified_category, ...}]
        test_size : float
            테스트 셋 비율

        Returns
        -------
        dict : 학습 결과 및 비교 분석
        """
        print("\n  [1/4] 데이터 분석...")
        data_stats = self._analyze_data(documents)

        print("  [2/4] ML 모델 학습 (TF-IDF + CalibratedSVC)...")
        train_result = self.ml_clf.train(documents, test_size=test_size)

        print("  [3/4] 키워드 전용 vs ML 비교 평가...")
        comparison = self._compare_keyword_vs_ml(documents)

        print("  [4/4] 모델 저장...")
        self.ml_clf.save()

        return {
            "data_stats": data_stats,
            "ml_train_result": train_result,
            "comparison": comparison,
        }

    def _analyze_data(self, documents: list[dict]) -> dict:
        """학습 데이터 기본 통계"""
        cat_counts = Counter(d["human_verified_category"] for d in documents)
        return {
            "total_documents": len(documents),
            "total_categories": len(cat_counts),
            "category_distribution": dict(cat_counts.most_common()),
            "min_per_category": min(cat_counts.values()),
            "max_per_category": max(cat_counts.values()),
            "avg_text_length": round(
                sum(len(d["extracted_text"]) for d in documents) / len(documents)
            ),
        }

    def _compare_keyword_vs_ml(self, documents: list[dict]) -> dict:
        """키워드 전용과 ML의 성능 비교"""
        kw_correct = 0
        ml_correct = 0
        both_wrong = 0
        kw_only_correct = 0
        ml_only_correct = 0
        disagreements = []

        for doc in documents:
            expected = doc["human_verified_category"]
            text = doc["extracted_text"]
            filename = doc.get("filename", "unknown.pdf")

            # 키워드 분류
            kw_result = self.keyword_clf.classify(filename, text)
            kw_cat = kw_result["category"]

            # ML 분류
            ml_result = self.ml_clf.predict(text)
            ml_cat = ml_result["category"]

            kw_ok = (kw_cat == expected)
            ml_ok = (ml_cat == expected)

            if kw_ok:
                kw_correct += 1
            if ml_ok:
                ml_correct += 1

            if kw_ok and not ml_ok:
                kw_only_correct += 1
            if ml_ok and not kw_ok:
                ml_only_correct += 1
            if not kw_ok and not ml_ok:
                both_wrong += 1

            # 불일치 기록 (디버깅용)
            if kw_cat != ml_cat:
                disagreements.append({
                    "filename": filename,
                    "expected": expected,
                    "keyword": kw_cat,
                    "ml": ml_cat,
                    "kw_conf": kw_result["confidence"],
                    "ml_conf": ml_result["confidence"],
                })

        n = len(documents)
        return {
            "keyword_accuracy": round(kw_correct / n * 100, 1),
            "ml_accuracy": round(ml_correct / n * 100, 1),
            "keyword_only_correct": kw_only_correct,
            "ml_only_correct": ml_only_correct,
            "both_wrong": both_wrong,
            "disagreements": len(disagreements),
            "disagreement_samples": disagreements[:10],
        }


# =====================================================
# 3. 메인 실행
# =====================================================

def print_section(title, char="="):
    print(f"\n{char * 70}\n  {title}\n{char * 70}\n")


def main():
    print_section("건설 문서 Hybrid 분류 시스템 (키워드 + ML)", "═")
    print("  아키텍처: Stage A(정규식) → Stage B(키워드) → Stage C(ML 검증)")
    print("  ML 모델: TF-IDF + CalibratedSVC (sklearn)")
    print()

    # ── Phase 1: 학습 데이터 준비 ──
    print_section("Phase 1: 학습 데이터 준비")

    random.seed(42)
    train_docs = generate_sample_documents(n_per_category=40)
    print(f"  학습 데이터: {len(train_docs)}건")

    cat_dist = Counter(d["human_verified_category"] for d in train_docs)
    print(f"  카테고리 수: {len(cat_dist)}개")
    for cat, count in cat_dist.most_common():
        short = cat.split(".")[-1]
        print(f"    {short:<25s} {count:>3d}건")

    # ── Phase 2: ML 모델 학습 ──
    print_section("Phase 2: ML 모델 학습")

    pipeline = TrainingPipeline()
    results = pipeline.run_training(train_docs, test_size=0.2)

    # 학습 결과 출력
    ml_res = results["ml_train_result"]
    print(f"\n  ┌─ ML 학습 결과")
    print(f"  │  Train: {ml_res['train_size']}건 / Test: {ml_res['test_size']}건")
    print(f"  │  테스트 정확도: {ml_res['accuracy'] * 100:.1f}%")
    if ml_res.get("cv_accuracy_mean"):
        print(f"  │  교차검증 정확도: {ml_res['cv_accuracy_mean'] * 100:.1f}% (±{ml_res['cv_accuracy_std'] * 100:.1f}%)")
    print(f"  │  카테고리: {len(ml_res['categories'])}개")
    print(f"  └─")

    # 키워드 vs ML 비교
    comp = results["comparison"]
    print(f"\n  ┌─ 키워드 vs ML 비교")
    print(f"  │  키워드 전용 정확도: {comp['keyword_accuracy']}%")
    print(f"  │  ML 전용 정확도:    {comp['ml_accuracy']}%")
    print(f"  │  키워드만 맞춤:     {comp['keyword_only_correct']}건")
    print(f"  │  ML만 맞춤:         {comp['ml_only_correct']}건")
    print(f"  │  둘 다 틀림:        {comp['both_wrong']}건")
    print(f"  │  불일치 건수:       {comp['disagreements']}건")
    print(f"  └─")

    # 불일치 샘플 출력
    if comp["disagreement_samples"]:
        print(f"\n  ┌─ 불일치 샘플 (키워드 ≠ ML)")
        for d in comp["disagreement_samples"][:5]:
            short_fn = d['filename'][:40]
            print(f"  │  {short_fn}")
            print(f"  │    정답={d['expected']}, KW={d['keyword']}({d['kw_conf']:.2f}), ML={d['ml']}({d['ml_conf']:.2f})")
        print(f"  └─")

    # ── Phase 3: Hybrid 분류 테스트 ──
    print_section("Phase 3: Hybrid 분류 테스트 (키워드 + ML)")

    hybrid = HybridClassifier(ml_classifier=pipeline.ml_clf)

    test_cases = [
        # Stage A 대상 (정규식 + 파일명 강매칭)
        {
            "filename": "NCR-2026-015_철근배근간격_부적합.pdf",
            "text": "부적합보고서(NCR). NCR번호: NCR-2026-015. 부적합사항: 3층 보 B3 하부 "
                    "주근 간격이 설계도면 대비 20mm 초과. 원인분석: 배근 작업 시 간격바 미설치. "
                    "시정조치: 재배근 완료 후 검측. 재발방지: 배근 전 간격바 설치 의무화.",
            "expected": "QUALITY.NCR",
        },
        {
            "filename": "제5차_기성검사조서.pdf",
            "text": "기성검사조서. 공사명: 강남타워 신축공사. 기성기간: 2026.02.01~2026.02.28. "
                    "금차 기성금액: 85억원, 누적 기성금액: 425억원, 기성율: 34.0%. 출래율 6.8%.",
            "expected": "CONTRACT.PAYMENT_CERT",
        },
        # Stage B 대상 (키워드 고신뢰)
        {
            "filename": "강남타워_3층_구조평면도_배근상세_rev03.dwg",
            "text": "3층 구조평면도 배근상세입니다. 슬래브 두께 250mm, 상부근 HD16@200, "
                    "하부근 HD13@200. 보 B1(400x700) 주근 8-HD25, 스터럽 HD10@150. "
                    "피복두께 40mm. KCS 14 20 10 적용.",
            "expected": "DESIGN.STRUCT_DWG",
        },
        {
            "filename": "A-301_3층_건축평면도.pdf",
            "text": "A동 3층 건축 평면도입니다. 사무실 면적표와 마감표 포함. 층고 3.6m, "
                    "코어 중앙배치, 피난계단 2개소. 개구부 위치는 창호도 A-501 참조. "
                    "커튼월 로이복층유리(6+12A+6) 적용.",
            "expected": "DESIGN.ARCH_DWG",
        },
        {
            "filename": "안전관리계획서_강남타워_2026.pdf",
            "text": "안전관리계획서. 산업안전보건법 제42조에 따라 유해위험방지계획서를 작성합니다. "
                    "안전보건 조직도, 안전교육 계획, 위험작업 안전대책 수립. "
                    "보호구 지급기준, 안전점검 체크리스트, 비상시 연락체계 포함.",
            "expected": "SAFETY.SAFETY_PLAN",
        },
        {
            "filename": "KCS_14_20_콘크리트공사_표준시방서.pdf",
            "text": "KCS 14 20 10 콘크리트공사 일반. 적용범위: 본 기준은 일반 콘크리트공사에 "
                    "적용한다. 시공기준: 슬럼프 허용오차 ±25mm, 공기량 4.5±1.5%. "
                    "양생기간은 평균기온 15°C 이상 시 5일 이상.",
            "expected": "SPEC.GENERAL_SPEC",
        },
        # Stage C 대상 (모호한 문서 - ML 검증 필요)
        {
            "filename": "강남타워_외벽변경_검토.pdf",
            "text": "설계변경 검토서. 외벽 마감재를 화강석에서 알루미늄 복합패널로 변경합니다. "
                    "구조적 영향: 하중 감소로 안전성 향상. 비용 영향: 약 6억원 절감. "
                    "공기 영향: 2주 단축. 변경 승인 요청.",
            "expected": "DESIGN.DESIGN_CHANGE",
        },
        {
            "filename": "제42차_공정회의_회의록_20260310.pdf",
            "text": "제42차 공정회의 회의록. 일시: 2026.03.10 14:00. "
                    "참석자: 발주처 김부장, 감리단 이과장, 시공사 박소장. "
                    "안건: 공정현황 보고, 설계변경 협의, 자재반입 일정. "
                    "결정사항: 외벽 자재 변경안 승인.",
            "expected": "PM.MEETING_MINUTES",
        },
        {
            "filename": "콘크리트_압축강도_시험성적서_20260310.pdf",
            "text": "콘크리트 압축강도 시험성적서. KS F 2405 시험규격 적용. "
                    "공시체 150x150mm 3본. 재령 28일 압축강도: 31.2MPa, 29.8MPa, 30.5MPa. "
                    "평균 30.5MPa. 설계기준강도 fck=27MPa 대비 합격. 배합번호 27-24-15.",
            "expected": "QUALITY.TEST_REPORT",
        },
        {
            "filename": "주간공정보고_2026_W11.pdf",
            "text": "주간보고(W11). 금주실적: 3층 슬래브 콘크리트 타설 완료, 4층 철근배근 진행중. "
                    "투입인원 285명, 투입장비 타워크레인 2대. 익주계획: 4층 슬래브 거푸집 설치.",
            "expected": "PM.PROGRESS_REPORT",
        },
        {
            "filename": "E-201_전기배선도_지하1층.dwg",
            "text": "지하1층 전기배선도. MCC판넬에서 각 분전반까지 전력간선 배치. "
                    "비상발전기 ATS 연결. 케이블트레이 경로 표시.",
            "expected": "DESIGN.MEP_DWG",
        },
        {
            "filename": "재해보고서_20260305_추락사고.pdf",
            "text": "재해보고서. 발생일시: 2026.03.05 09:30. 사고경위: 비계작업 중 "
                    "작업자가 안전대 미착용 상태에서 추락. 피해현황: 발목 골절(경상). "
                    "재발방지대책: TBM 강화. 고용노동부 보고 완료.",
            "expected": "SAFETY.INCIDENT",
        },
        {
            "filename": "산출내역서_토공사.xlsx",
            "text": "산출내역서(토공사). 터파기: 25,000m³ × @12,500원 = 312,500천원. "
                    "잔토처리: 18,000m³ × @15,000원 = 270,000천원. 물량산출 근거: S-101~S-105.",
            "expected": "MATERIAL_COST.BOQ",
        },
        {
            "filename": "강남타워_설계변경_DCO-005.pdf",
            "text": "설계변경 조서. 설계변경번호: DCO-005. 변경사유: 외벽 마감재 변경. "
                    "변경전 금액: 28억원, 변경후 금액: 22억원. 변경금액: -6억원. "
                    "설계변경 승인일: 2026.03.05.",
            "expected": "DESIGN.DESIGN_CHANGE",
        },
        # 어려운 경계 케이스 (ML이 도움되는 경우)
        {
            "filename": "현장_보고서_20260312.pdf",
            "text": "현장 상황 보고. 금일 3층 콘크리트 타설 중 슬럼프 값이 기준치를 초과하여 "
                    "레미콘 3대를 반품 처리하였음. 타설은 오후 재개 예정. "
                    "품질팀에서 배합 조정 요청 중.",
            "expected": "PM.PROGRESS_REPORT",
        },
    ]

    correct = 0
    total = len(test_cases)
    stage_counts = Counter()

    for i, tc in enumerate(test_cases, 1):
        result = hybrid.classify(tc["filename"], tc["text"])
        is_correct = result["category"] == tc["expected"]
        correct += int(is_correct)
        stage_counts[result["stage"]] += 1
        icon = "✓" if is_correct else "✗"

        print(f"  {icon} #{i:2d} [{result['stage']:<12s}] [{result['confidence']:.2f}] {result['category']:<30s}", end="")
        if not is_correct:
            print(f" (정답: {tc['expected']})", end="")
        print()
        print(f"        파일: {tc['filename']}")
        print(f"        근거: {result['decision_reason']}")
        if result.get("ml_result"):
            ml = result["ml_result"]
            print(f"        ML:   {ml['category']} ({ml['confidence']:.2f})")
        print()

    accuracy = correct / total * 100
    print(f"  {'═' * 60}")
    print(f"  Hybrid 분류 정확도: {correct}/{total} ({accuracy:.0f}%)")
    print(f"\n  단계별 분류 분포:")
    for stage, count in sorted(stage_counts.items()):
        print(f"    {stage:<15s}: {count}건 ({count/total*100:.0f}%)")

    # ── Phase 4: Hybrid vs 키워드 전용 비교 ──
    print_section("Phase 4: Hybrid vs 키워드 전용 비교 분석")

    kw_only_clf = KeywordOnlyClassifier()
    kw_correct = 0
    hybrid_wins = []
    kw_wins = []

    for tc in test_cases:
        # 키워드 전용
        kw_res = kw_only_clf.classify(tc["filename"], tc["text"])
        kw_ok = kw_res["category"] == tc["expected"]
        if kw_ok:
            kw_correct += 1

        # Hybrid (이미 실행됨)
        hy_res = hybrid.classify(tc["filename"], tc["text"])
        hy_ok = hy_res["category"] == tc["expected"]

        if hy_ok and not kw_ok:
            hybrid_wins.append({
                "file": tc["filename"][:40],
                "expected": tc["expected"],
                "kw": kw_res["category"],
                "hybrid": hy_res["category"],
            })
        elif kw_ok and not hy_ok:
            kw_wins.append({
                "file": tc["filename"][:40],
                "expected": tc["expected"],
                "kw": kw_res["category"],
                "hybrid": hy_res["category"],
            })

    kw_accuracy = kw_correct / total * 100

    print(f"  키워드 전용 정확도: {kw_correct}/{total} ({kw_accuracy:.0f}%)")
    print(f"  Hybrid 정확도:     {correct}/{total} ({accuracy:.0f}%)")
    print(f"  개선폭:            +{accuracy - kw_accuracy:.0f}%p")

    if hybrid_wins:
        print(f"\n  ┌─ Hybrid가 키워드보다 나은 케이스 ({len(hybrid_wins)}건)")
        for w in hybrid_wins:
            print(f"  │  {w['file']}")
            print(f"  │    정답={w['expected']}, KW={w['kw']}, Hybrid={w['hybrid']}")
        print(f"  └─")

    if kw_wins:
        print(f"\n  ┌─ 키워드가 Hybrid보다 나은 케이스 ({len(kw_wins)}건)")
        for w in kw_wins:
            print(f"  │  {w['file']}")
            print(f"  │    정답={w['expected']}, KW={w['kw']}, Hybrid={w['hybrid']}")
        print(f"  └─")

    # ── Phase 5: 운영 가이드 ──
    print_section("Phase 5: 운영 가이드", "─")

    stats = hybrid.get_stats()
    print(f"""
  ┌─────────────────────────────────────────────────────────────────┐
  │                    Hybrid 분류 시스템 운영 가이드                  │
  ├─────────────────────────────────────────────────────────────────┤
  │                                                                 │
  │  [분류 아키텍처]                                                 │
  │  Stage A (정규식+파일명) ─→ 고신뢰 즉시분류 (~0.001초)             │
  │    └ 신뢰도 ≥ 0.95 → 확정 (전체 30~40%)                         │
  │  Stage B (키워드 스코어링) ─→ 도메인 키워드 매칭 (~0.005초)        │
  │    └ 신뢰도 ≥ 0.85 → 확정 (전체 40~50%)                         │
  │  Stage C (ML 검증) ─→ TF-IDF+SVM 앙상블 (~0.02초)              │
  │    └ 키워드+ML 일치 → 확정                                      │
  │    └ 불일치 → 앙상블 투표 or 전문가 검토 큐                       │
  │                                                                 │
  │  [ML 학습 파이프라인]                                             │
  │  1. 인간 검증 문서 수집 (카테고리당 최소 50건, 권장 200건)          │
  │  2. sklearn 경량 모델 학습 (CPU, ~1분)                           │
  │     → TF-IDF (unigram+bigram) + CalibratedSVC                  │
  │  3. [선택] KoELECTRA 파인튜닝 (GPU, ~30분)                       │
  │     → transformer_trainer.py 참조                               │
  │  4. 교차 검증 + 키워드 비교 평가                                  │
  │  5. 주기적 재학습 (신규 검증 문서 100건 누적 시)                   │
  │                                                                 │
  │  [증분 학습 전략]                                                 │
  │  - 전문가 검토 큐 결과를 학습 데이터에 추가                        │
  │  - 오분류 피드백 수집 → 키워드 사전 + ML 동시 업데이트             │
  │  - SGDClassifier.partial_fit()으로 전체 재학습 없이 갱신 가능     │
  │                                                                 │
  │  [수천TB 확장 전략]                                               │
  │  - Stage A/B: 단순 문자열 → CPU 병렬 (수천 건/초)                 │
  │  - Stage C: ML 추론 배치 → GPU 또는 CPU 병렬 (수백 건/초)         │
  │  - 전체 70~80% 문서가 Stage A/B에서 처리 → ML 부하 최소화         │
  │                                                                 │
  │  [프로덕션 ML 옵션]                                               │
  │  경량: sklearn (TF-IDF+SVM) ─ CPU만, ~0.02초/건, 정확도 85~92%  │
  │  중량: KoELECTRA ─ GPU 필요, ~0.1초/건, 정확도 92~97%           │
  │  권장: 1차 sklearn → 검증 후 KoELECTRA로 업그레이드               │
  │                                                                 │
  └─────────────────────────────────────────────────────────────────┘
    """)


if __name__ == "__main__":
    main()
