"""
키워드 사전 관리자 (Keyword Dictionary Manager)
================================================

키워드 사전의 전체 생명주기를 관리합니다:
1. 초기 사전 로드 (사전학습된 키워드)
2. 키워드 후보 추출 (자동 확장)
3. 전문가 검토 큐 관리
4. 사전 업데이트 및 버전 관리
5. 분류기와의 연동
"""

import json
import copy
import logging
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from typing import Optional

from configs.taxonomy_config import (
    INITIAL_KEYWORD_DICTIONARY,
    DEFAULT_WEIGHTS,
    EXPANSION_CONFIG,
    TAXONOMY,
)
from keyword_extractor import CombinedKeywordExtractor, KoreanTokenizer

logger = logging.getLogger(__name__)


# =====================================================
# 1. 키워드 사전 데이터 구조
# =====================================================

class KeywordEntry:
    """단일 키워드의 메타데이터"""

    def __init__(
        self,
        word: str,
        category: str,
        keyword_type: str = "primary",  # primary, secondary, negative, auto_expanded
        weight: float = 1.0,
        source: str = "manual",  # manual, auto_tfidf, auto_pmi, auto_combined
        added_at: str = None,
        added_by: str = None,
        confidence: float = 1.0,
        status: str = "active",  # active, pending_review, rejected, deprecated
        stats: dict = None,
    ):
        self.word = word
        self.category = category
        self.keyword_type = keyword_type
        self.weight = weight
        self.source = source
        self.added_at = added_at or datetime.now().isoformat()
        self.added_by = added_by or "system"
        self.confidence = confidence
        self.status = status
        self.stats = stats or {}  # tfidf_score, pmi_score, specificity 등

    def to_dict(self) -> dict:
        return {
            "word": self.word,
            "category": self.category,
            "keyword_type": self.keyword_type,
            "weight": self.weight,
            "source": self.source,
            "added_at": self.added_at,
            "added_by": self.added_by,
            "confidence": self.confidence,
            "status": self.status,
            "stats": self.stats,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "KeywordEntry":
        return cls(**data)


# =====================================================
# 2. 전문가 검토 큐
# =====================================================

class ExpertReviewQueue:
    """
    자동 추출된 키워드 후보를 전문가가 검토할 수 있는 큐입니다.

    워크플로우:
    1. 자동 추출기가 후보를 큐에 추가
    2. 전문가가 큐를 조회하고 승인/거부/수정
    3. 승인된 키워드가 사전에 자동 추가

    실제 운영에서는 웹 UI로 구현하거나
    Slack/Teams 연동으로 알림을 보내는 것이 좋습니다.
    """

    def __init__(self):
        self.queue: list[dict] = []
        self.reviewed: list[dict] = []

    def add_candidate(self, candidate: dict):
        """검토 대기 큐에 후보 추가"""
        candidate["submitted_at"] = datetime.now().isoformat()
        candidate["review_status"] = "pending"
        candidate["reviewer"] = None
        candidate["review_comment"] = None
        self.queue.append(candidate)

    def get_pending(self, category: Optional[str] = None) -> list[dict]:
        """검토 대기 중인 후보 조회"""
        pending = [c for c in self.queue if c["review_status"] == "pending"]
        if category:
            pending = [c for c in pending if c["target_category"] == category]
        return sorted(pending, key=lambda x: x["combined_score"], reverse=True)

    def approve(self, word: str, reviewer: str, keyword_type: str = "auto_expanded",
                comment: str = ""):
        """키워드 후보 승인"""
        for candidate in self.queue:
            if candidate["word"] == word and candidate["review_status"] == "pending":
                candidate["review_status"] = "approved"
                candidate["reviewer"] = reviewer
                candidate["review_comment"] = comment
                candidate["keyword_type"] = keyword_type
                candidate["reviewed_at"] = datetime.now().isoformat()
                self.reviewed.append(candidate)
                logger.info(f"키워드 승인: '{word}' → {candidate['target_category']} "
                            f"(검토자: {reviewer})")
                return True
        return False

    def reject(self, word: str, reviewer: str, comment: str = ""):
        """키워드 후보 거부"""
        for candidate in self.queue:
            if candidate["word"] == word and candidate["review_status"] == "pending":
                candidate["review_status"] = "rejected"
                candidate["reviewer"] = reviewer
                candidate["review_comment"] = comment
                candidate["reviewed_at"] = datetime.now().isoformat()
                self.reviewed.append(candidate)
                logger.info(f"키워드 거부: '{word}' (검토자: {reviewer}, 사유: {comment})")
                return True
        return False

    def get_approved(self) -> list[dict]:
        """승인된 키워드 목록"""
        return [c for c in self.reviewed if c["review_status"] == "approved"]

    def get_statistics(self) -> dict:
        """검토 통계"""
        total = len(self.queue)
        pending = sum(1 for c in self.queue if c["review_status"] == "pending")
        approved = sum(1 for c in self.reviewed if c["review_status"] == "approved")
        rejected = sum(1 for c in self.reviewed if c["review_status"] == "rejected")
        return {
            "total_submitted": total,
            "pending": pending,
            "approved": approved,
            "rejected": rejected,
            "approval_rate": round(approved / (approved + rejected), 2) if (approved + rejected) > 0 else 0,
        }


# =====================================================
# 3. 키워드 사전 관리자 (핵심 클래스)
# =====================================================

class KeywordDictionaryManager:
    """
    키워드 사전의 전체 생명주기를 관리하는 메인 클래스입니다.

    주요 기능:
    - 초기 사전 로드 (사전학습 키워드)
    - 자동 키워드 확장 실행
    - 전문가 검토 프로세스 관리
    - 사전 버전 관리 및 저장/로드
    - 분류기에 키워드 제공
    """

    def __init__(self, storage_dir: str = "./data"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        # 키워드 사전: {category: {word: KeywordEntry}}
        self.dictionary: dict[str, dict[str, KeywordEntry]] = defaultdict(dict)

        # 도구들
        self.tokenizer = KoreanTokenizer()
        self.extractor = CombinedKeywordExtractor(self.tokenizer)
        self.review_queue = ExpertReviewQueue()

        # 메타데이터
        self.version = "1.0.0"
        self.last_expansion_date = None
        self.expansion_history: list[dict] = []

    def load_initial_dictionary(self):
        """
        초기 키워드 사전을 로드합니다 (사전학습 데이터).

        이 메서드가 가장 먼저 호출되어야 합니다.
        도메인 전문가가 정의한 키워드를 시스템에 등록합니다.
        """
        logger.info("초기 키워드 사전 로드 시작...")

        total_keywords = 0
        for category, config in INITIAL_KEYWORD_DICTIONARY.items():
            for kw_type in ["primary", "secondary", "negative"]:
                for word in config.get(kw_type, []):
                    entry = KeywordEntry(
                        word=word,
                        category=category,
                        keyword_type=kw_type,
                        weight=DEFAULT_WEIGHTS.get(kw_type, 1.0),
                        source="manual_initial",
                        added_by="domain_expert",
                        confidence=1.0,
                        status="active",
                    )
                    self.dictionary[category][word] = entry
                    total_keywords += 1

        logger.info(f"초기 사전 로드 완료: {len(self.dictionary)}개 카테고리, "
                     f"총 {total_keywords}개 키워드")

        return {
            "categories": len(self.dictionary),
            "total_keywords": total_keywords,
            "breakdown": {
                cat: len(entries) for cat, entries in self.dictionary.items()
            }
        }

    def train_extractor(self, verified_documents: list[dict]):
        """
        인간 검증 완료 문서 데이터로 키워드 추출 모델을 학습합니다.

        Parameters
        ----------
        verified_documents : list[dict]
            인간 검증 완료된 문서 리스트.
            각 문서: {doc_id, extracted_text, human_verified_category, ...}
        """
        logger.info(f"키워드 추출 모델 학습 시작: {len(verified_documents)}건")
        self.extractor.fit(verified_documents)
        logger.info("학습 완료")

    def run_expansion_cycle(self, max_candidates_per_category: int = 20) -> dict:
        """
        키워드 자동 확장 사이클을 실행합니다.

        이 메서드가 "자동 확장 루프"의 핵심입니다.

        실행 순서:
        1. 각 카테고리별로 기존 키워드 수집
        2. CombinedKeywordExtractor로 새 후보 추출
        3. 고신뢰 후보 → 자동 승인
        4. 중신뢰 후보 → 전문가 검토 큐에 추가
        5. 저신뢰 후보 → 무시

        Returns
        -------
        dict
            확장 결과 통계
        """
        logger.info("=" * 60)
        logger.info("키워드 자동 확장 사이클 시작")
        logger.info("=" * 60)

        results = {
            "cycle_timestamp": datetime.now().isoformat(),
            "auto_approved": [],
            "sent_to_review": [],
            "low_priority_skipped": [],
            "per_category": {},
        }

        config = EXPANSION_CONFIG

        for category in self.dictionary.keys():
            # 기존 키워드 수집
            existing_keywords = list(self.dictionary[category].keys())

            # 새 후보 추출
            candidates = self.extractor.extract_keyword_candidates(
                category=category,
                existing_keywords=existing_keywords,
                top_n=max_candidates_per_category,
            )

            cat_result = {"auto_approved": 0, "sent_to_review": 0, "skipped": 0}

            for candidate in candidates:
                if candidate["recommendation"] == "AUTO_APPROVE":
                    # 자동 승인: 바로 사전에 추가
                    entry = KeywordEntry(
                        word=candidate["word"],
                        category=category,
                        keyword_type="auto_expanded",
                        weight=DEFAULT_WEIGHTS["auto_expanded"],
                        source="auto_combined",
                        confidence=candidate["combined_score"],
                        status="active",
                        stats={
                            "tfidf_score": candidate["tfidf_score"],
                            "pmi_score": candidate["pmi_score"],
                            "specificity": candidate["specificity"],
                        }
                    )
                    self.dictionary[category][candidate["word"]] = entry
                    results["auto_approved"].append(candidate)
                    cat_result["auto_approved"] += 1

                elif candidate["recommendation"] == "EXPERT_REVIEW":
                    # 전문가 검토 큐에 추가
                    self.review_queue.add_candidate(candidate)
                    results["sent_to_review"].append(candidate)
                    cat_result["sent_to_review"] += 1

                else:
                    results["low_priority_skipped"].append(candidate)
                    cat_result["skipped"] += 1

            results["per_category"][category] = cat_result

        # 메타데이터 업데이트
        self.last_expansion_date = datetime.now().isoformat()
        self.expansion_history.append({
            "timestamp": self.last_expansion_date,
            "auto_approved_count": len(results["auto_approved"]),
            "review_count": len(results["sent_to_review"]),
            "skipped_count": len(results["low_priority_skipped"]),
        })

        logger.info(f"\n확장 결과:")
        logger.info(f"  - 자동 승인: {len(results['auto_approved'])}건")
        logger.info(f"  - 전문가 검토: {len(results['sent_to_review'])}건")
        logger.info(f"  - 건너뜀: {len(results['low_priority_skipped'])}건")

        return results

    def apply_expert_reviews(self) -> dict:
        """
        전문가가 승인한 키워드를 사전에 반영합니다.

        Returns
        -------
        dict
            반영 결과 통계
        """
        approved = self.review_queue.get_approved()
        applied_count = 0

        for candidate in approved:
            word = candidate["word"]
            category = candidate["target_category"]

            # 이미 사전에 있으면 건너뜀
            if word in self.dictionary[category]:
                continue

            entry = KeywordEntry(
                word=word,
                category=category,
                keyword_type=candidate.get("keyword_type", "auto_expanded"),
                weight=DEFAULT_WEIGHTS["auto_expanded"] * 1.2,  # 전문가 승인 → 가중치 약간 높게
                source="expert_approved",
                added_by=candidate.get("reviewer", "expert"),
                confidence=candidate.get("combined_score", 0.5),
                status="active",
                stats={
                    "tfidf_score": candidate.get("tfidf_score", 0),
                    "pmi_score": candidate.get("pmi_score", 0),
                    "specificity": candidate.get("specificity", 0),
                },
            )
            self.dictionary[category][word] = entry
            applied_count += 1

        logger.info(f"전문가 승인 키워드 {applied_count}건 사전에 반영 완료")
        return {"applied": applied_count, "total_approved": len(approved)}

    def get_keywords_for_classification(self, category: str) -> dict:
        """
        분류기가 사용할 키워드 세트를 반환합니다.

        Returns
        -------
        dict
            {
                "primary": [{"word": str, "weight": float}, ...],
                "secondary": [...],
                "negative": [...],
                "auto_expanded": [...],
            }
        """
        result = defaultdict(list)

        for word, entry in self.dictionary.get(category, {}).items():
            if entry.status != "active":
                continue
            result[entry.keyword_type].append({
                "word": entry.word,
                "weight": entry.weight,
            })

        return dict(result)

    def get_dictionary_stats(self) -> dict:
        """사전 전체 통계를 반환합니다."""
        stats = {
            "version": self.version,
            "last_expansion": self.last_expansion_date,
            "total_categories": len(self.dictionary),
            "total_keywords": sum(len(v) for v in self.dictionary.values()),
            "per_category": {},
            "per_type": defaultdict(int),
            "per_source": defaultdict(int),
        }

        for category, entries in self.dictionary.items():
            cat_stats = defaultdict(int)
            for entry in entries.values():
                cat_stats[entry.keyword_type] += 1
                stats["per_type"][entry.keyword_type] += 1
                stats["per_source"][entry.source] += 1
            stats["per_category"][category] = dict(cat_stats)

        stats["per_type"] = dict(stats["per_type"])
        stats["per_source"] = dict(stats["per_source"])
        stats["review_queue"] = self.review_queue.get_statistics()

        return stats

    def save_dictionary(self, filepath: Optional[str] = None):
        """사전을 JSON 파일로 저장합니다."""
        filepath = filepath or str(self.storage_dir / "keyword_dictionary.json")

        data = {
            "version": self.version,
            "saved_at": datetime.now().isoformat(),
            "last_expansion": self.last_expansion_date,
            "dictionary": {
                category: {
                    word: entry.to_dict()
                    for word, entry in entries.items()
                }
                for category, entries in self.dictionary.items()
            },
            "expansion_history": self.expansion_history,
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"사전 저장 완료: {filepath}")

    def load_dictionary(self, filepath: Optional[str] = None):
        """저장된 사전을 로드합니다."""
        filepath = filepath or str(self.storage_dir / "keyword_dictionary.json")

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.version = data.get("version", "1.0.0")
        self.last_expansion_date = data.get("last_expansion")
        self.expansion_history = data.get("expansion_history", [])

        self.dictionary = defaultdict(dict)
        for category, entries in data.get("dictionary", {}).items():
            for word, entry_data in entries.items():
                self.dictionary[category][word] = KeywordEntry.from_dict(entry_data)

        logger.info(f"사전 로드 완료: v{self.version}, "
                     f"{sum(len(v) for v in self.dictionary.values())}개 키워드")

    def export_for_elasticsearch(self) -> dict:
        """
        Elasticsearch 동의어 사전 형태로 내보냅니다.

        Elasticsearch의 synonym_graph 필터에서 사용할 수 있는 형태로 변환합니다.
        """
        synonyms = []

        # 같은 카테고리의 primary 키워드끼리 동의어로 묶기
        for category, entries in self.dictionary.items():
            primary_words = [
                entry.word for entry in entries.values()
                if entry.keyword_type == "primary" and entry.status == "active"
            ]
            if len(primary_words) >= 2:
                synonyms.append(", ".join(primary_words))

        return {
            "type": "synonym_graph",
            "synonyms": synonyms,
        }
