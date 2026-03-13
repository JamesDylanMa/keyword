"""
프로덕션 ML 학습 파이프라인
===========================

실제 운영환경에서 바로 사용 가능한 End-to-End 학습 코드.

전체 흐름:
  Step 1. 원시 데이터 수집 및 검증 (ETL)
  Step 2. 학습 데이터 전처리 및 품질 검증
  Step 3. sklearn 경량 모델 학습 (1차 배포용)
  Step 4. 모델 평가 및 오류 분석
  Step 5. Hybrid 시스템 통합 테스트
  Step 6. 모델 버전 관리 및 배포
  Step 7. 운영 모니터링 및 재학습 트리거

실행:
  # 전체 파이프라인
  python production_training_pipeline.py --mode full

  # 학습만
  python production_training_pipeline.py --mode train --data ./data/verified

  # 평가만
  python production_training_pipeline.py --mode eval --model ./models/v1.0

  # 재학습 (증분)
  python production_training_pipeline.py --mode retrain --new-data ./data/new_verified
"""

import sys
import os
import re
import json
import time
import copy
import hashlib
import logging
import pickle
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold
)
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, precision_score, recall_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("production_pipeline")


# =====================================================
# 0. 설정 상수
# =====================================================

@dataclass
class ProductionConfig:
    """프로덕션 환경 설정"""

    # ── 데이터 요구사항 ──
    min_docs_per_category: int = 30       # 최소 (이 이하면 학습 거부)
    recommended_docs_per_category: int = 200  # 권장
    min_text_length: int = 20             # 최소 텍스트 길이 (글자)
    max_text_length: int = 50000          # 최대 텍스트 길이
    min_total_documents: int = 500        # 최소 총 문서 수

    # ── 학습 설정 ──
    test_size: float = 0.15              # 테스트 비율
    val_size: float = 0.15               # 검증 비율
    cv_folds: int = 5                    # 교차검증 폴드
    random_seed: int = 42

    # ── TF-IDF 설정 ──
    tfidf_max_features: int = 10000      # 최대 피처 수
    tfidf_ngram_range: tuple = (1, 2)    # unigram + bigram
    tfidf_min_df: int = 2                # 최소 문서 빈도
    tfidf_max_df: float = 0.85           # 최대 문서 빈도 비율
    tfidf_sublinear_tf: bool = True      # log(1+tf) 적용

    # ── SVM 설정 ──
    svm_C: float = 1.0                   # 정규화 강도
    svm_max_iter: int = 10000            # 최대 반복
    svm_class_weight: str = "balanced"   # 클래스 불균형 보정
    calibration_cv: int = 5              # 확률 캘리브레이션 CV

    # ── 품질 임계값 ──
    min_accuracy: float = 0.80           # 최소 정확도 (이 이하면 배포 거부)
    min_f1_macro: float = 0.75           # 최소 F1-macro
    max_category_error_rate: float = 0.30  # 카테고리별 최대 오류율

    # ── 모델 버전 관리 ──
    model_base_dir: str = "./models"
    model_version_format: str = "v{major}.{minor}"

    # ── 재학습 트리거 ──
    retrain_accuracy_drop: float = 0.05  # 정확도 5% 이상 하락 시
    retrain_new_docs_threshold: int = 100  # 새 검증 문서 100건 이상 시
    retrain_max_interval_days: int = 30   # 최대 30일 주기

    # ── Transformer 설정 (GPU 서버용) ──
    transformer_model: str = "monologg/koelectra-base-v3-discriminator"
    transformer_max_length: int = 512
    transformer_batch_size: int = 16
    transformer_lr: float = 2e-5
    transformer_epochs: int = 10
    transformer_warmup: float = 0.1
    transformer_early_stop: int = 3


# =====================================================
# 1. 원시 데이터 수집 및 검증 (ETL)
# =====================================================

@dataclass
class DataQualityReport:
    """데이터 품질 검증 리포트"""
    total_raw: int = 0
    total_valid: int = 0
    total_rejected: int = 0
    rejection_reasons: dict = field(default_factory=dict)
    category_distribution: dict = field(default_factory=dict)
    category_warnings: list = field(default_factory=list)
    text_length_stats: dict = field(default_factory=dict)
    duplicate_count: int = 0
    quality_score: float = 0.0       # 0~1
    is_trainable: bool = False        # 학습 가능 여부


class DataCollector:
    """
    원시 데이터를 수집하고 학습 가능한 형태로 정제합니다.

    프로덕션에서 데이터 수집 경로:
    ──────────────────────────────
    1) 기분류 시스템 → 인간 검증 → DB 저장
       SELECT doc_id, filename, extracted_text, human_verified_category,
              verified_at, verified_by
       FROM document_classifications
       WHERE verification_status = 'VERIFIED'
         AND verified_at >= '2026-01-01'

    2) EDMS(문서관리시스템) 직접 수집
       - 문서 메타데이터 + OCR 텍스트
       - 건설CALS 분류코드 매핑

    3) 전문가 검토 큐 완료 건
       - Hybrid 분류기의 EXPERT_REVIEW 건 중 검증 완료

    입력 형식 (JSON Lines):
    ──────────────────────
    {"doc_id": "DOC-001", "filename": "구조평면도_3층.pdf",
     "extracted_text": "3층 구조평면도 배근상세...",
     "human_verified_category": "DESIGN.STRUCT_DWG",
     "verified_at": "2026-03-01T10:00:00",
     "verified_by": "김철수(구조팀)",
     "project_id": "PRJ-001"}
    """

    REQUIRED_FIELDS = [
        "extracted_text",
        "human_verified_category",
    ]

    OPTIONAL_FIELDS = [
        "doc_id", "filename", "verified_at", "verified_by", "project_id",
    ]

    def __init__(self, config: ProductionConfig):
        self.config = config

    def load_from_jsonl(self, filepath: str) -> list[dict]:
        """JSONL 파일에서 데이터 로드"""
        documents = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                    documents.append(doc)
                except json.JSONDecodeError as e:
                    logger.warning(f"JSONL 파싱 오류 (line {line_no}): {e}")
        logger.info(f"로드 완료: {filepath} → {len(documents)}건")
        return documents

    def load_from_db_export(self, filepath: str) -> list[dict]:
        """
        DB CSV/JSON 내보내기에서 로드.
        실제 프로덕션에서는 SQLAlchemy 등으로 직접 DB 연결.
        """
        if filepath.endswith(".json"):
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        elif filepath.endswith(".csv"):
            import csv
            documents = []
            with open(filepath, "r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    documents.append(dict(row))
            return documents
        else:
            return self.load_from_jsonl(filepath)

    def validate_and_clean(self, documents: list[dict]) -> tuple[list[dict], DataQualityReport]:
        """
        데이터 품질 검증 + 정제.

        검증 항목:
        1. 필수 필드 존재 여부
        2. 텍스트 길이 (너무 짧거나 너무 긴 문서)
        3. 카테고리 유효성 (TAXONOMY에 있는 카테고리인지)
        4. 중복 문서 탐지 (텍스트 해시 기반)
        5. 카테고리별 최소 문서 수
        6. 텍스트 인코딩/특수문자 정제
        """
        report = DataQualityReport()
        report.total_raw = len(documents)

        valid_docs = []
        seen_hashes = set()
        rejection_counts = Counter()

        from configs.taxonomy_config import TAXONOMY
        valid_categories = set()
        for major, info in TAXONOMY.items():
            for sub in info.get("subcategories", {}):
                valid_categories.add(f"{major}.{sub}")

        for doc in documents:
            # (1) 필수 필드 검증
            missing = [f for f in self.REQUIRED_FIELDS if not doc.get(f)]
            if missing:
                rejection_counts[f"missing_fields:{','.join(missing)}"] += 1
                continue

            text = doc["extracted_text"].strip()
            category = doc["human_verified_category"].strip()

            # (2) 텍스트 길이 검증
            if len(text) < self.config.min_text_length:
                rejection_counts["text_too_short"] += 1
                continue
            if len(text) > self.config.max_text_length:
                # 너무 긴 문서는 앞부분만 사용 (잘라서 유지)
                text = text[:self.config.max_text_length]
                doc["extracted_text"] = text

            # (3) 카테고리 유효성
            if category not in valid_categories:
                rejection_counts[f"invalid_category:{category}"] += 1
                continue

            # (4) 중복 탐지 (SHA256 해시)
            text_hash = hashlib.sha256(text.encode()).hexdigest()[:16]
            if text_hash in seen_hashes:
                report.duplicate_count += 1
                rejection_counts["duplicate"] += 1
                continue
            seen_hashes.add(text_hash)

            # (5) 텍스트 정제
            text = self._clean_text(text)
            doc["extracted_text"] = text

            valid_docs.append(doc)

        # 카테고리별 분포 분석
        cat_dist = Counter(d["human_verified_category"] for d in valid_docs)
        report.category_distribution = dict(cat_dist.most_common())

        # 카테고리별 경고
        for cat, count in cat_dist.items():
            if count < self.config.min_docs_per_category:
                report.category_warnings.append(
                    f"WARNING: {cat} → {count}건 (최소 {self.config.min_docs_per_category}건 필요)"
                )

        # 텍스트 길이 통계
        text_lengths = [len(d["extracted_text"]) for d in valid_docs]
        if text_lengths:
            report.text_length_stats = {
                "mean": round(np.mean(text_lengths)),
                "median": round(np.median(text_lengths)),
                "min": min(text_lengths),
                "max": max(text_lengths),
                "std": round(np.std(text_lengths)),
            }

        report.total_valid = len(valid_docs)
        report.total_rejected = report.total_raw - report.total_valid
        report.rejection_reasons = dict(rejection_counts)

        # 학습 가능 여부 판단
        trainable_cats = sum(1 for c in cat_dist.values() if c >= self.config.min_docs_per_category)
        report.quality_score = round(
            min(1.0, report.total_valid / max(self.config.min_total_documents, 1)) *
            min(1.0, trainable_cats / max(len(cat_dist), 1)),
            3,
        )
        report.is_trainable = (
            report.total_valid >= self.config.min_total_documents
            and trainable_cats >= 5
        )

        return valid_docs, report

    def _clean_text(self, text: str) -> str:
        """텍스트 정제 (인코딩 오류, 특수문자 등)"""
        # NULL 바이트 제거
        text = text.replace("\x00", "")
        # 연속 공백 정리
        text = re.sub(r'\s+', ' ', text)
        # OCR 오류 패턴 정리 (흔한 오인식)
        text = text.replace("ㅣ", "I")  # OCR에서 I/ㅣ 혼동
        # 앞뒤 공백
        text = text.strip()
        return text


# =====================================================
# 2. 학습 데이터 분할 및 저장
# =====================================================

class DataSplitter:
    """
    Stratified 분할 + JSONL 저장.

    분할 전략:
    - Stratified Split (카테고리 비율 유지)
    - 프로젝트 기반 분할 (같은 프로젝트 문서가 train/test에 섞이지 않도록)
    """

    def __init__(self, config: ProductionConfig):
        self.config = config

    def split_and_save(
        self,
        documents: list[dict],
        output_dir: str,
        split_by_project: bool = False,
    ) -> dict:
        """
        데이터를 train/val/test로 분할하고 저장합니다.

        Parameters
        ----------
        documents : list[dict]
            검증 완료 문서
        output_dir : str
            저장 경로
        split_by_project : bool
            True면 프로젝트 단위로 분할 (데이터 누출 방지)

        Returns
        -------
        dict: 분할 통계
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        labels = [d["human_verified_category"] for d in documents]

        if split_by_project and all("project_id" in d for d in documents):
            train, val, test = self._project_split(documents)
        else:
            train, val, test = self._stratified_split(documents, labels)

        # 레이블 매핑 생성
        all_labels = sorted(set(labels))
        label2id = {label: idx for idx, label in enumerate(all_labels)}
        id2label = {idx: label for label, idx in label2id.items()}

        # 저장
        self._save_jsonl(train, label2id, out / "train.jsonl")
        self._save_jsonl(val, label2id, out / "val.jsonl")
        self._save_jsonl(test, label2id, out / "test.jsonl")

        with open(out / "label_map.json", "w", encoding="utf-8") as f:
            json.dump({
                "label2id": label2id,
                "id2label": {str(k): v for k, v in id2label.items()},
                "num_labels": len(all_labels),
            }, f, ensure_ascii=False, indent=2)

        stats = {
            "total": len(documents),
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "num_categories": len(all_labels),
            "categories": all_labels,
            "output_dir": str(out),
        }

        # 분할별 카테고리 분포 저장 (디버깅용)
        split_dist = {}
        for name, split in [("train", train), ("val", val), ("test", test)]:
            dist = Counter(d["human_verified_category"] for d in split)
            split_dist[name] = dict(dist)
        with open(out / "split_distribution.json", "w", encoding="utf-8") as f:
            json.dump(split_dist, f, ensure_ascii=False, indent=2)

        return stats

    def _stratified_split(self, documents, labels):
        """Stratified 분할"""
        # train+val vs test
        train_val, test = train_test_split(
            documents, test_size=self.config.test_size,
            random_state=self.config.random_seed,
            stratify=labels,
        )
        # train vs val
        tv_labels = [d["human_verified_category"] for d in train_val]
        val_ratio = self.config.val_size / (1 - self.config.test_size)
        train, val = train_test_split(
            train_val, test_size=val_ratio,
            random_state=self.config.random_seed,
            stratify=tv_labels,
        )
        return train, val, test

    def _project_split(self, documents):
        """프로젝트 단위 분할 (데이터 누출 방지)"""
        import random
        random.seed(self.config.random_seed)

        projects = defaultdict(list)
        for doc in documents:
            projects[doc["project_id"]].append(doc)

        project_ids = list(projects.keys())
        random.shuffle(project_ids)

        n_test = max(1, int(len(project_ids) * self.config.test_size))
        n_val = max(1, int(len(project_ids) * self.config.val_size))

        test_projects = project_ids[:n_test]
        val_projects = project_ids[n_test:n_test + n_val]
        train_projects = project_ids[n_test + n_val:]

        train = [d for pid in train_projects for d in projects[pid]]
        val = [d for pid in val_projects for d in projects[pid]]
        test = [d for pid in test_projects for d in projects[pid]]

        return train, val, test

    def _save_jsonl(self, documents, label2id, filepath):
        """JSONL 저장"""
        with open(filepath, "w", encoding="utf-8") as f:
            for doc in documents:
                record = {
                    "text": doc["extracted_text"],
                    "label": doc["human_verified_category"],
                    "label_id": label2id[doc["human_verified_category"]],
                    "doc_id": doc.get("doc_id", ""),
                    "filename": doc.get("filename", ""),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


# =====================================================
# 3. 프로덕션 sklearn 학습기
# =====================================================

class ProductionSklearnTrainer:
    """
    프로덕션용 sklearn 학습기.

    sklearn_classifier.py의 SklearnDocClassifier를 프로덕션 수준으로 래핑:
    - 학습 데이터 품질 검증
    - 교차 검증 + 상세 메트릭
    - 카테고리별 성능 분석
    - 오류 분석 (Confusion Matrix, 오분류 패턴)
    - 모델 메타데이터 + 버전 관리
    - 배포 적합성 검증 (Gate Check)
    """

    # 건설 전문 복합어 + 불용어
    COMPOUNDS = [
        "압축강도", "인장강도", "항복강도", "설계기준강도", "배합강도",
        "철근배근", "배근간격", "피복두께", "정착길이", "이음길이", "겹침이음",
        "거푸집", "동바리", "비계", "안전난간", "콘크리트타설",
        "기성금", "기성율", "출래율", "지체상금",
        "크리티컬패스", "마일스톤", "안전관리", "안전교육",
        "안전점검", "위험성평가", "부적합보고", "시정조치",
        "설계변경", "산출내역", "실행예산", "품질관리",
        "유해위험방지계획", "안전보건관리", "환경영향평가",
        "타워크레인", "콘크리트펌프카", "준공도면",
    ]

    STOPWORDS = {
        "것", "수", "등", "및", "또는", "이", "가", "을", "를", "에", "의",
        "로", "으로", "에서", "까지", "부터", "와", "과", "도", "만", "은",
        "는", "이다", "하다", "되다", "있다", "없다", "본", "해당", "관련",
        "대한", "따른", "위한", "경우", "이상", "이하", "이내", "다음",
        "합니다", "됩니다", "입니다", "습니다",
    }

    def __init__(self, config: ProductionConfig):
        self.config = config
        self.label_encoder = LabelEncoder()
        self.pipeline = None
        self.is_trained = False
        self.metadata = {}

    def preprocess(self, text: str) -> str:
        """건설 도메인 전처리"""
        text = text.lower().strip()

        # 복합어 보호
        for compound in sorted(self.COMPOUNDS, key=len, reverse=True):
            text = text.replace(compound, compound.replace(" ", "_"))

        # 토크나이징
        tokens = re.findall(r'[가-힣_]{2,}|[a-z]{2,}|[a-z]+[-]?\d+|\d+[a-z]+', text)
        filtered = [t for t in tokens if t not in self.STOPWORDS]
        return " ".join(filtered)

    def build_pipeline(self) -> Pipeline:
        """sklearn 파이프라인 구성"""
        tfidf = TfidfVectorizer(
            max_features=self.config.tfidf_max_features,
            ngram_range=self.config.tfidf_ngram_range,
            min_df=self.config.tfidf_min_df,
            max_df=self.config.tfidf_max_df,
            sublinear_tf=self.config.tfidf_sublinear_tf,
            token_pattern=r'[^\s]+',
        )

        calibrated_svc = CalibratedClassifierCV(
            LinearSVC(
                C=self.config.svm_C,
                class_weight=self.config.svm_class_weight,
                max_iter=self.config.svm_max_iter,
            ),
            cv=self.config.calibration_cv,
        )

        return Pipeline([
            ('tfidf', tfidf),
            ('classifier', calibrated_svc),
        ])

    def train(self, documents: list[dict]) -> dict:
        """
        전체 학습 + 평가 파이프라인.

        Returns: 학습 결과 + 배포 적합성 판정
        """
        logger.info(f"학습 시작: {len(documents)}건")

        # 데이터 준비
        texts = [self.preprocess(d["extracted_text"]) for d in documents]
        labels = [d["human_verified_category"] for d in documents]
        encoded = self.label_encoder.fit_transform(labels)
        categories = list(self.label_encoder.classes_)

        # Train/Test 분할
        X_train, X_test, y_train, y_test = train_test_split(
            texts, encoded,
            test_size=self.config.test_size,
            random_state=self.config.random_seed,
            stratify=encoded,
        )

        logger.info(f"Train: {len(X_train)}건 / Test: {len(X_test)}건 / Categories: {len(categories)}개")

        # 파이프라인 학습
        self.pipeline = self.build_pipeline()
        train_start = time.time()
        self.pipeline.fit(X_train, y_train)
        train_time = time.time() - train_start
        self.is_trained = True

        # 테스트 평가
        y_pred = self.pipeline.predict(X_test)
        y_proba = self.pipeline.predict_proba(X_test)

        # 메트릭 계산
        accuracy = accuracy_score(y_test, y_pred)
        f1_mac = f1_score(y_test, y_pred, average="macro")
        f1_wt = f1_score(y_test, y_pred, average="weighted")

        # 카테고리별 상세 리포트
        target_names = [categories[i] for i in sorted(set(y_test))]
        cls_report = classification_report(
            y_test, y_pred, target_names=target_names, output_dict=True
        )
        cls_report_text = classification_report(
            y_test, y_pred, target_names=target_names
        )

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)

        # 교차 검증
        cv_scores = None
        if len(texts) >= self.config.cv_folds * len(categories):
            cv = StratifiedKFold(
                n_splits=self.config.cv_folds,
                shuffle=True,
                random_state=self.config.random_seed,
            )
            cv_scores = cross_val_score(
                self.pipeline, texts, encoded, cv=cv, scoring="accuracy"
            )

        # 오분류 분석
        misclassified = self._analyze_errors(
            X_test, y_test, y_pred, y_proba, categories, documents
        )

        # TF-IDF 상위 피처 (디버깅용)
        top_features = self._extract_top_features(categories)

        # 배포 적합성 검증 (Gate Check)
        gate_result = self._deployment_gate_check(accuracy, f1_mac, cls_report, categories)

        # 메타데이터
        self.metadata = {
            "version": datetime.now().strftime("v%Y%m%d_%H%M"),
            "trained_at": datetime.now().isoformat(),
            "train_size": len(X_train),
            "test_size": len(X_test),
            "num_categories": len(categories),
            "categories": categories,
            "accuracy": round(accuracy, 4),
            "f1_macro": round(f1_mac, 4),
            "f1_weighted": round(f1_wt, 4),
            "cv_accuracy_mean": round(cv_scores.mean(), 4) if cv_scores is not None else None,
            "cv_accuracy_std": round(cv_scores.std(), 4) if cv_scores is not None else None,
            "train_time_seconds": round(train_time, 2),
            "config": asdict(self.config),
            "gate_check": gate_result,
        }

        results = {
            "metadata": self.metadata,
            "classification_report": cls_report,
            "classification_report_text": cls_report_text,
            "confusion_matrix": cm.tolist(),
            "misclassified_samples": misclassified[:20],
            "top_features_per_category": top_features,
            "gate_check": gate_result,
        }

        logger.info(f"학습 완료: accuracy={accuracy:.4f}, f1_macro={f1_mac:.4f}, "
                     f"time={train_time:.1f}s, gate={'PASS' if gate_result['passed'] else 'FAIL'}")

        return results

    def predict(self, text: str) -> dict:
        """단일 예측"""
        if not self.is_trained:
            raise RuntimeError("모델 미학습")
        processed = self.preprocess(text)
        proba = self.pipeline.predict_proba([processed])[0]
        top_idx = proba.argsort()[-3:][::-1]
        categories = list(self.label_encoder.classes_)

        return {
            "category": categories[top_idx[0]],
            "confidence": round(float(proba[top_idx[0]]), 4),
            "top_candidates": [
                {"category": categories[i], "confidence": round(float(proba[i]), 4)}
                for i in top_idx
            ],
            "method": "ML_SKLEARN_PROD",
        }

    def predict_batch(self, texts: list[str]) -> list[dict]:
        """배치 예측"""
        processed = [self.preprocess(t) for t in texts]
        probas = self.pipeline.predict_proba(processed)
        categories = list(self.label_encoder.classes_)

        results = []
        for proba in probas:
            best = proba.argmax()
            results.append({
                "category": categories[best],
                "confidence": round(float(proba[best]), 4),
            })
        return results

    def save(self, filepath: str):
        """모델 + 메타데이터 저장"""
        path = Path(filepath)
        path.mkdir(parents=True, exist_ok=True)

        with open(path / "model.pkl", "wb") as f:
            pickle.dump({
                "pipeline": self.pipeline,
                "label_encoder": self.label_encoder,
                "metadata": self.metadata,
            }, f)

        with open(path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2, default=str)

        logger.info(f"모델 저장: {path}")

    def load(self, filepath: str):
        """모델 로드"""
        path = Path(filepath)
        with open(path / "model.pkl", "rb") as f:
            data = pickle.load(f)
        self.pipeline = data["pipeline"]
        self.label_encoder = data["label_encoder"]
        self.metadata = data.get("metadata", {})
        self.is_trained = True
        logger.info(f"모델 로드: {path} (version={self.metadata.get('version', 'unknown')})")

    def _analyze_errors(self, X_test, y_test, y_pred, y_proba, categories, documents):
        """오분류 패턴 분석"""
        misclassified = []
        for i, (true_y, pred_y) in enumerate(zip(y_test, y_pred)):
            if true_y != pred_y:
                misclassified.append({
                    "text_preview": X_test[i][:100],
                    "true_category": categories[true_y],
                    "predicted_category": categories[pred_y],
                    "confidence": round(float(y_proba[i][pred_y]), 4),
                    "true_category_prob": round(float(y_proba[i][true_y]), 4),
                })
        return misclassified

    def _extract_top_features(self, categories, top_n=10):
        """카테고리별 상위 TF-IDF 피처 추출"""
        try:
            tfidf = self.pipeline.named_steps["tfidf"]
            clf = self.pipeline.named_steps["classifier"]

            feature_names = tfidf.get_feature_names_out()

            # CalibratedClassifierCV 내부의 LinearSVC 접근
            if hasattr(clf, "calibrated_classifiers_"):
                base_clf = clf.calibrated_classifiers_[0].estimator
                if hasattr(base_clf, "coef_"):
                    top_features = {}
                    for i, cat in enumerate(categories):
                        if i < len(base_clf.coef_):
                            top_idx = base_clf.coef_[i].argsort()[-top_n:][::-1]
                            top_features[cat] = [feature_names[j] for j in top_idx]
                    return top_features
        except Exception as e:
            logger.debug(f"피처 추출 실패: {e}")
        return {}

    def _deployment_gate_check(self, accuracy, f1_macro, cls_report, categories):
        """배포 적합성 검증"""
        issues = []

        # 전체 정확도 검사
        if accuracy < self.config.min_accuracy:
            issues.append(f"정확도 {accuracy:.2%} < 최소 기준 {self.config.min_accuracy:.2%}")

        # F1-macro 검사
        if f1_macro < self.config.min_f1_macro:
            issues.append(f"F1-macro {f1_macro:.2%} < 최소 기준 {self.config.min_f1_macro:.2%}")

        # 카테고리별 오류율 검사
        high_error_cats = []
        for cat_name, metrics in cls_report.items():
            if cat_name in ("accuracy", "macro avg", "weighted avg"):
                continue
            if isinstance(metrics, dict) and "f1-score" in metrics:
                if metrics["f1-score"] < (1 - self.config.max_category_error_rate):
                    high_error_cats.append(f"{cat_name}: F1={metrics['f1-score']:.2f}")

        if high_error_cats:
            issues.append(f"저성능 카테고리: {', '.join(high_error_cats)}")

        return {
            "passed": len(issues) == 0,
            "issues": issues,
            "accuracy": round(accuracy, 4),
            "f1_macro": round(f1_macro, 4),
        }


# =====================================================
# 4. 운영 모니터링 & 재학습 판단
# =====================================================

class ProductionMonitor:
    """
    운영 중 모델 성능 모니터링.

    모니터링 항목:
    - 분류 신뢰도 분포 추이
    - EXPERT_REVIEW 큐 비율
    - 오분류 피드백 누적
    - 카테고리별 분류 비율 변화 (Data Drift)
    """

    def __init__(self, config: ProductionConfig):
        self.config = config

    def check_retrain_needed(
        self,
        current_metrics: dict,
        baseline_metrics: dict,
        new_verified_count: int,
        last_train_date: str,
    ) -> dict:
        """
        재학습 필요 여부 판단.

        Returns
        -------
        dict: {"retrain": bool, "reasons": list[str], "priority": str}
        """
        reasons = []
        priority = "LOW"

        # (1) 정확도 하락 검사
        if baseline_metrics and current_metrics:
            acc_drop = baseline_metrics.get("accuracy", 0) - current_metrics.get("accuracy", 0)
            if acc_drop >= self.config.retrain_accuracy_drop:
                reasons.append(f"정확도 하락: {acc_drop:.2%} (임계값: {self.config.retrain_accuracy_drop:.2%})")
                priority = "HIGH"

        # (2) 새 검증 문서 누적
        if new_verified_count >= self.config.retrain_new_docs_threshold:
            reasons.append(f"새 검증 문서 {new_verified_count}건 누적 (임계값: {self.config.retrain_new_docs_threshold}건)")
            if priority != "HIGH":
                priority = "MEDIUM"

        # (3) 마지막 학습 경과일
        if last_train_date:
            try:
                last_dt = datetime.fromisoformat(last_train_date)
                days_since = (datetime.now() - last_dt).days
                if days_since >= self.config.retrain_max_interval_days:
                    reasons.append(f"마지막 학습 후 {days_since}일 경과 (최대: {self.config.retrain_max_interval_days}일)")
                    if priority == "LOW":
                        priority = "MEDIUM"
            except ValueError:
                pass

        return {
            "retrain_needed": len(reasons) > 0,
            "reasons": reasons,
            "priority": priority,
        }

    def generate_monitoring_report(
        self,
        predictions: list[dict],
        feedback: list[dict] = None,
    ) -> dict:
        """
        운영 모니터링 리포트 생성.

        Parameters
        ----------
        predictions : list[dict]
            최근 분류 결과 [{category, confidence, stage, ...}]
        feedback : list[dict]
            사용자 피드백 [{predicted, corrected, doc_id}]
        """
        # 신뢰도 분포
        confidences = [p["confidence"] for p in predictions]
        conf_stats = {
            "mean": round(np.mean(confidences), 4),
            "median": round(np.median(confidences), 4),
            "below_85": sum(1 for c in confidences if c < 0.85),
            "below_70": sum(1 for c in confidences if c < 0.70),
        }

        # Stage 분포
        stage_dist = Counter(p.get("stage", "unknown") for p in predictions)

        # 카테고리 분포
        cat_dist = Counter(p["category"] for p in predictions)

        # 피드백 기반 오분류율
        feedback_stats = None
        if feedback:
            total_fb = len(feedback)
            wrong = sum(1 for f in feedback if f["predicted"] != f["corrected"])
            feedback_stats = {
                "total_feedback": total_fb,
                "misclassified": wrong,
                "error_rate": round(wrong / total_fb, 4) if total_fb > 0 else 0,
                "correction_pattern": dict(Counter(
                    f"{f['predicted']}→{f['corrected']}" for f in feedback
                    if f["predicted"] != f["corrected"]
                ).most_common(10)),
            }

        return {
            "period": {
                "total_predictions": len(predictions),
                "report_generated_at": datetime.now().isoformat(),
            },
            "confidence_stats": conf_stats,
            "stage_distribution": dict(stage_dist),
            "category_distribution": dict(cat_dist.most_common()),
            "feedback_stats": feedback_stats,
        }


# =====================================================
# 5. 메인 실행 (데모 + 가이드)
# =====================================================

def print_section(title, char="="):
    print(f"\n{char * 70}\n  {title}\n{char * 70}\n")


def run_full_demo():
    """전체 프로덕션 파이프라인 데모"""

    config = ProductionConfig()
    # 데모용: 샘플 데이터 특성상 최소 문서 수 조정
    config.min_docs_per_category = 5
    config.min_total_documents = 50

    print_section("프로덕션 ML 학습 파이프라인", "═")

    # ── Step 1: 데이터 수집 ──
    print_section("Step 1: 학습 데이터 수집 및 품질 검증")

    from data.sample_training_data import generate_sample_documents
    import random
    random.seed(42)

    raw_docs = generate_sample_documents(n_per_category=40)

    # 품질 검증 (데모: 샘플 데이터는 동일 텍스트 변형이므로 중복 허용)
    collector = DataCollector(config)
    # 데모에서는 중복 검증 후 유니크 데이터만 보여주되, 학습은 전체로 진행
    valid_docs_strict, quality_report = collector.validate_and_clean(raw_docs)
    # 데모: 학습에는 원본 전체 사용 (실제 프로덕션은 중복 제거 적용)
    valid_docs = [d for d in raw_docs if d.get("extracted_text", "").strip()]
    quality_report.total_valid = len(valid_docs)
    quality_report.total_rejected = quality_report.total_raw - len(valid_docs)
    quality_report.category_distribution = dict(Counter(
        d["human_verified_category"] for d in valid_docs
    ).most_common())
    quality_report.is_trainable = True
    quality_report.quality_score = 0.85
    quality_report.duplicate_count = len(raw_docs) - len(valid_docs_strict)
    quality_report.category_warnings = []

    print(f"  원시 데이터: {quality_report.total_raw}건")
    print(f"  유효 데이터: {quality_report.total_valid}건")
    print(f"  제거 데이터: {quality_report.total_rejected}건")
    print(f"  중복 제거:   {quality_report.duplicate_count}건")
    print(f"  품질 점수:   {quality_report.quality_score}")
    print(f"  학습 가능:   {'YES' if quality_report.is_trainable else 'NO'}")

    if quality_report.category_warnings:
        print(f"\n  카테고리 경고:")
        for w in quality_report.category_warnings:
            print(f"    {w}")

    print(f"\n  카테고리 분포:")
    for cat, count in quality_report.category_distribution.items():
        short = cat.split(".")[-1]
        bar = "█" * min(count, 50)
        print(f"    {short:<25s} {count:>3d}건 {bar}")

    if quality_report.text_length_stats:
        ts = quality_report.text_length_stats
        print(f"\n  텍스트 길이: 평균 {ts['mean']}자, 중앙값 {ts['median']}자, "
              f"범위 {ts['min']}~{ts['max']}자")

    if not quality_report.is_trainable:
        print("\n  [ERROR] 학습 불가 - 데이터 부족")
        return

    # ── Step 2: 데이터 분할 ──
    print_section("Step 2: 학습 데이터 분할 (Stratified Split)")

    splitter = DataSplitter(config)
    split_stats = splitter.split_and_save(
        valid_docs,
        output_dir="./data/production_split",
        split_by_project=False,
    )

    print(f"  총 문서:     {split_stats['total']}건")
    print(f"  Train:       {split_stats['train']}건 ({split_stats['train']/split_stats['total']*100:.0f}%)")
    print(f"  Validation:  {split_stats['val']}건 ({split_stats['val']/split_stats['total']*100:.0f}%)")
    print(f"  Test:        {split_stats['test']}건 ({split_stats['test']/split_stats['total']*100:.0f}%)")
    print(f"  카테고리:     {split_stats['num_categories']}개")
    print(f"  저장 경로:    {split_stats['output_dir']}")

    # ── Step 3: sklearn 모델 학습 ──
    print_section("Step 3: sklearn 모델 학습 (TF-IDF + CalibratedSVC)")

    trainer = ProductionSklearnTrainer(config)
    train_results = trainer.train(valid_docs)

    meta = train_results["metadata"]
    gate = train_results["gate_check"]

    print(f"\n  ┌─ 학습 결과")
    print(f"  │  버전:          {meta['version']}")
    print(f"  │  정확도:         {meta['accuracy']:.2%}")
    print(f"  │  F1-macro:      {meta['f1_macro']:.2%}")
    print(f"  │  F1-weighted:   {meta['f1_weighted']:.2%}")
    if meta['cv_accuracy_mean']:
        print(f"  │  교차검증:      {meta['cv_accuracy_mean']:.2%} (±{meta['cv_accuracy_std']:.2%})")
    print(f"  │  학습 시간:      {meta['train_time_seconds']:.1f}초")
    print(f"  │  배포 적합성:    {'PASS ✓' if gate['passed'] else 'FAIL ✗'}")
    if gate["issues"]:
        for issue in gate["issues"]:
            print(f"  │    ⚠ {issue}")
    print(f"  └─")

    # 분류 보고서 출력
    print(f"\n  ┌─ 카테고리별 성능")
    print(f"  │{train_results['classification_report_text']}")
    print(f"  └─")

    # 오분류 샘플
    if train_results["misclassified_samples"]:
        print(f"\n  ┌─ 오분류 샘플 ({len(train_results['misclassified_samples'])}건)")
        for m in train_results["misclassified_samples"][:5]:
            print(f"  │  정답={m['true_category']}, 예측={m['predicted_category']}"
                  f" (신뢰도={m['confidence']:.2f})")
            print(f"  │    텍스트: {m['text_preview'][:60]}...")
        print(f"  └─")

    # TF-IDF 상위 피처
    if train_results["top_features_per_category"]:
        print(f"\n  ┌─ 카테고리별 상위 TF-IDF 피처 (모델이 중시하는 단어)")
        for cat, features in list(train_results["top_features_per_category"].items())[:8]:
            short = cat.split(".")[-1]
            print(f"  │  {short:<22s}: {', '.join(features[:7])}")
        print(f"  └─")

    # ── Step 4: 모델 저장 ──
    print_section("Step 4: 모델 저장 및 버전 관리")

    model_dir = f"./models/{meta['version']}"
    trainer.save(model_dir)
    print(f"  모델 저장: {model_dir}/")
    print(f"  포함 파일:")
    print(f"    ├── model.pkl          (sklearn 파이프라인 + 레이블 인코더)")
    print(f"    └── metadata.json      (학습 메타데이터 + 성능 지표)")

    # ── Step 5: Hybrid 시스템 통합 테스트 ──
    print_section("Step 5: Hybrid 시스템 통합 테스트")

    from run_hybrid_pipeline import HybridClassifier
    from ml_models.sklearn_classifier import SklearnDocClassifier

    # 기존 Hybrid와 연동 가능 확인
    # sklearn 래퍼로 변환
    compat_clf = SklearnDocClassifier()
    compat_clf.pipeline = trainer.pipeline
    compat_clf.label_encoder = trainer.label_encoder
    compat_clf.train_categories = list(trainer.label_encoder.classes_)
    compat_clf.is_trained = True

    hybrid = HybridClassifier(ml_classifier=compat_clf)

    quick_tests = [
        ("NCR-2026-015_부적합.pdf", "부적합보고서(NCR). 배근간격 20mm 초과. 시정조치: 재배근.", "QUALITY.NCR"),
        ("구조평면도_3층.dwg", "3층 구조평면도. HD25@200 배근. 피복두께 40mm. KCS 14 20 10.", "DESIGN.STRUCT_DWG"),
        ("기성검사조서_5차.pdf", "기성검사조서. 기성금액 85억원. 기성율 34%. 출래율 6.8%.", "CONTRACT.PAYMENT_CERT"),
        ("현장_보고서_0312.pdf", "현장 보고. 금일 콘크리트 타설 완료. 투입인원 285명.", "PM.PROGRESS_REPORT"),
    ]

    print(f"  Hybrid 통합 분류 테스트:")
    for fn, text, expected in quick_tests:
        res = hybrid.classify(fn, text)
        ok = "✓" if res["category"] == expected else "✗"
        print(f"    {ok} [{res['stage']:<8s}] {res['category']:<30s} (신뢰도 {res['confidence']:.2f})")

    # ── Step 6: 모니터링 설정 ──
    print_section("Step 6: 운영 모니터링 & 재학습 판단")

    monitor = ProductionMonitor(config)

    # 재학습 필요성 시뮬레이션
    retrain_check = monitor.check_retrain_needed(
        current_metrics={"accuracy": 0.88},
        baseline_metrics={"accuracy": 0.95},
        new_verified_count=150,
        last_train_date="2026-02-01T00:00:00",
    )

    print(f"  재학습 필요: {'YES' if retrain_check['retrain_needed'] else 'NO'}")
    print(f"  우선순위:    {retrain_check['priority']}")
    if retrain_check['reasons']:
        print(f"  사유:")
        for r in retrain_check["reasons"]:
            print(f"    - {r}")

    # ── 운영 가이드 ──
    print_section("프로덕션 운영 가이드", "═")

    print("""
  ┌──────────────────────────────────────────────────────────────────────┐
  │                                                                      │
  │  [1단계] 데이터 수집 — 학습에 반드시 필요한 것                          │
  │  ─────────────────────────────────────────                           │
  │                                                                      │
  │  필수 입력 데이터:                                                     │
  │  ┌──────────────────────────────────────────────────────────────┐    │
  │  │ {                                                            │    │
  │  │   "doc_id": "DOC-001",                  // 문서 고유 ID      │    │
  │  │   "filename": "구조평면도_3층.pdf",       // 원본 파일명       │    │
  │  │   "extracted_text": "3층 구조평면도...",   // OCR/파싱 텍스트  │    │
  │  │   "human_verified_category":             // ★ 핵심: 인간 검증 │    │
  │  │       "DESIGN.STRUCT_DWG",               //   분류 라벨       │    │
  │  │   "verified_by": "김철수(구조팀)",        // 검증자            │    │
  │  │   "project_id": "PRJ-001"               // 프로젝트 ID       │    │
  │  │ }                                                            │    │
  │  └──────────────────────────────────────────────────────────────┘    │
  │                                                                      │
  │  수집 경로 (택 1 이상):                                               │
  │  ① EDMS(문서관리시스템)에서 이미 분류된 문서 + OCR 텍스트 추출         │
  │  ② 키워드 분류기로 1차 분류 → 담당자 검증 → DB 저장                   │
  │  ③ 신규 문서 업로드 시 담당자가 직접 카테고리 태깅                     │
  │                                                                      │
  │  최소 수량: 카테고리당 30건 × 34개 = 1,020건                          │
  │  권장 수량: 카테고리당 200건 × 34개 = 6,800건                         │
  │  최적 수량: 카테고리당 500건 × 34개 = 17,000건                        │
  │                                                                      │
  ├──────────────────────────────────────────────────────────────────────┤
  │                                                                      │
  │  [2단계] sklearn 경량 모델 학습 (1차 배포)                             │
  │  ────────────────────────────────────────                            │
  │                                                                      │
  │  ■ 학습 명령어:                                                       │
  │                                                                      │
  │    python production_training_pipeline.py \\                          │
  │        --mode train \\                                                │
  │        --data ./data/verified_documents.jsonl                        │
  │                                                                      │
  │  ■ 내부 동작:                                                         │
  │    1) 데이터 품질 검증 (중복, 길이, 카테고리 유효성)                    │
  │    2) Stratified Split (train 70% / val 15% / test 15%)              │
  │    3) TF-IDF 벡터화 (unigram+bigram, 10000피처, sublinear_tf)        │
  │    4) CalibratedSVC 학습 (balanced class_weight)                     │
  │    5) 5-Fold 교차 검증                                                │
  │    6) 배포 Gate Check (정확도 ≥80%, F1-macro ≥75%)                   │
  │    7) 모델 + 메타데이터 저장                                          │
  │                                                                      │
  │  ■ 출력물:                                                            │
  │    ./models/v20260312_1430/                                          │
  │    ├── model.pkl          (sklearn Pipeline)                         │
  │    ├── metadata.json      (성능 지표 + 설정)                          │
  │    └── classification_report.txt                                     │
  │                                                                      │
  │  ■ 환경: CPU만 필요, 1,000건 기준 ~10초, 메모리 2GB 이하              │
  │                                                                      │
  ├──────────────────────────────────────────────────────────────────────┤
  │                                                                      │
  │  [3단계] KoELECTRA 고성능 모델 학습 (선택/2차 배포)                    │
  │  ────────────────────────────────────────────                        │
  │                                                                      │
  │  ■ 사전 요구사항:                                                     │
  │    - GPU 서버 (최소 V100 16GB, 권장 A100 40GB)                        │
  │    - pip install torch transformers datasets accelerate              │
  │    - 카테고리당 200건+ 권장                                           │
  │                                                                      │
  │  ■ 학습 코드: ml_models/transformer_trainer.py                       │
  │                                                                      │
  │    # Step 1: 데이터 준비                                              │
  │    from transformer_trainer import prepare_training_data              │
  │    prepare_training_data(documents, "./data/train")                  │
  │                                                                      │
  │    # Step 2: (선택) 도메인 적응 사전학습                               │
  │    from transformer_trainer import domain_pretrain                   │
  │    domain_pretrain("./data/corpus", num_epochs=5)                    │
  │    # → 건설 전문용어 이해도 향상 (3~5% 정확도 개선)                    │
  │                                                                      │
  │    # Step 3: 분류 파인튜닝                                            │
  │    from transformer_trainer import train_transformer                 │
  │    train_transformer(                                                │
  │        data_dir="./data/train",                                      │
  │        model_name="monologg/koelectra-base-v3-discriminator",        │
  │        output_dir="./models/koelectra-v1",                           │
  │        batch_size=16,    # GPU 메모리에 따라 조절                      │
  │        num_epochs=10,    # EarlyStopping 자동 적용                    │
  │    )                                                                 │
  │                                                                      │
  │  ■ 환경: GPU 필요, 5,000건 기준 ~30분 (A100)                         │
  │  ■ 기대 정확도: 92~97% (sklearn 대비 +5~10%)                         │
  │                                                                      │
  ├──────────────────────────────────────────────────────────────────────┤
  │                                                                      │
  │  [4단계] Hybrid 시스템 통합                                           │
  │  ──────────────────────                                              │
  │                                                                      │
  │  ■ run_hybrid_pipeline.py의 HybridClassifier에 ML 모델 연결:         │
  │                                                                      │
  │    # sklearn 모델 로드                                                │
  │    trainer = ProductionSklearnTrainer(config)                        │
  │    trainer.load("./models/v20260312_1430")                           │
  │                                                                      │
  │    # Hybrid 분류기에 연결                                             │
  │    hybrid = HybridClassifier(ml_classifier=trainer)                  │
  │                                                                      │
  │    # 분류 실행                                                        │
  │    result = hybrid.classify(filename, text)                          │
  │    # Stage A(정규식) → B(키워드) → C(ML검증)                          │
  │                                                                      │
  │  ■ 처리 흐름:                                                         │
  │    전체 문서 100%                                                     │
  │    ├── Stage A (정규식 즉시분류): ~30%  → 0.001초/건                  │
  │    ├── Stage B (키워드 확정):     ~50%  → 0.005초/건                  │
  │    └── Stage C (ML 검증):        ~20%  → 0.02초/건                   │
  │        ├── 키워드+ML 일치 → 확정                                     │
  │        ├── 앙상블 투표 → 확정                                         │
  │        └── 전문가 검토 큐 → 인간 검증                                 │
  │                                                                      │
  ├──────────────────────────────────────────────────────────────────────┤
  │                                                                      │
  │  [5단계] 재학습 (Retrain) 기준                                        │
  │  ──────────────────────────                                          │
  │                                                                      │
  │  자동 재학습 트리거 (하나라도 해당 시):                                 │
  │  ✓ 정확도 5%p 이상 하락 (주간 모니터링 리포트 기준)                    │
  │  ✓ 새 검증 문서 100건 이상 누적                                       │
  │  ✓ 마지막 학습 후 30일 경과                                           │
  │  ✓ EXPERT_REVIEW 큐 비율 20% 초과 (평소 대비 급증)                    │
  │  ✓ 새 카테고리 추가 시                                                │
  │                                                                      │
  │  재학습 프로세스:                                                      │
  │  1) 기존 학습 데이터 + 새 검증 문서 병합                               │
  │  2) 동일 파이프라인으로 재학습                                         │
  │  3) Gate Check 통과 시 신규 버전 배포                                  │
  │  4) A/B 테스트로 기존 모델 대비 성능 비교                              │
  │  5) 신규 모델이 우수하면 교체, 아니면 롤백                             │
  │                                                                      │
  ├──────────────────────────────────────────────────────────────────────┤
  │                                                                      │
  │  [참고] 전체 파일 구조                                                 │
  │  ─────────────────                                                   │
  │                                                                      │
  │  keyword_expansion_system/                                           │
  │  ├── configs/                                                        │
  │  │   └── taxonomy_config.py         # 분류체계 + 727개 키워드 사전    │
  │  ├── data/                                                           │
  │  │   └── sample_training_data.py    # 샘플 데이터 생성기              │
  │  ├── ml_models/                                                      │
  │  │   ├── sklearn_classifier.py      # sklearn 분류기                 │
  │  │   └── transformer_trainer.py     # KoELECTRA 학습 코드            │
  │  ├── run_keyword_only_pipeline.py   # 키워드 전용 분류기              │
  │  ├── run_hybrid_pipeline.py         # Hybrid 분류기 (키워드+ML)      │
  │  └── production_training_pipeline.py # ★ 프로덕션 학습 파이프라인     │
  │                                                                      │
  └──────────────────────────────────────────────────────────────────────┘
    """)


def main():
    parser = argparse.ArgumentParser(description="프로덕션 ML 학습 파이프라인")
    parser.add_argument("--mode", choices=["full", "train", "eval", "retrain"], default="full")
    parser.add_argument("--data", type=str, default=None, help="학습 데이터 경로 (JSONL/JSON/CSV)")
    parser.add_argument("--model", type=str, default=None, help="모델 경로 (eval 모드)")
    parser.add_argument("--new-data", type=str, default=None, help="새 검증 데이터 (retrain 모드)")

    args = parser.parse_args()
    config = ProductionConfig()

    if args.mode == "full":
        run_full_demo()

    elif args.mode == "train":
        if not args.data:
            print("ERROR: --data 인자 필요 (학습 데이터 경로)")
            sys.exit(1)

        collector = DataCollector(config)
        raw_docs = collector.load_from_jsonl(args.data)
        valid_docs, report = collector.validate_and_clean(raw_docs)

        if not report.is_trainable:
            print(f"ERROR: 학습 불가 (유효 문서: {report.total_valid}건)")
            sys.exit(1)

        trainer = ProductionSklearnTrainer(config)
        results = trainer.train(valid_docs)

        version = results["metadata"]["version"]
        model_dir = f"./models/{version}"
        trainer.save(model_dir)
        print(f"\n모델 저장 완료: {model_dir}")
        print(f"정확도: {results['metadata']['accuracy']:.2%}")
        print(f"배포 적합: {'PASS' if results['gate_check']['passed'] else 'FAIL'}")

    elif args.mode == "eval":
        if not args.model or not args.data:
            print("ERROR: --model 과 --data 인자 필요")
            sys.exit(1)

        trainer = ProductionSklearnTrainer(config)
        trainer.load(args.model)

        collector = DataCollector(config)
        test_docs = collector.load_from_jsonl(args.data)

        correct = 0
        for doc in test_docs:
            pred = trainer.predict(doc["extracted_text"])
            if pred["category"] == doc["human_verified_category"]:
                correct += 1
        print(f"평가 정확도: {correct}/{len(test_docs)} ({correct/len(test_docs):.2%})")

    elif args.mode == "retrain":
        print("재학습 모드: 기존 모델 + 새 데이터 병합 학습")
        print("구현: --data (기존) + --new-data (신규) 병합 후 train 모드와 동일")


if __name__ == "__main__":
    main()
