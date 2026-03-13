#!/usr/bin/env python3
"""
=============================================================================
건설 문서 분류 시스템 - Parquet 데이터 로더
=============================================================================

Parquet 파일에서 학습 데이터를 로드하고, 품질 검증/전처리/분할을 수행합니다.

=== Parquet 스키마 (필수/권장 컬럼) ===

필수 (학습에 반드시 필요):
  - text (string)      : 문서에서 추출한 텍스트
  - category (string)  : 분류 라벨 (예: "DESIGN.STRUCT_DWG")

권장 (프로덕션 품질 관리):
  - doc_id (string)    : 문서 고유 ID
  - filename (string)  : 원본 파일명 (Hybrid Stage A에 활용)
  - project_id (string): 프로젝트 ID (데이터 분할 시 leakage 방지)
  - verified_by (string): 검증자 (2인 교차검증 추적)
  - verified_at (string/timestamp): 검증 일시
  - file_type (string) : 원본 파일 유형 (pdf, dwg, hwp 등)
  - text_length (int)  : 텍스트 길이 (품질 필터링)
  - confidence (float) : 자동분류 신뢰도 (재학습 우선순위)

=== 사용법 ===

    from data.parquet_loader import ParquetTrainingLoader

    loader = ParquetTrainingLoader()

    # 단일 파일
    docs = loader.load("data/construction_docs.parquet")

    # 여러 파일 (프로젝트별로 분리 저장된 경우)
    docs = loader.load_multiple([
        "data/project_gangnam.parquet",
        "data/project_songdo.parquet",
    ])

    # 학습용 split
    train, val, test = loader.split(docs, test_size=0.15, val_size=0.1)

=============================================================================
"""

import os
import re
import hashlib
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional
from collections import Counter
from dataclasses import dataclass, field

import pyarrow.parquet as pq
import pyarrow as pa
import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────────────────
@dataclass
class LoaderConfig:
    """데이터 로드 설정"""

    # 필수 컬럼
    text_column: str = "text"
    category_column: str = "category"

    # 선택 컬럼 (있으면 활용)
    doc_id_column: str = "doc_id"
    filename_column: str = "filename"
    project_id_column: str = "project_id"

    # 품질 필터링
    min_text_length: int = 30           # 최소 텍스트 길이 (자)
    max_text_length: int = 50000        # 최대 텍스트 길이
    min_docs_per_category: int = 5      # 카테고리당 최소 문서 수
    dedup: bool = True                  # 중복 제거
    dedup_method: str = "sha256"        # "sha256" | "simhash"

    # 텍스트 전처리
    clean_whitespace: bool = True
    remove_urls: bool = True
    remove_emails: bool = True

    # 유효 카테고리 (None이면 모두 허용)
    valid_categories: Optional[list] = None


# ─────────────────────────────────────────────────────────
# 품질 리포트
# ─────────────────────────────────────────────────────────
@dataclass
class QualityReport:
    """데이터 품질 리포트"""
    total_rows: int = 0
    valid_rows: int = 0
    filtered_reasons: dict = field(default_factory=dict)
    category_distribution: dict = field(default_factory=dict)
    avg_text_length: float = 0.0
    min_text_length: int = 0
    max_text_length: int = 0
    duplicates_removed: int = 0
    categories_removed: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"{'─' * 55}",
            f"  데이터 품질 리포트",
            f"{'─' * 55}",
            f"  총 로드:     {self.total_rows:,}건",
            f"  유효 데이터:  {self.valid_rows:,}건 ({self.valid_rows/self.total_rows*100:.1f}%)" if self.total_rows > 0 else "  유효 데이터: 0건",
            f"  카테고리 수:  {len(self.category_distribution)}개",
            f"  중복 제거:    {self.duplicates_removed:,}건",
            f"  텍스트 길이:  평균 {self.avg_text_length:.0f}자 (최소 {self.min_text_length}, 최대 {self.max_text_length})",
        ]

        if self.filtered_reasons:
            lines.append(f"\n  필터링 사유:")
            for reason, count in sorted(self.filtered_reasons.items(), key=lambda x: -x[1]):
                lines.append(f"    {reason}: {count:,}건")

        if self.categories_removed:
            lines.append(f"\n  제거된 카테고리 (문서 부족): {', '.join(self.categories_removed)}")

        if self.warnings:
            lines.append(f"\n  ⚠ 경고:")
            for w in self.warnings:
                lines.append(f"    {w}")

        lines.append(f"\n  카테고리 분포:")
        for cat, cnt in sorted(self.category_distribution.items(), key=lambda x: -x[1]):
            bar = "█" * min(30, int(cnt / max(self.category_distribution.values()) * 30))
            lines.append(f"    {cat:35s}: {cnt:5d} {bar}")

        return "\n".join(lines)


# ─────────────────────────────────────────────────────────
# 메인 로더
# ─────────────────────────────────────────────────────────
class ParquetTrainingLoader:
    """
    Parquet 파일에서 학습 데이터를 로드하고 전처리합니다.

    지원하는 Parquet 구조:
    1. 단일 파일: docs.parquet
    2. 파티션: data/category=DESIGN.ARCH_DWG/part-0.parquet
    3. 디렉토리: data/*.parquet (자동 병합)
    """

    def __init__(self, config: Optional[LoaderConfig] = None):
        self.config = config or LoaderConfig()
        self.report = QualityReport()

    def load(self, path: str) -> list[dict]:
        """
        Parquet 파일/디렉토리에서 데이터를 로드합니다.

        Parameters
        ----------
        path : str
            Parquet 파일 경로, 디렉토리 경로, 또는 glob 패턴

        Returns
        -------
        list[dict] : 검증된 학습 데이터 리스트
        """
        path = Path(path)
        self.report = QualityReport()

        # 파일/디렉토리 판단
        if path.is_file():
            table = pq.read_table(str(path))
        elif path.is_dir():
            # 디렉토리 → 파티션 or 여러 파일
            table = pq.read_table(str(path))
        else:
            # glob 패턴
            import glob
            files = sorted(glob.glob(str(path)))
            if not files:
                raise FileNotFoundError(f"No files found: {path}")
            tables = [pq.read_table(f) for f in files]
            table = pa.concat_tables(tables)

        logger.info(f"Loaded {len(table)} rows from {path}")
        return self._process_table(table)

    def load_multiple(self, paths: list[str]) -> list[dict]:
        """여러 Parquet 파일을 병합 로드합니다."""
        tables = []
        for p in paths:
            p = Path(p)
            if p.exists():
                tables.append(pq.read_table(str(p)))
                logger.info(f"Loaded {p}: {len(tables[-1])} rows")
            else:
                logger.warning(f"File not found: {p}")

        if not tables:
            raise FileNotFoundError(f"No valid files found")

        combined = pa.concat_tables(tables)
        return self._process_table(combined)

    def _process_table(self, table: pa.Table) -> list[dict]:
        """PyArrow Table을 처리하여 학습 데이터로 변환합니다."""
        cfg = self.config
        self.report.total_rows = len(table)

        # 1. 스키마 검증
        self._validate_schema(table)

        # 2. pandas로 변환 (후처리 편의)
        df = table.to_pandas()

        # 3. 컬럼명 매핑 (유연한 컬럼명 지원)
        df = self._normalize_columns(df)

        # 4. 필터링 + 전처리
        documents = []
        seen_hashes = set()
        filter_counts = Counter()

        for idx, row in df.iterrows():
            text = str(row.get(cfg.text_column, "")).strip()
            category = str(row.get(cfg.category_column, "")).strip()

            # 빈 값 체크
            if not text or text in ("nan", "None", ""):
                filter_counts["빈 텍스트"] += 1
                continue
            if not category or category in ("nan", "None", ""):
                filter_counts["빈 카테고리"] += 1
                continue

            # 텍스트 전처리
            text = self._clean_text(text)

            # 텍스트 길이 체크
            if len(text) < cfg.min_text_length:
                filter_counts[f"텍스트 너무 짧음 (<{cfg.min_text_length}자)"] += 1
                continue
            if len(text) > cfg.max_text_length:
                text = text[:cfg.max_text_length]  # 잘라내기만 (제거 안 함)

            # 유효 카테고리 체크
            if cfg.valid_categories and category not in cfg.valid_categories:
                filter_counts["유효하지 않은 카테고리"] += 1
                continue

            # 중복 제거
            if cfg.dedup:
                text_hash = hashlib.sha256(text.encode()).hexdigest()[:16]
                if text_hash in seen_hashes:
                    filter_counts["중복"] += 1
                    self.report.duplicates_removed += 1
                    continue
                seen_hashes.add(text_hash)

            # 문서 구성
            doc = {
                "text": text,
                "category": category,
            }

            # 선택 필드 추가
            for col in [cfg.doc_id_column, cfg.filename_column, cfg.project_id_column]:
                if col in df.columns:
                    val = row.get(col)
                    if val is not None and str(val) not in ("nan", "None"):
                        doc[col] = str(val)

            # doc_id 자동 생성 (없는 경우)
            if cfg.doc_id_column not in doc:
                doc[cfg.doc_id_column] = f"doc_{idx:06d}"

            documents.append(doc)

        # 5. 카테고리별 최소 문서 수 체크
        cat_dist = Counter(d["category"] for d in documents)
        removed_cats = []
        if cfg.min_docs_per_category > 0:
            for cat, cnt in list(cat_dist.items()):
                if cnt < cfg.min_docs_per_category:
                    removed_cats.append(cat)

        if removed_cats:
            before = len(documents)
            documents = [d for d in documents if d["category"] not in removed_cats]
            filter_counts[f"카테고리 문서 부족 (<{cfg.min_docs_per_category}건)"] = before - len(documents)
            self.report.categories_removed = removed_cats

        # 6. 리포트 생성
        self.report.valid_rows = len(documents)
        self.report.filtered_reasons = dict(filter_counts)
        self.report.category_distribution = dict(Counter(d["category"] for d in documents))

        text_lengths = [len(d["text"]) for d in documents]
        if text_lengths:
            self.report.avg_text_length = np.mean(text_lengths)
            self.report.min_text_length = min(text_lengths)
            self.report.max_text_length = max(text_lengths)

        # 경고
        if len(documents) < 100:
            self.report.warnings.append(f"데이터가 {len(documents)}건으로 적습니다. 최소 1,000건 권장.")
        if len(self.report.category_distribution) < 3:
            self.report.warnings.append(f"카테고리가 {len(self.report.category_distribution)}개뿐입니다.")

        cat_counts = list(self.report.category_distribution.values())
        if cat_counts and max(cat_counts) / min(cat_counts) > 10:
            self.report.warnings.append("카테고리 간 불균형이 심합니다 (max/min > 10). 오버샘플링 권장.")

        return documents

    def _validate_schema(self, table: pa.Table):
        """필수 컬럼 존재 여부를 확인합니다."""
        columns = table.column_names
        cfg = self.config

        # 유연한 컬럼명 매핑
        text_candidates = [cfg.text_column, "extracted_text", "content", "body", "doc_text", "raw_text"]
        cat_candidates = [cfg.category_column, "human_verified_category", "label", "class", "doc_type", "classification"]

        text_found = any(c in columns for c in text_candidates)
        cat_found = any(c in columns for c in cat_candidates)

        if not text_found:
            raise ValueError(
                f"텍스트 컬럼을 찾을 수 없습니다.\n"
                f"  현재 컬럼: {columns}\n"
                f"  지원 컬럼명: {text_candidates}\n"
                f"  config.text_column을 설정하거나 위 컬럼명 중 하나를 사용하세요."
            )

        if not cat_found:
            raise ValueError(
                f"카테고리 컬럼을 찾을 수 없습니다.\n"
                f"  현재 컬럼: {columns}\n"
                f"  지원 컬럼명: {cat_candidates}\n"
                f"  config.category_column을 설정하거나 위 컬럼명 중 하나를 사용하세요."
            )

    def _normalize_columns(self, df):
        """다양한 컬럼명을 표준 컬럼명으로 매핑합니다."""
        cfg = self.config

        # 텍스트 컬럼 매핑
        text_map = {"extracted_text": cfg.text_column, "content": cfg.text_column,
                    "body": cfg.text_column, "doc_text": cfg.text_column, "raw_text": cfg.text_column}
        for old, new in text_map.items():
            if old in df.columns and new not in df.columns:
                df = df.rename(columns={old: new})

        # 카테고리 컬럼 매핑
        cat_map = {"human_verified_category": cfg.category_column, "label": cfg.category_column,
                   "class": cfg.category_column, "doc_type": cfg.category_column, "classification": cfg.category_column}
        for old, new in cat_map.items():
            if old in df.columns and new not in df.columns:
                df = df.rename(columns={old: new})

        return df

    def _clean_text(self, text: str) -> str:
        """텍스트 전처리"""
        cfg = self.config

        if cfg.remove_urls:
            text = re.sub(r'https?://\S+', '', text)
        if cfg.remove_emails:
            text = re.sub(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+', '', text)
        if cfg.clean_whitespace:
            text = re.sub(r'\s+', ' ', text).strip()

        return text

    # ─── 데이터 분할 ───
    def split(
        self,
        documents: list[dict],
        test_size: float = 0.15,
        val_size: float = 0.1,
        by_project: bool = True,
        random_seed: int = 42,
    ) -> tuple:
        """
        학습/검증/테스트 데이터로 분할합니다.

        Parameters
        ----------
        documents : list[dict]
        test_size : float  (전체 대비 테스트 비율)
        val_size : float   (전체 대비 검증 비율)
        by_project : bool  (True면 같은 프로젝트 문서가 같은 split에 배치)
        random_seed : int

        Returns
        -------
        tuple : (train, val, test) 각각 list[dict]
        """
        from sklearn.model_selection import train_test_split

        np.random.seed(random_seed)

        # 프로젝트 기반 분할 (leakage 방지)
        if by_project and any(self.config.project_id_column in d for d in documents):
            return self._split_by_project(documents, test_size, val_size, random_seed)

        # Stratified 분할
        labels = [d["category"] for d in documents]
        indices = list(range(len(documents)))

        train_idx, test_idx = train_test_split(
            indices, test_size=test_size, random_state=random_seed, stratify=labels
        )

        train_labels = [labels[i] for i in train_idx]
        if val_size > 0:
            relative_val = val_size / (1 - test_size)
            train_idx, val_idx = train_test_split(
                train_idx, test_size=relative_val, random_state=random_seed,
                stratify=train_labels
            )
            val_docs = [documents[i] for i in val_idx]
        else:
            val_docs = []

        train_docs = [documents[i] for i in train_idx]
        test_docs = [documents[i] for i in test_idx]

        return train_docs, val_docs, test_docs

    def _split_by_project(self, documents, test_size, val_size, seed):
        """프로젝트 단위로 분할 (data leakage 방지)"""
        project_col = self.config.project_id_column
        projects = list(set(d.get(project_col, "unknown") for d in documents))
        np.random.seed(seed)
        np.random.shuffle(projects)

        n_test = max(1, int(len(projects) * test_size))
        n_val = max(1, int(len(projects) * val_size)) if val_size > 0 else 0

        test_projects = set(projects[:n_test])
        val_projects = set(projects[n_test:n_test + n_val])
        train_projects = set(projects[n_test + n_val:])

        train = [d for d in documents if d.get(project_col, "unknown") in train_projects]
        val = [d for d in documents if d.get(project_col, "unknown") in val_projects]
        test = [d for d in documents if d.get(project_col, "unknown") in test_projects]

        return train, val, test

    # ─── Parquet 저장 유틸리티 ───
    @staticmethod
    def save_to_parquet(documents: list[dict], path: str, compression: str = "snappy"):
        """학습 데이터를 Parquet으로 저장합니다."""
        import pandas as pd
        df = pd.DataFrame(documents)
        df.to_parquet(path, compression=compression, index=False)
        logger.info(f"Saved {len(documents)} docs to {path}")

    @staticmethod
    def create_sample_parquet(output_path: str, n_per_category: int = 50):
        """
        샘플 Parquet 파일을 생성합니다.
        실 데이터 생성 전 스키마 확인/테스트용.
        """
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from data.sample_training_data import SAMPLE_TEXTS
        import pandas as pd

        rows = []
        doc_id = 0
        for category, texts in SAMPLE_TEXTS.items():
            for text in texts[:n_per_category]:
                rows.append({
                    "doc_id": f"SAMPLE-{doc_id:05d}",
                    "text": text,
                    "category": category,
                    "filename": f"sample_{doc_id}.pdf",
                    "project_id": "PRJ-SAMPLE",
                    "verified_by": "시스템생성",
                    "verified_at": datetime.now().isoformat(),
                    "file_type": "pdf",
                })
                doc_id += 1

        df = pd.DataFrame(rows)

        # 스키마 명시적 지정
        schema = pa.schema([
            ("doc_id", pa.string()),
            ("text", pa.string()),
            ("category", pa.string()),
            ("filename", pa.string()),
            ("project_id", pa.string()),
            ("verified_by", pa.string()),
            ("verified_at", pa.string()),
            ("file_type", pa.string()),
        ])

        table = pa.Table.from_pandas(df, schema=schema)
        pq.write_table(table, output_path, compression="snappy")
        print(f"샘플 Parquet 생성: {output_path} ({len(df)}건)")
        return output_path


# ─────────────────────────────────────────────────────────
# 실 데이터 ETL 가이드
# ─────────────────────────────────────────────────────────
ETL_GUIDE = """
╔═══════════════════════════════════════════════════════════════╗
║       실 데이터 → Parquet 변환 가이드                          ║
╠═══════════════════════════════════════════════════════════════╣
║                                                               ║
║  1. 폴더 구조 기반 변환                                        ║
║  ──────────────────                                           ║
║  건설문서/설계도면/건축/*.pdf  → category = "DESIGN.ARCH_DWG"   ║
║  건설문서/설계도면/구조/*.pdf  → category = "DESIGN.STRUCT_DWG" ║
║  건설문서/계약서/*.pdf        → category = "CONTRACT.MAIN..."  ║
║                                                               ║
║  from data.parquet_loader import folder_to_parquet             ║
║  folder_to_parquet("건설문서/", "output.parquet", category_map) ║
║                                                               ║
║  2. DB/CSV 기반 변환                                           ║
║  ──────────────────                                           ║
║  df = pd.read_csv("문서목록.csv")                              ║
║  df.to_parquet("output.parquet")                               ║
║                                                               ║
║  3. 문서 텍스트 추출 도구                                       ║
║  ──────────────────────                                       ║
║  PDF  → PyMuPDF (fitz), pdfplumber                            ║
║  HWP  → pyhwp, hwp5txt                                       ║
║  DOCX → python-docx                                           ║
║  DWG  → ODA File Converter → 텍스트 추출                       ║
║  이미지 → Tesseract OCR, EasyOCR                               ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
"""


def folder_to_parquet(
    root_dir: str,
    output_path: str,
    category_map: dict,
    text_extractor=None,
    file_extensions: list = None,
):
    """
    폴더 구조에서 Parquet 학습 데이터를 생성합니다.

    Parameters
    ----------
    root_dir : str
        문서 루트 디렉토리
    output_path : str
        출력 Parquet 경로
    category_map : dict
        폴더명 → 카테고리 매핑
        예: {"건축": "DESIGN.ARCH_DWG", "구조": "DESIGN.STRUCT_DWG"}
    text_extractor : callable, optional
        파일 → 텍스트 추출 함수. None이면 기본 추출기 사용.
        signature: text_extractor(file_path: str) -> str
    file_extensions : list, optional
        처리할 파일 확장자. None이면 [".pdf", ".txt", ".hwp", ".docx"]

    Returns
    -------
    str : 생성된 Parquet 파일 경로
    """
    import pandas as pd

    if file_extensions is None:
        file_extensions = [".pdf", ".txt", ".hwp", ".docx"]

    if text_extractor is None:
        def text_extractor(fpath):
            """기본 텍스트 추출 (txt만 지원, 나머지는 파일명 반환)"""
            ext = Path(fpath).suffix.lower()
            if ext == ".txt":
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    return f.read()
            else:
                # 실제 프로덕션에서는 PDF/HWP 파서 연동 필요
                return f"[{ext} 파일 - 텍스트 추출 필요: {Path(fpath).name}]"

    rows = []
    doc_id = 0

    for dirpath, dirnames, filenames in os.walk(root_dir):
        # 현재 폴더명으로 카테고리 결정
        folder_name = Path(dirpath).name
        category = category_map.get(folder_name)

        if not category:
            # 상위 폴더도 확인
            parent = Path(dirpath).parent.name
            category = category_map.get(parent)

        if not category:
            continue

        for fname in filenames:
            ext = Path(fname).suffix.lower()
            if ext not in file_extensions:
                continue

            fpath = os.path.join(dirpath, fname)
            try:
                text = text_extractor(fpath)
                if text and len(text.strip()) > 30:
                    rows.append({
                        "doc_id": f"DOC-{doc_id:06d}",
                        "text": text.strip(),
                        "category": category,
                        "filename": fname,
                        "project_id": Path(root_dir).name,
                        "file_type": ext.lstrip("."),
                    })
                    doc_id += 1
            except Exception as e:
                logger.warning(f"텍스트 추출 실패: {fpath}: {e}")

    if not rows:
        raise ValueError(f"유효한 문서를 찾지 못했습니다: {root_dir}")

    df = pd.DataFrame(rows)
    df.to_parquet(output_path, compression="snappy", index=False)
    print(f"생성 완료: {output_path} ({len(df)}건, {len(set(df['category']))}개 카테고리)")
    return output_path


# ─────────────────────────────────────────────────────────
# CLI / 테스트
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    print(ETL_GUIDE)

    # 샘플 Parquet 생성 테스트
    sample_path = str(Path(__file__).parent / "sample_training.parquet")
    ParquetTrainingLoader.create_sample_parquet(sample_path)

    # 로드 테스트
    loader = ParquetTrainingLoader()
    docs = loader.load(sample_path)
    print(f"\n{loader.report.summary()}")

    # 분할 테스트
    train, val, test = loader.split(docs)
    print(f"\n  Split: Train={len(train)}, Val={len(val)}, Test={len(test)}")
