#!/usr/bin/env python3
"""
=============================================================================
건설 문서 분류 시스템 - 통합 데이터 로더
=============================================================================

Parquet / CSV / TSV / JSONL 에서 학습 데이터를 로드하고,
품질 검증 · 전처리 · 분할을 수행합니다.

Apache Tika 추출 CSV를 기본 지원하며, Tika 메타데이터 컬럼을 자동 인식합니다.

=== 지원 포맷 ===

1. Parquet (.parquet)  — 대용량 권장
2. CSV (.csv)          — Apache Tika 추출 등 범용
3. TSV (.tsv)          — 탭 구분
4. JSONL (.jsonl)      — 줄 단위 JSON

=== Tika CSV 자동 인식 컬럼 ===

Tika가 기본 출력하는 메타데이터 컬럼을 자동 매핑합니다:
  - X-TIKA:content / tika_content / Content  → text
  - Content-Type / dc:format                 → file_type (참조용)
  - resourceName / dc:title                  → filename
  - dc:creator / meta:author                 → (메타데이터 보존)

=== 최소 필수 컬럼 ===

  - text 계열 1개  : 문서 텍스트 (아래 "지원 컬럼명" 참조)
  - category 계열 1개 : 분류 라벨

=== 사용법 ===

    from data.data_loader import TrainingDataLoader

    loader = TrainingDataLoader()

    # 자동 포맷 감지
    docs = loader.load("data/tika_output.csv")
    docs = loader.load("data/docs.parquet")
    docs = loader.load("data/training.jsonl")

    # 여러 파일 병합
    docs = loader.load_multiple([
        "data/project_a.csv",
        "data/project_b.parquet",
    ])

    # 학습용 split
    train, val, test = loader.split(docs, test_size=0.15, val_size=0.1)

=============================================================================
"""

import os
import re
import csv
import json
import hashlib
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Union
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────────────────
@dataclass
class LoaderConfig:
    """데이터 로드 설정"""

    # 필수 컬럼 (자동 매핑되지만, 직접 지정도 가능)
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
    strip_tika_boilerplate: bool = True  # Tika 메타데이터/보일러플레이트 제거

    # CSV 옵션
    csv_encoding: str = "utf-8"         # CSV 인코딩 (utf-8, euc-kr, cp949 등)
    csv_delimiter: Optional[str] = None  # None이면 자동 감지
    csv_quoting: int = csv.QUOTE_MINIMAL

    # 유효 카테고리 (None이면 모두 허용)
    valid_categories: Optional[list] = None


# ─────────────────────────────────────────────────────────
# Tika 컬럼 매핑 (자동 인식)
# ─────────────────────────────────────────────────────────
TIKA_TEXT_COLUMNS = [
    "X-TIKA:content",
    "tika_content",
    "Content",
    "content",
    "X-TIKA:parsed_content",
    "parsed_content",
    "extracted_text",
    "body",
    "doc_text",
    "raw_text",
    "text",
]

TIKA_CATEGORY_COLUMNS = [
    "category",
    "human_verified_category",
    "label",
    "class",
    "doc_type",
    "classification",
    "document_type",
    "doc_category",
]

TIKA_FILENAME_COLUMNS = [
    "resourceName",
    "dc:title",
    "filename",
    "file_name",
    "source_file",
    "원본파일명",
    "파일명",
]

TIKA_METADATA_COLUMNS = {
    # Tika 출력 컬럼 → 내부 필드명
    "Content-Type": "content_type",
    "dc:format": "content_type",
    "dc:creator": "author",
    "meta:author": "author",
    "meta:creation-date": "created_at",
    "dcterms:created": "created_at",
    "meta:save-date": "modified_at",
    "dcterms:modified": "modified_at",
    "xmpTPg:NPages": "page_count",
    "meta:page-count": "page_count",
    "dc:language": "language",
    "Content-Length": "file_size",
}

# Tika 보일러플레이트 패턴 (텍스트에서 제거)
TIKA_BOILERPLATE_PATTERNS = [
    r"^\s*Content-Type:.*$",
    r"^\s*Content-Encoding:.*$",
    r"^\s*Content-Length:.*$",
    r"^\s*X-TIKA.*$",
    r"^\s*resourceName:.*$",
    r"^\s*dc:.*$",
    r"^\s*meta:.*$",
    r"^\s*pdf:.*$",
    r"^\s*xmp[A-Z].*$",
    r"^\s*access_permission:.*$",
]


# ─────────────────────────────────────────────────────────
# 품질 리포트
# ─────────────────────────────────────────────────────────
@dataclass
class QualityReport:
    """데이터 품질 리포트"""
    source_format: str = ""
    source_files: list = field(default_factory=list)
    total_rows: int = 0
    valid_rows: int = 0
    filtered_reasons: dict = field(default_factory=dict)
    category_distribution: dict = field(default_factory=dict)
    avg_text_length: float = 0.0
    min_text_length: int = 0
    max_text_length: int = 0
    duplicates_removed: int = 0
    categories_removed: list = field(default_factory=list)
    column_mapping: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"{'─' * 55}",
            f"  데이터 품질 리포트",
            f"{'─' * 55}",
            f"  소스 포맷:   {self.source_format}",
            f"  총 로드:     {self.total_rows:,}건",
            f"  유효 데이터:  {self.valid_rows:,}건 ({self.valid_rows/self.total_rows*100:.1f}%)" if self.total_rows > 0 else "  유효 데이터: 0건",
            f"  카테고리 수:  {len(self.category_distribution)}개",
            f"  중복 제거:    {self.duplicates_removed:,}건",
            f"  텍스트 길이:  평균 {self.avg_text_length:.0f}자 (최소 {self.min_text_length}, 최대 {self.max_text_length})",
        ]

        if self.column_mapping:
            lines.append(f"\n  컬럼 매핑:")
            for src, dst in self.column_mapping.items():
                lines.append(f"    {src} → {dst}")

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
        if self.category_distribution:
            max_cnt = max(self.category_distribution.values())
            for cat, cnt in sorted(self.category_distribution.items(), key=lambda x: -x[1]):
                bar = "█" * min(30, int(cnt / max_cnt * 30)) if max_cnt > 0 else ""
                lines.append(f"    {cat:35s}: {cnt:5d} {bar}")

        return "\n".join(lines)


# ─────────────────────────────────────────────────────────
# 메인 로더
# ─────────────────────────────────────────────────────────
class TrainingDataLoader:
    """
    다양한 포맷(Parquet, CSV, TSV, JSONL)에서 학습 데이터를 로드하고 전처리합니다.
    Apache Tika 추출 CSV의 메타데이터 컬럼을 자동 인식합니다.
    """

    SUPPORTED_FORMATS = {".parquet", ".csv", ".tsv", ".jsonl", ".json"}

    def __init__(self, config: Optional[LoaderConfig] = None):
        self.config = config or LoaderConfig()
        self.report = QualityReport()

    def load(self, path: str) -> list[dict]:
        """
        파일/디렉토리에서 데이터를 로드합니다.
        포맷은 확장자로 자동 감지합니다.

        Parameters
        ----------
        path : str
            파일 경로, 디렉토리 경로, 또는 glob 패턴

        Returns
        -------
        list[dict] : 검증된 학습 데이터 리스트
        """
        path = Path(path)
        self.report = QualityReport()

        if path.is_file():
            df = self._read_file(path)
            self.report.source_files = [str(path)]
        elif path.is_dir():
            df = self._read_directory(path)
        else:
            # glob 패턴
            import glob
            files = sorted(glob.glob(str(path)))
            if not files:
                raise FileNotFoundError(f"파일을 찾을 수 없습니다: {path}")
            df = self._read_files(files)

        return self._process_dataframe(df)

    def load_multiple(self, paths: list[str]) -> list[dict]:
        """여러 파일을 병합 로드합니다. 포맷이 서로 달라도 됩니다."""
        import pandas as pd

        dfs = []
        source_files = []
        for p in paths:
            p = Path(p)
            if p.exists():
                df = self._read_file(p)
                dfs.append(df)
                source_files.append(str(p))
                logger.info(f"Loaded {p}: {len(df)} rows")
            else:
                logger.warning(f"File not found: {p}")

        if not dfs:
            raise FileNotFoundError("유효한 파일을 찾을 수 없습니다")

        self.report = QualityReport()
        self.report.source_files = source_files
        combined = pd.concat(dfs, ignore_index=True)
        return self._process_dataframe(combined)

    # ─── 포맷별 읽기 ───

    def _detect_format(self, path: Path) -> str:
        """파일 확장자로 포맷 감지"""
        suffix = path.suffix.lower()
        if suffix in self.SUPPORTED_FORMATS:
            return suffix
        raise ValueError(
            f"지원하지 않는 파일 포맷: {suffix}\n"
            f"지원 포맷: {', '.join(self.SUPPORTED_FORMATS)}"
        )

    def _read_file(self, path: Path):
        """단일 파일 읽기 (포맷 자동 감지)"""
        import pandas as pd
        fmt = self._detect_format(path)
        self.report.source_format = fmt

        if fmt == ".parquet":
            return self._read_parquet(path)
        elif fmt == ".csv":
            return self._read_csv(path, delimiter=",")
        elif fmt == ".tsv":
            return self._read_csv(path, delimiter="\t")
        elif fmt in (".jsonl", ".json"):
            return self._read_jsonl(path)

    def _read_parquet(self, path: Path):
        """Parquet 파일 읽기"""
        import pyarrow.parquet as pq
        table = pq.read_table(str(path))
        self.report.source_format = "Parquet"
        return table.to_pandas()

    def _read_csv(self, path: Path, delimiter: Optional[str] = None):
        """CSV/TSV 파일 읽기 (인코딩 자동 감지 포함)"""
        import pandas as pd
        cfg = self.config

        # 구분자 결정
        if cfg.csv_delimiter:
            sep = cfg.csv_delimiter
        elif delimiter:
            sep = delimiter
        else:
            sep = self._detect_csv_delimiter(path)

        # 인코딩 시도 순서
        encodings_to_try = [cfg.csv_encoding]
        if cfg.csv_encoding != "utf-8":
            encodings_to_try.append("utf-8")
        for enc in ["utf-8-sig", "cp949", "euc-kr", "utf-16", "latin-1"]:
            if enc not in encodings_to_try:
                encodings_to_try.append(enc)

        last_error = None
        for enc in encodings_to_try:
            try:
                df = pd.read_csv(
                    str(path),
                    sep=sep,
                    encoding=enc,
                    quoting=cfg.csv_quoting,
                    on_bad_lines="warn",
                    engine="python",
                    dtype=str,  # 모든 컬럼을 문자열로 (Tika 데이터 안전)
                )
                # 성공 시 인코딩 기록
                if enc != cfg.csv_encoding:
                    logger.info(f"인코딩 자동 감지: {enc}")
                self.report.source_format = f"CSV ({enc}, sep='{sep}')"
                return df
            except (UnicodeDecodeError, UnicodeError) as e:
                last_error = e
                continue

        raise ValueError(
            f"CSV 읽기 실패 (모든 인코딩 시도): {path}\n"
            f"마지막 에러: {last_error}\n"
            f"시도한 인코딩: {encodings_to_try}"
        )

    def _read_jsonl(self, path: Path):
        """JSONL/JSON 파일 읽기"""
        import pandas as pd

        records = []
        with open(str(path), "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content.startswith("["):
                # JSON 배열
                records = json.loads(content)
            else:
                # JSONL (줄 단위)
                for line in content.splitlines():
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))

        self.report.source_format = "JSONL"
        return pd.DataFrame(records)

    def _read_directory(self, path: Path):
        """디렉토리 내 모든 지원 파일 읽기"""
        import pandas as pd

        files = []
        for ext in self.SUPPORTED_FORMATS:
            files.extend(path.glob(f"*{ext}"))
            files.extend(path.glob(f"**/*{ext}"))

        if not files:
            # Parquet 디렉토리 파티션 구조 시도
            try:
                import pyarrow.parquet as pq
                table = pq.read_table(str(path))
                self.report.source_format = "Parquet (partitioned)"
                return table.to_pandas()
            except Exception:
                raise FileNotFoundError(f"지원되는 데이터 파일을 찾을 수 없습니다: {path}")

        return self._read_files([str(f) for f in files])

    def _read_files(self, file_paths: list):
        """여러 파일 병합 읽기"""
        import pandas as pd

        dfs = []
        formats = set()
        for fp in file_paths:
            fp = Path(fp)
            if fp.exists():
                df = self._read_file(fp)
                dfs.append(df)
                formats.add(self.report.source_format)

        if not dfs:
            raise FileNotFoundError("유효한 파일을 찾을 수 없습니다")

        self.report.source_format = " + ".join(formats)
        self.report.source_files = file_paths
        return pd.concat(dfs, ignore_index=True)

    def _detect_csv_delimiter(self, path: Path) -> str:
        """CSV 파일의 구분자를 자동 감지합니다."""
        try:
            with open(str(path), "r", encoding=self.config.csv_encoding, errors="ignore") as f:
                sample = f.read(8192)

            sniffer = csv.Sniffer()
            dialect = sniffer.sniff(sample)
            return dialect.delimiter
        except Exception:
            return ","

    # ─── 데이터 처리 ───

    def _process_dataframe(self, df) -> list[dict]:
        """DataFrame을 처리하여 학습 데이터로 변환합니다."""
        cfg = self.config
        self.report.total_rows = len(df)

        # 1. 컬럼 자동 매핑
        df, col_mapping = self._auto_map_columns(df)
        self.report.column_mapping = col_mapping

        # 2. 필수 컬럼 확인
        self._validate_columns(df)

        # 3. 필터링 + 전처리
        documents = []
        seen_hashes = set()
        filter_counts = Counter()

        for idx, row in df.iterrows():
            text = str(row.get(cfg.text_column, "")).strip()
            category = str(row.get(cfg.category_column, "")).strip()

            # 빈 값 체크
            if not text or text in ("nan", "None", "", "NaN"):
                filter_counts["빈 텍스트"] += 1
                continue
            if not category or category in ("nan", "None", "", "NaN"):
                filter_counts["빈 카테고리"] += 1
                continue

            # Tika 보일러플레이트 제거
            if cfg.strip_tika_boilerplate:
                text = self._strip_tika_boilerplate(text)

            # 텍스트 전처리
            text = self._clean_text(text)

            # 텍스트 길이 체크
            if len(text) < cfg.min_text_length:
                filter_counts[f"텍스트 너무 짧음 (<{cfg.min_text_length}자)"] += 1
                continue
            if len(text) > cfg.max_text_length:
                text = text[:cfg.max_text_length]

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
                    if val is not None and str(val) not in ("nan", "None", "NaN"):
                        doc[col] = str(val)

            # Tika 메타데이터 보존
            for tika_col, internal_name in TIKA_METADATA_COLUMNS.items():
                if tika_col in df.columns:
                    val = row.get(tika_col)
                    if val is not None and str(val) not in ("nan", "None", "NaN"):
                        doc[f"meta_{internal_name}"] = str(val)

            # doc_id 자동 생성
            if cfg.doc_id_column not in doc:
                doc[cfg.doc_id_column] = f"doc_{idx:06d}"

            documents.append(doc)

        # 4. 카테고리별 최소 문서 수 체크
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

        # 5. 리포트 생성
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
        if cat_counts and max(cat_counts) / max(min(cat_counts), 1) > 10:
            self.report.warnings.append("카테고리 간 불균형이 심합니다 (max/min > 10). 오버샘플링 권장.")

        return documents

    def _auto_map_columns(self, df):
        """
        Tika CSV 등 다양한 컬럼명을 표준 컬럼명으로 자동 매핑합니다.
        원본 컬럼명 → 내부 표준 컬럼명 매핑을 반환합니다.
        """
        cfg = self.config
        col_mapping = {}
        columns = list(df.columns)

        # ── 텍스트 컬럼 매핑 ──
        if cfg.text_column not in columns:
            for candidate in TIKA_TEXT_COLUMNS:
                if candidate in columns:
                    df = df.rename(columns={candidate: cfg.text_column})
                    col_mapping[candidate] = cfg.text_column
                    break

        # ── 카테고리 컬럼 매핑 ──
        if cfg.category_column not in columns:
            for candidate in TIKA_CATEGORY_COLUMNS:
                if candidate in columns:
                    df = df.rename(columns={candidate: cfg.category_column})
                    col_mapping[candidate] = cfg.category_column
                    break

        # ── 파일명 컬럼 매핑 ──
        if cfg.filename_column not in columns:
            for candidate in TIKA_FILENAME_COLUMNS:
                if candidate in columns:
                    df = df.rename(columns={candidate: cfg.filename_column})
                    col_mapping[candidate] = cfg.filename_column
                    break

        return df, col_mapping

    def _validate_columns(self, df):
        """필수 컬럼 존재 여부를 확인합니다."""
        cfg = self.config
        columns = list(df.columns)

        if cfg.text_column not in columns:
            raise ValueError(
                f"텍스트 컬럼을 찾을 수 없습니다.\n"
                f"  현재 컬럼: {columns}\n"
                f"  지원 컬럼명: {TIKA_TEXT_COLUMNS}\n"
                f"  LoaderConfig(text_column='컬럼명')으로 직접 지정하거나,\n"
                f"  위 컬럼명 중 하나를 사용하세요."
            )

        if cfg.category_column not in columns:
            raise ValueError(
                f"카테고리 컬럼을 찾을 수 없습니다.\n"
                f"  현재 컬럼: {columns}\n"
                f"  지원 컬럼명: {TIKA_CATEGORY_COLUMNS}\n"
                f"  LoaderConfig(category_column='컬럼명')으로 직접 지정하거나,\n"
                f"  위 컬럼명 중 하나를 사용하세요."
            )

    def _strip_tika_boilerplate(self, text: str) -> str:
        """Tika 추출 텍스트에서 메타데이터/보일러플레이트를 제거합니다."""
        for pattern in TIKA_BOILERPLATE_PATTERNS:
            text = re.sub(pattern, "", text, flags=re.MULTILINE)
        return text.strip()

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
        test_size : float
        val_size : float
        by_project : bool  (True면 같은 프로젝트 문서가 같은 split에 배치)
        random_seed : int

        Returns
        -------
        tuple : (train, val, test) 각각 list[dict]
        """
        from sklearn.model_selection import train_test_split

        np.random.seed(random_seed)

        if by_project and any(self.config.project_id_column in d for d in documents):
            return self._split_by_project(documents, test_size, val_size, random_seed)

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

    # ─── 유틸리티 ───

    @staticmethod
    def save_to_parquet(documents: list[dict], path: str, compression: str = "snappy"):
        """학습 데이터를 Parquet으로 저장합니다."""
        import pandas as pd
        import pyarrow.parquet as pq
        df = pd.DataFrame(documents)
        df.to_parquet(path, compression=compression, index=False)
        logger.info(f"Saved {len(documents)} docs to {path}")

    @staticmethod
    def save_to_csv(documents: list[dict], path: str, encoding: str = "utf-8"):
        """학습 데이터를 CSV로 저장합니다."""
        import pandas as pd
        df = pd.DataFrame(documents)
        df.to_csv(path, index=False, encoding=encoding)
        logger.info(f"Saved {len(documents)} docs to {path}")


# ─────────────────────────────────────────────────────────
# Tika 출력 → 학습 데이터 변환 도우미
# ─────────────────────────────────────────────────────────
def tika_csv_to_training_data(
    tika_csv_path: str,
    category_rules: Optional[dict] = None,
    filename_to_category: Optional[dict] = None,
    output_path: Optional[str] = None,
    encoding: str = "utf-8",
) -> str:
    """
    Apache Tika로 추출된 CSV를 학습 데이터로 변환합니다.

    카테고리가 없는 Tika CSV에서 파일명/경로 기반으로 카테고리를 자동 부여합니다.

    Parameters
    ----------
    tika_csv_path : str
        Tika 추출 CSV 경로
    category_rules : dict, optional
        키워드 → 카테고리 매핑 규칙
        예: {"설계도": "DESIGN.ARCH_DWG", "구조": "DESIGN.STRUCT_DWG"}
    filename_to_category : dict, optional
        파일명 패턴(정규식) → 카테고리 매핑
        예: {r".*건축.*도면.*": "DESIGN.ARCH_DWG"}
    output_path : str, optional
        변환 결과 저장 경로 (.parquet 또는 .csv)
    encoding : str
        원본 CSV 인코딩

    Returns
    -------
    str : 저장된 파일 경로
    """
    import pandas as pd

    # CSV 읽기
    loader = TrainingDataLoader(LoaderConfig(csv_encoding=encoding, min_docs_per_category=0))
    df_raw = loader._read_csv(Path(tika_csv_path))

    # 텍스트 컬럼 찾기
    text_col = None
    for candidate in TIKA_TEXT_COLUMNS:
        if candidate in df_raw.columns:
            text_col = candidate
            break

    if not text_col:
        raise ValueError(f"텍스트 컬럼을 찾을 수 없습니다. 컬럼: {list(df_raw.columns)}")

    # 파일명 컬럼 찾기
    fname_col = None
    for candidate in TIKA_FILENAME_COLUMNS:
        if candidate in df_raw.columns:
            fname_col = candidate
            break

    # 카테고리 부여
    rows = []
    for idx, row in df_raw.iterrows():
        text = str(row.get(text_col, "")).strip()
        if not text or text in ("nan", "None"):
            continue

        filename = str(row.get(fname_col, "")) if fname_col else ""
        category = None

        # 1) 파일명 패턴 매칭
        if filename_to_category and filename:
            for pattern, cat in filename_to_category.items():
                if re.search(pattern, filename, re.IGNORECASE):
                    category = cat
                    break

        # 2) 텍스트 키워드 매칭
        if not category and category_rules:
            for keyword, cat in category_rules.items():
                if keyword in text:
                    category = cat
                    break

        if category:
            rows.append({
                "text": text,
                "category": category,
                "filename": filename,
                "doc_id": f"TIKA-{idx:06d}",
            })

    if not rows:
        raise ValueError("카테고리를 부여할 수 있는 문서가 없습니다. category_rules를 확인하세요.")

    df = pd.DataFrame(rows)

    # 저장
    if output_path is None:
        base = Path(tika_csv_path).stem
        output_path = str(Path(tika_csv_path).parent / f"{base}_training.parquet")

    if output_path.endswith(".parquet"):
        df.to_parquet(output_path, compression="snappy", index=False)
    else:
        df.to_csv(output_path, index=False, encoding="utf-8")

    cat_dist = Counter(df["category"])
    print(f"  Tika CSV 변환 완료: {output_path}")
    print(f"  총 {len(df)}건, {len(cat_dist)}개 카테고리")
    for cat, cnt in cat_dist.most_common():
        print(f"    {cat}: {cnt}건")

    return output_path


# ─────────────────────────────────────────────────────────
# 폴더 → Parquet 변환
# ─────────────────────────────────────────────────────────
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
    text_extractor : callable, optional
        파일 → 텍스트 추출 함수
    file_extensions : list, optional
        처리할 파일 확장자

    Returns
    -------
    str : 생성된 Parquet 파일 경로
    """
    import pandas as pd

    if file_extensions is None:
        file_extensions = [".pdf", ".txt", ".hwp", ".docx"]

    if text_extractor is None:
        def text_extractor(fpath):
            ext = Path(fpath).suffix.lower()
            if ext == ".txt":
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    return f.read()
            else:
                return f"[{ext} 파일 - 텍스트 추출 필요: {Path(fpath).name}]"

    rows = []
    doc_id = 0

    for dirpath, dirnames, filenames in os.walk(root_dir):
        folder_name = Path(dirpath).name
        category = category_map.get(folder_name)

        if not category:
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
# 추천 포맷 가이드
# ─────────────────────────────────────────────────────────
TIKA_DATA_FORMAT_GUIDE = """
╔═══════════════════════════════════════════════════════════════════════╗
║       Apache Tika 추출 데이터 → 학습 파이프라인 가이드               ║
╠═══════════════════════════════════════════════════════════════════════╣
║                                                                       ║
║  ★ 추천 포맷 우선순위:                                                ║
║  ──────────────────────                                               ║
║  1순위: Parquet  — 대용량, 타입 안전, 압축 효율, 빠른 읽기            ║
║  2순위: CSV      — Tika 기본 출력, 범용성, 엑셀 호환                 ║
║  3순위: JSONL    — 중첩 구조 가능, 스트리밍 처리 용이                ║
║                                                                       ║
║  ★ Tika CSV 추천 컬럼 구조:                                          ║
║  ────────────────────────                                             ║
║                                                                       ║
║  [필수]                                                               ║
║  ┌─────────────────┬─────────────────────────────────────┐            ║
║  │ content         │ Tika로 추출된 문서 텍스트           │            ║
║  │ category        │ 분류 라벨 (DESIGN.ARCH_DWG 등)      │            ║
║  └─────────────────┴─────────────────────────────────────┘            ║
║                                                                       ║
║  [권장]                                                               ║
║  ┌─────────────────┬─────────────────────────────────────┐            ║
║  │ resourceName    │ 원본 파일명 (Tika 기본 출력)        │            ║
║  │ doc_id          │ 문서 고유 ID                         │            ║
║  │ project_id      │ 프로젝트 ID (leakage 방지)          │            ║
║  │ Content-Type    │ MIME 타입 (Tika 기본 출력)           │            ║
║  └─────────────────┴─────────────────────────────────────┘            ║
║                                                                       ║
║  [선택]                                                               ║
║  ┌─────────────────┬─────────────────────────────────────┐            ║
║  │ verified_by     │ 수동 검증자                          │            ║
║  │ verified_at     │ 검증 일시                            │            ║
║  │ file_type       │ 원본 확장자 (pdf, hwp, dwg 등)      │            ║
║  │ meta:page-count │ 페이지 수 (Tika 기본 출력)          │            ║
║  │ dc:creator      │ 문서 작성자 (Tika 기본 출력)        │            ║
║  └─────────────────┴─────────────────────────────────────┘            ║
║                                                                       ║
║  ★ Tika 추출 명령어 예시:                                            ║
║  ──────────────────────────                                           ║
║                                                                       ║
║  # 단일 파일 → CSV                                                    ║
║  java -jar tika-app.jar -T -m input.pdf > output.csv                  ║
║                                                                       ║
║  # 디렉토리 일괄 → CSV (tika-batch)                                  ║
║  java -cp tika-app.jar org.apache.tika.cli.TikaCLI \\                ║
║      --inputDir ./documents/ \\                                       ║
║      --outputDir ./tika_output/ \\                                    ║
║      --config tika-config.xml                                         ║
║                                                                       ║
║  # Python에서 tika 사용                                              ║
║  from tika import parser                                              ║
║  parsed = parser.from_file('input.pdf')                               ║
║  text = parsed['content']                                             ║
║  metadata = parsed['metadata']                                        ║
║                                                                       ║
║  ★ CSV → Parquet 변환 (대용량 시 권장):                              ║
║  ──────────────────────────────────                                   ║
║  import pandas as pd                                                  ║
║  df = pd.read_csv("tika_output.csv")                                  ║
║  df.to_parquet("training_data.parquet", compression="snappy")         ║
║                                                                       ║
╚═══════════════════════════════════════════════════════════════════════╝
"""


# ─────────────────────────────────────────────────────────
# 하위호환: ParquetTrainingLoader 별칭
# ─────────────────────────────────────────────────────────
ParquetTrainingLoader = TrainingDataLoader


# ─────────────────────────────────────────────────────────
# CLI / 테스트
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(TIKA_DATA_FORMAT_GUIDE)

    # 샘플 CSV 생성 (Tika 스타일)
    sample_csv = str(Path(__file__).parent / "sample_tika_output.csv")
    _create_sample_tika_csv(sample_csv)

    # 로드 테스트
    loader = TrainingDataLoader(LoaderConfig(min_docs_per_category=2))
    docs = loader.load(sample_csv)
    print(f"\n{loader.report.summary()}")

    # 분할 테스트
    if len(docs) >= 4:
        train, val, test = loader.split(docs)
        print(f"\n  Split: Train={len(train)}, Val={len(val)}, Test={len(test)}")


def _create_sample_tika_csv(output_path: str):
    """Tika 스타일 샘플 CSV 생성 (테스트용)"""
    import pandas as pd

    rows = [
        {"resourceName": "건축설계도_1층평면도.pdf", "Content-Type": "application/pdf",
         "X-TIKA:content": "1층 평면도 건축물 설계 도면으로서 기둥 배치 및 벽체 위치를 상세히 표시하고 있습니다. 건축 면적 500㎡ 규모의 평면 구성입니다.",
         "category": "DESIGN.ARCH_DWG", "dc:creator": "건축사사무소", "meta:page-count": "3"},
        {"resourceName": "건축설계도_2층평면도.pdf", "Content-Type": "application/pdf",
         "X-TIKA:content": "2층 평면도 설계 도면입니다. 사무실 공간 배치와 통로 계획이 포함되어 있으며 건축 마감 상세가 표기되어 있습니다.",
         "category": "DESIGN.ARCH_DWG", "dc:creator": "건축사사무소", "meta:page-count": "2"},
        {"resourceName": "건축설계도_입면도.pdf", "Content-Type": "application/pdf",
         "X-TIKA:content": "건축물 입면도 설계 도면입니다. 외부 마감재 사양과 창호 위치 및 규격이 상세히 표시되어 있습니다. 건축 외관 디자인 계획서.",
         "category": "DESIGN.ARCH_DWG", "dc:creator": "건축사사무소", "meta:page-count": "4"},

        {"resourceName": "구조설계_기초배근도.pdf", "Content-Type": "application/pdf",
         "X-TIKA:content": "기초 배근 상세도입니다. 철근 배치 간격 및 피복 두께가 명시되어 있으며 구조 계산서 기반으로 설계되었습니다. 구조 안전 검토 완료.",
         "category": "DESIGN.STRUCT_DWG", "dc:creator": "구조기술사사무소", "meta:page-count": "5"},
        {"resourceName": "구조설계_슬래브배근도.pdf", "Content-Type": "application/pdf",
         "X-TIKA:content": "슬래브 배근 상세도 구조 도면입니다. HD13@200 배근 간격으로 설계되었으며 전단 보강 철근이 추가되어 있습니다.",
         "category": "DESIGN.STRUCT_DWG", "dc:creator": "구조기술사사무소", "meta:page-count": "3"},
        {"resourceName": "구조계산서_골조.pdf", "Content-Type": "application/pdf",
         "X-TIKA:content": "골조 구조 계산서입니다. 하중 조합에 따른 부재력 산정 및 단면 검토 결과가 포함되어 있습니다. 구조 안전성 확인.",
         "category": "DESIGN.STRUCT_DWG", "dc:creator": "구조기술사사무소", "meta:page-count": "12"},

        {"resourceName": "콘크리트공사_시방서.pdf", "Content-Type": "application/pdf",
         "X-TIKA:content": "콘크리트 공사 시방서입니다. 재료 규격, 배합 기준, 타설 방법 및 양생 조건이 명시되어 있습니다. KCS 14 20 10 기준 적용.",
         "category": "SPEC.GENERAL_SPEC", "dc:creator": "감리단", "meta:page-count": "25"},
        {"resourceName": "철근공사_시방서.pdf", "Content-Type": "application/pdf",
         "X-TIKA:content": "철근 공사 시방서입니다. 철근 가공, 조립, 이음 및 정착에 관한 시공 기준이 상세히 기술되어 있습니다. 품질 관리 항목 포함.",
         "category": "SPEC.GENERAL_SPEC", "dc:creator": "감리단", "meta:page-count": "18"},
        {"resourceName": "가설공사_시방서.pdf", "Content-Type": "application/pdf",
         "X-TIKA:content": "가설 공사 시방서입니다. 비계 설치, 거푸집 설계, 동바리 규격 등 가설 구조물에 대한 기술 시방 사항을 규정합니다.",
         "category": "SPEC.GENERAL_SPEC", "dc:creator": "감리단", "meta:page-count": "15"},
    ]

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"샘플 Tika CSV 생성: {output_path} ({len(df)}건)")
