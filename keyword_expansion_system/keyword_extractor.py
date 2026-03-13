"""
키워드 추출 엔진 (Keyword Extraction Engine)
=============================================

이 모듈은 인간 검증 완료된 문서 데이터로부터
새로운 키워드 후보를 자동으로 추출합니다.

핵심 알고리즘:
1. TF-IDF: 각 카테고리에서 중요한 단어 추출
2. PMI (Pointwise Mutual Information): 카테고리-단어 간 연관성 측정
3. Category Specificity: 특정 카테고리에서만 나타나는 정도 측정
4. N-gram 분석: 복합 키워드(2~3어절) 추출
"""

import re
import math
import logging
from collections import Counter, defaultdict
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)


# =====================================================
# 1. 한국어 토크나이저 (형태소 분석)
# =====================================================

class KoreanTokenizer:
    """
    건설 도메인에 최적화된 한국어 토크나이저.

    실제 운영 시에는 KoNLPy의 Mecab 또는 Okt를 사용하되,
    여기서는 의존성을 최소화하기 위해 정규식 기반으로 구현합니다.

    Production 권장: Mecab + 건설 사용자 사전
    """

    # 불용어 (건설 문서에서 의미 없는 단어들)
    STOPWORDS = {
        "것", "수", "등", "및", "또는", "이", "가", "을", "를", "에", "의",
        "로", "으로", "에서", "까지", "부터", "와", "과", "도", "만", "은",
        "는", "이다", "하다", "되다", "있다", "없다", "같다", "위", "아래",
        "본", "해당", "관련", "대한", "따른", "통한", "위한", "경우",
        "이상", "이하", "이내", "이후", "이전", "다음", "상기", "하기",
        "제", "항", "조", "호", "절", "장", "편", "부",
        "mm", "cm", "m", "kg", "ton", "mpa", "kn",
    }

    # 건설 전문 복합어 패턴 (분리되면 안 되는 것들)
    COMPOUND_TERMS = [
        "압축강도", "인장강도", "항복강도", "설계기준강도", "배합강도",
        "슬럼프값", "공기량", "물시멘트비",
        "철근배근", "배근간격", "피복두께", "정착길이", "이음길이", "겹침이음",
        "거푸집", "동바리", "비계", "안전난간",
        "콘크리트타설", "양생기간", "양생온도",
        "기성금", "기성율", "출래율", "지체상금",
        "크리티컬패스", "마일스톤", "바차트",
        "안전관리", "안전교육", "안전점검", "위험성평가", "안전대",
        "부적합보고", "시정조치", "예방조치", "재발방지",
        "준공도면", "설계변경", "설계변경서",
        "산출내역", "실행예산", "내역서",
        "시방서", "특별시방서", "일반시방서",
        "품질관리", "품질검사", "품질감사",
    ]

    def __init__(self, use_mecab: bool = False):
        """
        Parameters
        ----------
        use_mecab : bool
            True이면 Mecab 형태소 분석기 사용 (KoNLPy 필요).
            False이면 정규식 기반 토크나이징.
        """
        self.use_mecab = use_mecab
        self.mecab = None

        if use_mecab:
            try:
                from konlpy.tag import Mecab
                self.mecab = Mecab()
                logger.info("Mecab 형태소 분석기 로드 완료")
            except ImportError:
                logger.warning("KoNLPy/Mecab 미설치. 정규식 토크나이저로 대체합니다.")
                self.use_mecab = False

        # 복합어 패턴을 길이 내림차순으로 정렬 (긴 것부터 매칭)
        self.compound_patterns = sorted(self.COMPOUND_TERMS, key=len, reverse=True)

    def tokenize(self, text: str) -> list[str]:
        """
        텍스트를 토큰 리스트로 변환합니다.

        처리 순서:
        1. 복합 전문용어 보호 (분리 방지)
        2. 형태소 분석 또는 정규식 토크나이징
        3. 불용어 제거
        4. 최소 길이 필터 (2글자 이상)
        """
        if not text:
            return []

        text = text.lower().strip()

        # Step 1: 복합 전문용어를 하나의 토큰으로 보호
        protected = {}
        for i, term in enumerate(self.compound_patterns):
            placeholder = f"__COMPOUND_{i}__"
            if term in text:
                protected[placeholder] = term
                text = text.replace(term, f" {placeholder} ")

        # Step 2: 토크나이징
        if self.use_mecab and self.mecab:
            # Mecab으로 명사만 추출
            tokens = self.mecab.nouns(text)
        else:
            # 정규식 기반: 한글 2글자 이상 + 영문 + 숫자조합
            tokens = re.findall(r'[가-힣]{2,}|[a-z]{2,}|[a-z]+[-]?[0-9]+|__COMPOUND_\d+__', text)

        # Step 3: 복합어 복원
        restored_tokens = []
        for token in tokens:
            if token in protected:
                restored_tokens.append(protected[token])
            else:
                restored_tokens.append(token)

        # Step 4: 불용어 제거 + 최소 길이 필터
        filtered = [
            t for t in restored_tokens
            if t not in self.STOPWORDS and len(t) >= 2
        ]

        return filtered

    def extract_ngrams(self, text: str, n: int = 2) -> list[str]:
        """
        N-gram 추출 (복합 키워드 후보 발견용).

        예: "철근 배근 간격 확인" → ["철근_배근", "배근_간격", "간격_확인"]
        """
        tokens = self.tokenize(text)
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngram = "_".join(tokens[i:i+n])
            ngrams.append(ngram)
        return ngrams


# =====================================================
# 2. TF-IDF 기반 키워드 추출기
# =====================================================

class TFIDFKeywordExtractor:
    """
    카테고리별로 TF-IDF 점수가 높은 단어를 추출합니다.

    작동 원리:
    - 각 카테고리의 모든 문서를 하나로 합침 (카테고리별 코퍼스)
    - TF-IDF를 계산하여 특정 카테고리에서 상대적으로 중요한 단어를 찾음
    - 높은 TF-IDF = 해당 카테고리에서 자주 나오면서 다른 카테고리에선 드문 단어
    """

    def __init__(self, tokenizer: KoreanTokenizer):
        self.tokenizer = tokenizer
        self.vectorizer = None
        self.tfidf_matrix = None
        self.feature_names = None
        self.category_labels = None

    def fit(self, documents: list[dict]):
        """
        인간 검증 완료 문서들로 TF-IDF 모델을 학습합니다.

        Parameters
        ----------
        documents : list[dict]
            각 문서는 {'extracted_text': str, 'human_verified_category': str} 포함
        """
        # 카테고리별로 문서 텍스트를 합침
        category_texts = defaultdict(list)
        for doc in documents:
            category = doc["human_verified_category"]
            tokens = self.tokenizer.tokenize(doc["extracted_text"])
            category_texts[category].append(" ".join(tokens))

        # 카테고리별 합산 텍스트
        self.category_labels = sorted(category_texts.keys())
        merged_texts = [
            " ".join(category_texts[cat])
            for cat in self.category_labels
        ]

        # TF-IDF 학습
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            min_df=1,          # 최소 1개 카테고리에서 출현
            max_df=0.8,        # 80% 이상 카테고리에서 출현하면 제외 (일반적인 단어)
            token_pattern=r'[^\s]+',  # 이미 토크나이징 되어있으므로 공백으로 분리
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(merged_texts)
        self.feature_names = self.vectorizer.get_feature_names_out()

        logger.info(f"TF-IDF 학습 완료: {len(self.category_labels)}개 카테고리, "
                     f"{len(self.feature_names)}개 특성")

    def get_top_keywords(self, category: str, top_n: int = 30) -> list[tuple[str, float]]:
        """
        특정 카테고리에서 TF-IDF 점수가 높은 상위 키워드를 반환합니다.

        Returns
        -------
        list[tuple[str, float]]
            (키워드, TF-IDF 점수) 쌍의 리스트
        """
        if category not in self.category_labels:
            logger.warning(f"카테고리 '{category}'를 찾을 수 없습니다.")
            return []

        cat_idx = self.category_labels.index(category)
        scores = self.tfidf_matrix[cat_idx].toarray().flatten()

        # 상위 N개 인덱스
        top_indices = scores.argsort()[-top_n:][::-1]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.feature_names[idx], float(scores[idx])))

        return results

    def get_all_category_keywords(self, top_n: int = 30) -> dict[str, list[tuple[str, float]]]:
        """모든 카테고리의 상위 키워드를 반환합니다."""
        return {
            cat: self.get_top_keywords(cat, top_n)
            for cat in self.category_labels
        }


# =====================================================
# 3. PMI (Pointwise Mutual Information) 분석기
# =====================================================

class PMIAnalyzer:
    """
    PMI(점별 상호정보량)로 키워드-카테고리 간 연관 강도를 측정합니다.

    PMI(word, category) = log2( P(word, category) / (P(word) * P(category)) )

    해석:
    - PMI > 0: 단어와 카테고리가 기대보다 자주 함께 등장 (양의 연관)
    - PMI = 0: 독립 (연관 없음)
    - PMI < 0: 기대보다 덜 함께 등장 (음의 연관)
    - PMI > 2: 강한 양의 연관 → 키워드 후보로 적합

    PMI의 장점:
    - TF-IDF는 "문서 내에서의 중요도"를 측정하지만,
    - PMI는 "카테고리와의 연관 강도"를 직접 측정합니다.
    - 두 지표를 결합하면 더 정확한 키워드를 찾을 수 있습니다.
    """

    def __init__(self, tokenizer: KoreanTokenizer):
        self.tokenizer = tokenizer
        self.word_category_counts = None  # {word: {category: count}}
        self.word_total_counts = None     # {word: total_count}
        self.category_total_counts = None # {category: total_word_count}
        self.total_tokens = 0
        self.doc_count_per_word = None    # {word: 출현 문서 수}
        self.total_docs = 0

    def fit(self, documents: list[dict]):
        """
        문서 데이터로 PMI 계산에 필요한 통계를 수집합니다.
        """
        self.word_category_counts = defaultdict(lambda: defaultdict(int))
        self.word_total_counts = Counter()
        self.category_total_counts = Counter()
        self.doc_count_per_word = defaultdict(set)
        self.total_docs = len(documents)

        for doc in documents:
            category = doc["human_verified_category"]
            tokens = self.tokenizer.tokenize(doc["extracted_text"])
            unique_tokens = set(tokens)

            for token in tokens:
                self.word_category_counts[token][category] += 1
                self.word_total_counts[token] += 1
                self.category_total_counts[category] += 1
                self.total_tokens += 1

            for token in unique_tokens:
                self.doc_count_per_word[token].add(doc["doc_id"])

        logger.info(f"PMI 통계 수집 완료: {len(self.word_total_counts)}개 고유 단어, "
                     f"총 {self.total_tokens}개 토큰")

    def calculate_pmi(self, word: str, category: str) -> float:
        """
        특정 단어와 카테고리 간의 PMI를 계산합니다.

        PMI(w, c) = log2( P(w,c) / (P(w) * P(c)) )
        """
        if self.total_tokens == 0:
            return 0.0

        # P(word, category): 해당 카테고리에서 해당 단어가 출현할 확률
        p_wc = self.word_category_counts[word][category] / self.total_tokens

        # P(word): 전체에서 해당 단어가 출현할 확률
        p_w = self.word_total_counts[word] / self.total_tokens

        # P(category): 전체에서 해당 카테고리의 비율
        p_c = self.category_total_counts[category] / self.total_tokens

        if p_wc == 0 or p_w == 0 or p_c == 0:
            return 0.0

        return math.log2(p_wc / (p_w * p_c))

    def calculate_npmi(self, word: str, category: str) -> float:
        """
        정규화된 PMI (NPMI)를 계산합니다.
        범위가 [-1, 1]로 정규화되어 비교하기 쉽습니다.

        NPMI(w, c) = PMI(w, c) / (-log2(P(w, c)))
        """
        pmi = self.calculate_pmi(word, category)
        p_wc = self.word_category_counts[word][category] / self.total_tokens

        if p_wc <= 0:
            return 0.0

        denominator = -math.log2(p_wc)
        if denominator == 0:
            return 0.0

        return pmi / denominator

    def get_category_specificity(self, word: str, category: str) -> float:
        """
        카테고리 특이도를 계산합니다.

        specificity = 해당 카테고리에서의 출현 비율 / 전체 출현
        1.0에 가까우면: 해당 카테고리에서만 나타나는 단어
        0.0에 가까우면: 여러 카테고리에 골고루 나타나는 단어
        """
        total = self.word_total_counts[word]
        if total == 0:
            return 0.0

        in_category = self.word_category_counts[word][category]
        return in_category / total

    def get_top_associated_words(
        self,
        category: str,
        top_n: int = 30,
        min_count: int = 3
    ) -> list[dict]:
        """
        특정 카테고리와 가장 강하게 연관된 단어를 PMI 기준으로 반환합니다.

        Parameters
        ----------
        category : str
            대상 카테고리
        top_n : int
            반환할 상위 키워드 수
        min_count : int
            최소 출현 횟수 (노이즈 제거)

        Returns
        -------
        list[dict]
            각 항목: {word, pmi, npmi, specificity, count, doc_frequency}
        """
        results = []

        for word, count in self.word_total_counts.items():
            # 최소 출현 횟수 필터
            if count < min_count:
                continue

            # 해당 카테고리에서 출현해야 함
            if self.word_category_counts[word][category] == 0:
                continue

            pmi = self.calculate_pmi(word, category)
            npmi = self.calculate_npmi(word, category)
            specificity = self.get_category_specificity(word, category)
            doc_freq = len(self.doc_count_per_word[word])

            results.append({
                "word": word,
                "pmi": round(pmi, 4),
                "npmi": round(npmi, 4),
                "specificity": round(specificity, 4),
                "count": count,
                "category_count": self.word_category_counts[word][category],
                "doc_frequency": doc_freq,
            })

        # PMI 내림차순 정렬
        results.sort(key=lambda x: x["pmi"], reverse=True)
        return results[:top_n]


# =====================================================
# 4. 종합 키워드 추출기 (TF-IDF + PMI 결합)
# =====================================================

class CombinedKeywordExtractor:
    """
    TF-IDF와 PMI를 결합하여 최종 키워드 후보를 선정합니다.

    결합 점수:
    combined_score = α * norm(tfidf) + β * norm(pmi) + γ * specificity

    기본값: α=0.35, β=0.35, γ=0.30
    """

    def __init__(
        self,
        tokenizer: Optional[KoreanTokenizer] = None,
        alpha: float = 0.35,
        beta: float = 0.35,
        gamma: float = 0.30
    ):
        self.tokenizer = tokenizer or KoreanTokenizer()
        self.tfidf_extractor = TFIDFKeywordExtractor(self.tokenizer)
        self.pmi_analyzer = PMIAnalyzer(self.tokenizer)
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        # 학습 완료 여부
        self._fitted = False

    def fit(self, documents: list[dict]):
        """
        인간 검증 완료 문서 데이터로 모든 모델을 학습합니다.

        이 메서드가 "사전학습"의 핵심입니다.
        한 번 학습하면 이후 새 문서가 들어올 때 빠르게 분류할 수 있습니다.
        """
        logger.info(f"키워드 추출기 학습 시작: {len(documents)}건의 검증 완료 문서")

        # TF-IDF 학습
        self.tfidf_extractor.fit(documents)

        # PMI 학습
        self.pmi_analyzer.fit(documents)

        self._fitted = True
        logger.info("키워드 추출기 학습 완료")

    def extract_keyword_candidates(
        self,
        category: str,
        existing_keywords: list[str],
        top_n: int = 50
    ) -> list[dict]:
        """
        특정 카테고리에 대한 새로운 키워드 후보를 추출합니다.

        Parameters
        ----------
        category : str
            대상 카테고리 (예: "DESIGN.STRUCT_DWG")
        existing_keywords : list[str]
            이미 사전에 등록된 키워드 (중복 제거용)
        top_n : int
            반환할 최대 후보 수

        Returns
        -------
        list[dict]
            각 후보: {word, tfidf_score, pmi_score, specificity,
                      combined_score, recommendation}
        """
        if not self._fitted:
            raise RuntimeError("먼저 fit()을 호출하여 학습해야 합니다.")

        existing_set = set(kw.lower() for kw in existing_keywords)

        # TF-IDF 상위 키워드
        tfidf_results = self.tfidf_extractor.get_top_keywords(category, top_n=100)
        tfidf_dict = {word: score for word, score in tfidf_results}

        # PMI 상위 키워드
        pmi_results = self.pmi_analyzer.get_top_associated_words(category, top_n=100)
        pmi_dict = {r["word"]: r for r in pmi_results}

        # 모든 후보 단어 합집합
        all_candidates = set(tfidf_dict.keys()) | set(pmi_dict.keys())

        # 기존 키워드 제외
        new_candidates = all_candidates - existing_set

        # 종합 점수 계산
        scored_candidates = []
        for word in new_candidates:
            tfidf_score = tfidf_dict.get(word, 0.0)
            pmi_info = pmi_dict.get(word, {})
            pmi_score = pmi_info.get("pmi", 0.0)
            specificity = pmi_info.get("specificity", 0.0)
            doc_freq = pmi_info.get("doc_frequency", 0)

            # 정규화
            max_tfidf = max(tfidf_dict.values()) if tfidf_dict else 1.0
            max_pmi = max((r.get("pmi", 0) for r in pmi_dict.values()), default=1.0)

            norm_tfidf = tfidf_score / max_tfidf if max_tfidf > 0 else 0
            norm_pmi = max(0, pmi_score) / max_pmi if max_pmi > 0 else 0

            # 종합 점수
            combined = (
                self.alpha * norm_tfidf +
                self.beta * norm_pmi +
                self.gamma * specificity
            )

            # 추천 레벨 결정
            if combined >= 0.7 and specificity >= 0.6:
                recommendation = "AUTO_APPROVE"  # 자동 승인
            elif combined >= 0.4:
                recommendation = "EXPERT_REVIEW"  # 전문가 검토
            else:
                recommendation = "LOW_PRIORITY"   # 낮은 우선순위

            scored_candidates.append({
                "word": word,
                "tfidf_score": round(tfidf_score, 4),
                "pmi_score": round(pmi_score, 4),
                "specificity": round(specificity, 4),
                "combined_score": round(combined, 4),
                "doc_frequency": doc_freq,
                "recommendation": recommendation,
                "target_category": category,
            })

        # 종합 점수 내림차순 정렬
        scored_candidates.sort(key=lambda x: x["combined_score"], reverse=True)

        return scored_candidates[:top_n]
