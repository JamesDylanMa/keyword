"""
Transformer 기반 분류기 학습 코드 (KoELECTRA / KoBERT)
======================================================

** 이 파일은 프로덕션 GPU 서버에서 실행하는 학습 코드입니다 **
** 로컬 실행 시 torch, transformers, datasets 설치 필요 **

pip install torch transformers datasets accelerate scikit-learn

모델 선택 가이드:
┌─────────────────────┬──────────┬──────────┬──────────────────┐
│ 모델                 │ 파라미터  │ 추론속도   │ 한국어 성능       │
├─────────────────────┼──────────┼──────────┼──────────────────┤
│ KoELECTRA-base-v3   │ 110M     │ 빠름     │ 매우 우수 (권장)   │
│ KoBERT              │ 92M      │ 빠름     │ 우수              │
│ KR-BERT             │ 110M     │ 보통     │ 우수              │
│ multilingual-BERT   │ 110M     │ 보통     │ 보통              │
│ KoBART              │ 124M     │ 느림     │ 우수 (생성에 강점)  │
└─────────────────────┴──────────┴──────────┴──────────────────┘

학습 데이터 요구사항:
- 최소: 카테고리당 50건, 총 1,700건 (34개 카테고리 × 50)
- 권장: 카테고리당 200건, 총 6,800건
- 최적: 카테고리당 500건, 총 17,000건
- 형식: JSON Lines (.jsonl)
  {"text": "문서 텍스트...", "label": "DESIGN.STRUCT_DWG"}
"""

# =====================================================
# 0. 설치 확인 (실행 시 체크)
# =====================================================
TORCH_AVAILABLE = False
try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        TrainingArguments,
        Trainer,
        EarlyStoppingCallback,
    )
    from datasets import load_dataset, Dataset as HFDataset
    TORCH_AVAILABLE = True
except ImportError:
    pass

import json
import logging
import os
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


# =====================================================
# 1. 학습 데이터 준비
# =====================================================

def prepare_training_data(
    documents: list[dict],
    output_dir: str = "./data/train",
    test_ratio: float = 0.15,
    val_ratio: float = 0.15,
):
    """
    인간 검증 완료 문서를 train/val/test JSONL로 분할 저장합니다.

    Parameters
    ----------
    documents : list[dict]
        각 문서: {extracted_text, human_verified_category}
    output_dir : str
        저장 경로
    test_ratio, val_ratio : float
        테스트/검증 비율

    생성 파일:
        output_dir/train.jsonl
        output_dir/val.jsonl
        output_dir/test.jsonl
        output_dir/label_map.json
    """
    import random
    random.seed(42)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 카테고리별 그룹화
    by_category = {}
    for doc in documents:
        cat = doc["human_verified_category"]
        by_category.setdefault(cat, []).append(doc)

    # 레이블 매핑
    labels = sorted(by_category.keys())
    label_map = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for label, idx in label_map.items()}

    with open(out / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({"label2id": label_map, "id2label": id2label}, f, ensure_ascii=False, indent=2)

    # 분할
    train_data, val_data, test_data = [], [], []

    for cat, docs in by_category.items():
        random.shuffle(docs)
        n = len(docs)
        n_test = max(1, int(n * test_ratio))
        n_val = max(1, int(n * val_ratio))

        test_data.extend(docs[:n_test])
        val_data.extend(docs[n_test:n_test + n_val])
        train_data.extend(docs[n_test + n_val:])

    # JSONL 저장
    for split_name, split_data in [("train", train_data), ("val", val_data), ("test", test_data)]:
        random.shuffle(split_data)
        with open(out / f"{split_name}.jsonl", "w", encoding="utf-8") as f:
            for doc in split_data:
                f.write(json.dumps({
                    "text": doc["extracted_text"],
                    "label": doc["human_verified_category"],
                    "label_id": label_map[doc["human_verified_category"]],
                }, ensure_ascii=False) + "\n")

    stats = {
        "total": len(documents),
        "train": len(train_data),
        "val": len(val_data),
        "test": len(test_data),
        "num_labels": len(labels),
        "labels": labels,
    }

    logger.info(f"데이터 분할 완료: train={stats['train']}, val={stats['val']}, test={stats['test']}")
    return stats


# =====================================================
# 2. Transformer 학습 코드
# =====================================================

def train_transformer(
    data_dir: str = "./data/train",
    model_name: str = "monologg/koelectra-base-v3-discriminator",
    output_dir: str = "./ml_models/saved/koelectra",
    max_length: int = 512,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    num_epochs: int = 10,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
    fp16: bool = True,
    gradient_accumulation_steps: int = 2,
    early_stopping_patience: int = 3,
):
    """
    KoELECTRA (또는 KoBERT) 모델을 건설 문서 분류용으로 파인튜닝합니다.

    Parameters
    ----------
    data_dir : str
        prepare_training_data()로 생성된 데이터 디렉토리
    model_name : str
        사전학습 모델 이름. 선택지:
        - "monologg/koelectra-base-v3-discriminator" (권장)
        - "skt/kobert-base-v1"
        - "snunlp/KR-BERT-char16424"
        - "bert-base-multilingual-cased"
    output_dir : str
        학습된 모델 저장 경로
    max_length : int
        최대 토큰 길이 (건설 문서는 512 권장)
    batch_size : int
        배치 크기 (GPU 메모리에 따라 조절)
        - RTX 3090 24GB: batch_size=32
        - RTX 4090 24GB: batch_size=32
        - A100 40GB: batch_size=64
        - V100 16GB: batch_size=16
    learning_rate : float
        학습률 (2e-5 ~ 5e-5 권장)
    num_epochs : int
        최대 에폭 수 (Early Stopping으로 자동 종료)
    fp16 : bool
        Mixed Precision Training (GPU 메모리 절약)

    Returns
    -------
    dict : 학습 결과 (정확도, 손실 등)

    실행 예시:
    ```python
    # 1. 데이터 준비
    stats = prepare_training_data(documents, "./data/train")

    # 2. 학습 (GPU 서버에서)
    results = train_transformer(
        data_dir="./data/train",
        model_name="monologg/koelectra-base-v3-discriminator",
        output_dir="./models/koelectra-construction",
        batch_size=16,
        num_epochs=10,
    )

    # 3. 추론
    predictor = TransformerPredictor("./models/koelectra-construction")
    result = predictor.predict("3층 구조평면도 배근상세 HD25@200...")
    ```
    """
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch와 Transformers가 필요합니다.\n"
            "설치: pip install torch transformers datasets accelerate"
        )

    data_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # ── 레이블 맵 로드 ──
    with open(data_path / "label_map.json", "r") as f:
        label_info = json.load(f)
    label2id = label_info["label2id"]
    id2label = {int(k): v for k, v in label_info["id2label"].items()}
    num_labels = len(label2id)

    logger.info(f"모델: {model_name}")
    logger.info(f"카테고리: {num_labels}개")
    logger.info(f"데이터: {data_dir}")

    # ── 토크나이저 & 모델 로드 ──
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        problem_type="single_label_classification",
    )

    # ── 데이터셋 로드 ──
    def load_jsonl(filepath):
        texts, labels = [], []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                texts.append(item["text"])
                labels.append(item["label_id"])
        return HFDataset.from_dict({"text": texts, "label": labels})

    train_dataset = load_jsonl(data_path / "train.jsonl")
    val_dataset = load_jsonl(data_path / "val.jsonl")
    test_dataset = load_jsonl(data_path / "test.jsonl")

    # ── 토크나이징 ──
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    train_dataset = train_dataset.map(tokenize_fn, batched=True)
    val_dataset = val_dataset.map(tokenize_fn, batched=True)
    test_dataset = test_dataset.map(tokenize_fn, batched=True)

    # ── 학습 설정 ──
    training_args = TrainingArguments(
        output_dir=str(out_path / "checkpoints"),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        gradient_accumulation_steps=gradient_accumulation_steps,

        # 평가 전략
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,

        # 최적화
        fp16=fp16 and torch.cuda.is_available(),
        dataloader_num_workers=4,

        # 로깅
        logging_dir=str(out_path / "logs"),
        logging_steps=50,
        report_to="none",

        # 저장
        save_total_limit=3,
    )

    # ── 메트릭 함수 ──
    def compute_metrics(eval_pred):
        from sklearn.metrics import accuracy_score, f1_score
        logits, labels = eval_pred
        predictions = logits.argmax(axis=-1)
        return {
            "accuracy": accuracy_score(labels, predictions),
            "f1_macro": f1_score(labels, predictions, average="macro"),
            "f1_weighted": f1_score(labels, predictions, average="weighted"),
        }

    # ── 트레이너 생성 ──
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )

    # ── 학습 실행 ──
    logger.info("=" * 50)
    logger.info("학습 시작")
    logger.info("=" * 50)

    train_result = trainer.train()

    # ── 최종 평가 (테스트 세트) ──
    test_result = trainer.evaluate(test_dataset)
    logger.info(f"테스트 정확도: {test_result.get('eval_accuracy', 'N/A')}")

    # ── 모델 저장 ──
    trainer.save_model(str(out_path / "final"))
    tokenizer.save_pretrained(str(out_path / "final"))

    # 학습 메타데이터 저장
    metadata = {
        "model_name": model_name,
        "num_labels": num_labels,
        "max_length": max_length,
        "train_accuracy": train_result.metrics.get("train_loss"),
        "test_accuracy": test_result.get("eval_accuracy"),
        "test_f1_macro": test_result.get("eval_f1_macro"),
        "trained_at": datetime.now().isoformat(),
        "training_args": {
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "num_epochs": num_epochs,
            "warmup_ratio": warmup_ratio,
        },
    }
    with open(out_path / "training_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info(f"모델 저장 완료: {out_path / 'final'}")
    return metadata


# =====================================================
# 3. 추론기 (학습된 모델로 분류)
# =====================================================

class TransformerPredictor:
    """
    학습된 Transformer 모델로 문서를 분류합니다.

    사용법:
    ```python
    predictor = TransformerPredictor("./models/koelectra-construction/final")
    result = predictor.predict("3층 구조평면도 배근상세...")
    # → {"category": "DESIGN.STRUCT_DWG", "confidence": 0.95}
    ```
    """

    def __init__(self, model_dir: str):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch와 Transformers 필요")

        self.model_dir = Path(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
        self.model.eval()

        # GPU 사용 가능하면 GPU로
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.id2label = self.model.config.id2label

    def predict(self, text: str, max_length: int = 512) -> dict:
        """단일 문서 분류"""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]

        top_k = torch.topk(probs, k=min(3, len(probs)))
        top_candidates = [
            {"category": self.id2label[idx.item()], "confidence": round(prob.item(), 4)}
            for idx, prob in zip(top_k.indices, top_k.values)
        ]

        return {
            "category": top_candidates[0]["category"],
            "confidence": top_candidates[0]["confidence"],
            "top_candidates": top_candidates,
            "method": "ML_TRANSFORMER",
        }

    def predict_batch(self, texts: list[str], batch_size: int = 32) -> list[dict]:
        """배치 추론 (대량 처리)"""
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                max_length=512,
                truncation=True,
                padding=True,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)

            for prob in probs:
                best_idx = prob.argmax().item()
                results.append({
                    "category": self.id2label[best_idx],
                    "confidence": round(prob[best_idx].item(), 4),
                })

        return results


# =====================================================
# 4. 도메인 적응 사전학습 (Domain-Adaptive Pre-training)
# =====================================================

def domain_pretrain(
    corpus_dir: str,
    model_name: str = "monologg/koelectra-base-v3-discriminator",
    output_dir: str = "./ml_models/saved/koelectra-construction-pretrained",
    num_epochs: int = 5,
    batch_size: int = 8,
):
    """
    건설 도메인 코퍼스로 MLM(Masked Language Modeling) 추가 사전학습.

    이 단계를 거치면:
    - "배근", "슬럼프", "양생" 등 건설 전문용어의 토큰 표현이 개선됨
    - 건설 문맥("콘크리트 ___ 후 양생기간")을 모델이 학습
    - 이후 분류 파인튜닝 성능이 3~5% 향상

    corpus_dir 구조:
        corpus_dir/
        ├── spec_texts.txt      # 시방서 텍스트 모음
        ├── contract_texts.txt  # 계약서 텍스트 모음
        ├── safety_texts.txt    # 안전 문서 텍스트 모음
        └── ...
    각 파일은 한 줄에 한 문서 (또는 한 단락).

    실행:
    ```python
    domain_pretrain(
        corpus_dir="./data/construction_corpus",
        model_name="monologg/koelectra-base-v3-discriminator",
        output_dir="./models/koelectra-construction-pretrained",
        num_epochs=5,
    )
    # 이후 이 모델을 train_transformer()의 model_name으로 사용
    train_transformer(
        model_name="./models/koelectra-construction-pretrained",
        ...
    )
    ```
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch와 Transformers 필요")

    from transformers import (
        AutoModelForMaskedLM,
        DataCollatorForLanguageModeling,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)

    # 코퍼스 로드
    corpus_path = Path(corpus_dir)
    all_texts = []
    for txt_file in corpus_path.glob("*.txt"):
        with open(txt_file, "r", encoding="utf-8") as f:
            all_texts.extend([line.strip() for line in f if line.strip()])

    logger.info(f"도메인 코퍼스: {len(all_texts)}건")

    # 데이터셋 생성
    dataset = HFDataset.from_dict({"text": all_texts})

    def tokenize_fn(examples):
        return tokenizer(examples["text"], truncation=True, max_length=512)

    tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])

    # MLM 데이터 콜레이터 (15% 마스킹)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=0.15,
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=5e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        save_strategy="epoch",
        logging_steps=100,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=tokenized,
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    logger.info(f"도메인 사전학습 완료: {output_dir}")


# =====================================================
# 5. 전체 학습 파이프라인 요약
# =====================================================

TRAINING_PIPELINE_GUIDE = """
╔══════════════════════════════════════════════════════════════════╗
║          건설 문서 분류 ML 학습 전체 파이프라인                   ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  Phase 1: 데이터 준비                                            ║
║  ──────────────────                                              ║
║  • 인간 검증 완료 문서 최소 1,700건 (카테고리당 50건)             ║
║  • prepare_training_data()로 train/val/test 분할                ║
║  • label_map.json 자동 생성                                      ║
║                                                                  ║
║  Phase 2: (선택) 도메인 적응 사전학습                             ║
║  ──────────────────────────────                                  ║
║  • 건설 문서 코퍼스(시방서, 보고서 등) 10만건+ 텍스트             ║
║  • domain_pretrain()으로 MLM 추가 학습                           ║
║  • 건설 전문용어 이해도 향상 (3~5% 정확도 개선)                   ║
║  • 소요 시간: A100 기준 2~4시간                                   ║
║                                                                  ║
║  Phase 3: 파인튜닝                                               ║
║  ────────────                                                    ║
║  • train_transformer()로 분류기 학습                             ║
║  • KoELECTRA-base-v3 권장                                        ║
║  • Early Stopping + Best Model 자동 저장                         ║
║  • 소요 시간: A100 기준 30분~1시간 (데이터 규모 의존)             ║
║                                                                  ║
║  Phase 4: 배포                                                   ║
║  ────────                                                        ║
║  • TransformerPredictor로 추론                                   ║
║  • vLLM / TorchServe / Triton으로 서빙                           ║
║  • 키워드 분류기와 Hybrid 결합                                    ║
║                                                                  ║
║  Phase 5: 지속 개선                                              ║
║  ──────────────                                                  ║
║  • 오분류 문서 수집 → 재학습 데이터에 추가                        ║
║  • 주기적 재학습 (월 1회 또는 오분류율 5% 초과 시)                ║
║  • Active Learning: 모델이 불확실한 문서 → 인간 검증 우선 배정    ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
"""
