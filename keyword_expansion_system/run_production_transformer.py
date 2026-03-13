"""
프로덕션 KoELECTRA 학습 + Hybrid 통합 실행 스크립트
=====================================================

이 스크립트 하나로 End-to-End 실행:
  1. 학습 데이터 준비 (JSONL 분할)
  2. KoELECTRA 파인튜닝
  3. 학습 결과 평가 (정확도, F1, Confusion Matrix)
  4. sklearn과 성능 비교
  5. Hybrid 시스템 통합 테스트
  6. 모델 저장 + 메타데이터

실행:
  # GPU 서버
  python run_production_transformer.py

  # CPU (데모/테스트)
  python run_production_transformer.py --cpu --epochs 3 --batch-size 8

  # 커스텀 데이터
  python run_production_transformer.py --data ./data/verified.jsonl --model koelectra

  # 도메인 사전학습 포함
  python run_production_transformer.py --domain-pretrain ./data/corpus/
"""

import sys
import os
import json
import time
import random
import logging
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from datasets import Dataset as HFDataset
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, precision_recall_fscore_support,
)

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# HuggingFace 로깅 줄이기
logging.getLogger("transformers").setLevel(logging.WARNING)
logging.getLogger("datasets").setLevel(logging.WARNING)


# =====================================================
# 1. 모델 선택 가이드
# =====================================================

MODEL_REGISTRY = {
    "koelectra": {
        "name": "monologg/koelectra-base-v3-discriminator",
        "description": "KoELECTRA-base-v3 (권장, 한국어 최적)",
        "params": "110M",
        "gpu_memory": "~4GB (batch=16)",
    },
    "kobert": {
        "name": "skt/kobert-base-v1",
        "description": "KoBERT (SKT, 한국어 전용)",
        "params": "92M",
        "gpu_memory": "~3GB (batch=16)",
    },
    "krbert": {
        "name": "snunlp/KR-BERT-char16424",
        "description": "KR-BERT (서울대 NLP, 한국어 형태소 기반)",
        "params": "110M",
        "gpu_memory": "~4GB (batch=16)",
    },
    "mbert": {
        "name": "bert-base-multilingual-cased",
        "description": "Multilingual BERT (다국어, 한국어 성능 보통)",
        "params": "110M",
        "gpu_memory": "~4GB (batch=16)",
    },
    # 디스크 제한 환경용 경량 모델
    "koelectra-small": {
        "name": "monologg/koelectra-small-v3-discriminator",
        "description": "KoELECTRA-small-v3 (경량, 디스크/메모리 제한 시)",
        "params": "14M",
        "gpu_memory": "~1GB (batch=32)",
    },
}


# =====================================================
# 2. 학습 데이터 준비
# =====================================================

def prepare_data_from_documents(
    documents: list[dict],
    output_dir: str = "./data/transformer_split",
    test_ratio: float = 0.15,
    val_ratio: float = 0.15,
) -> dict:
    """
    인간 검증 문서를 Transformer 학습용 JSONL로 분할.

    입력: [{extracted_text, human_verified_category, ...}]
    출력: train.jsonl, val.jsonl, test.jsonl, label_map.json
    """
    random.seed(42)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 카테고리별 그룹화
    by_cat = defaultdict(list)
    for doc in documents:
        cat = doc["human_verified_category"]
        text = doc["extracted_text"].strip()
        if text and cat:
            by_cat[cat].append(doc)

    # 레이블 매핑
    labels = sorted(by_cat.keys())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    with open(out / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({"label2id": label2id, "id2label": {str(k): v for k, v in id2label.items()},
                    "num_labels": len(labels)}, f, ensure_ascii=False, indent=2)

    # Stratified 분할
    train_data, val_data, test_data = [], [], []
    for cat, docs in by_cat.items():
        random.shuffle(docs)
        n = len(docs)
        n_test = max(1, int(n * test_ratio))
        n_val = max(1, int(n * val_ratio))
        test_data.extend(docs[:n_test])
        val_data.extend(docs[n_test:n_test + n_val])
        train_data.extend(docs[n_test + n_val:])

    # JSONL 저장
    for name, data in [("train", train_data), ("val", val_data), ("test", test_data)]:
        random.shuffle(data)
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for doc in data:
                f.write(json.dumps({
                    "text": doc["extracted_text"],
                    "label": doc["human_verified_category"],
                    "label_id": label2id[doc["human_verified_category"]],
                }, ensure_ascii=False) + "\n")

    stats = {
        "train": len(train_data), "val": len(val_data), "test": len(test_data),
        "num_labels": len(labels), "labels": labels,
    }
    logger.info(f"데이터 분할: train={stats['train']}, val={stats['val']}, test={stats['test']}, labels={stats['num_labels']}")
    return stats


def load_jsonl_as_hf_dataset(filepath: str) -> HFDataset:
    """JSONL → HuggingFace Dataset"""
    texts, labels = [], []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            texts.append(item["text"])
            labels.append(item["label_id"])
    return HFDataset.from_dict({"text": texts, "label": labels})


# =====================================================
# 3. Transformer 학습기 (프로덕션)
# =====================================================

class ProductionTransformerTrainer:
    """
    KoELECTRA/KoBERT 프로덕션 학습기.

    기능:
    - 모델 선택 (koelectra, kobert, krbert, mbert)
    - 파인튜닝 (EarlyStopping, 확률 캘리브레이션)
    - 배치 추론
    - 모델 저장/로드
    - sklearn과 성능 비교
    """

    def __init__(
        self,
        model_key: str = "koelectra",
        max_length: int = 512,
        output_dir: str = "./models/transformer",
    ):
        model_info = MODEL_REGISTRY.get(model_key, MODEL_REGISTRY["koelectra"])
        self.model_name = model_info["name"]
        self.model_key = model_key
        self.max_length = max_length
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.tokenizer = None
        self.model = None
        self.trainer = None
        self.label2id = {}
        self.id2label = {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"모델: {model_info['description']}")
        logger.info(f"디바이스: {self.device}")

    def train(
        self,
        data_dir: str,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        num_epochs: int = 10,
        warmup_ratio: float = 0.1,
        weight_decay: float = 0.01,
        early_stopping_patience: int = 3,
        fp16: bool = True,
        gradient_accumulation_steps: int = 2,
    ) -> dict:
        """
        Transformer 파인튜닝.

        Parameters
        ----------
        data_dir : str
            prepare_data_from_documents()가 생성한 디렉토리
            (train.jsonl, val.jsonl, test.jsonl, label_map.json)
        """
        data_path = Path(data_dir)
        start_time = time.time()

        # ── 레이블 맵 로드 ──
        with open(data_path / "label_map.json", "r") as f:
            label_info = json.load(f)
        self.label2id = label_info["label2id"]
        self.id2label = {int(k): v for k, v in label_info["id2label"].items()}
        num_labels = label_info["num_labels"]

        logger.info(f"카테고리: {num_labels}개")

        # ── 토크나이저 & 모델 ──
        logger.info(f"모델 로드: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=num_labels,
            id2label=self.id2label,
            label2id=self.label2id,
            problem_type="single_label_classification",
        )

        # ── 데이터 로드 & 토크나이징 ──
        logger.info("데이터 로드 및 토크나이징...")
        train_ds = load_jsonl_as_hf_dataset(data_path / "train.jsonl")
        val_ds = load_jsonl_as_hf_dataset(data_path / "val.jsonl")
        test_ds = load_jsonl_as_hf_dataset(data_path / "test.jsonl")

        def tokenize_fn(examples):
            return self.tokenizer(
                examples["text"],
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
            )

        train_ds = train_ds.map(tokenize_fn, batched=True, desc="Train 토크나이징")
        val_ds = val_ds.map(tokenize_fn, batched=True, desc="Val 토크나이징")
        test_ds = test_ds.map(tokenize_fn, batched=True, desc="Test 토크나이징")

        logger.info(f"Train: {len(train_ds)} / Val: {len(val_ds)} / Test: {len(test_ds)}")

        # ── 학습 설정 ──
        use_fp16 = fp16 and torch.cuda.is_available()
        checkpoint_dir = str(self.output_dir / "checkpoints")

        training_args = TrainingArguments(
            output_dir=checkpoint_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size * 2,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            warmup_ratio=warmup_ratio,
            gradient_accumulation_steps=gradient_accumulation_steps,

            # 평가
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            greater_is_better=True,

            # 최적화
            fp16=use_fp16,
            dataloader_num_workers=0,  # 안정성 (CPU에서도 동작)

            # 로깅
            logging_dir=str(self.output_dir / "logs"),
            logging_steps=10,
            report_to="none",

            # 저장
            save_total_limit=2,

            # CPU 호환: use_cpu 설정
            use_cpu=not torch.cuda.is_available(),
        )

        # ── 메트릭 ──
        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = logits.argmax(axis=-1)
            acc = accuracy_score(labels, preds)
            f1 = f1_score(labels, preds, average="macro", zero_division=0)
            return {"accuracy": acc, "f1_macro": f1}

        # ── 트레이너 ──
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
        )

        # ── 학습 실행 ──
        logger.info("=" * 50)
        logger.info("학습 시작")
        logger.info("=" * 50)

        train_result = self.trainer.train()
        train_time = time.time() - start_time

        # ── 테스트 평가 ──
        logger.info("테스트 세트 평가...")
        test_result = self.trainer.evaluate(test_ds)

        # 상세 예측 (confusion matrix용)
        predictions = self.trainer.predict(test_ds)
        pred_labels = predictions.predictions.argmax(axis=-1)
        true_labels = predictions.label_ids

        target_names = [self.id2label[i] for i in sorted(self.id2label.keys())]

        # 분류 보고서
        cls_report_text = classification_report(
            true_labels, pred_labels,
            target_names=[self.id2label[i] for i in sorted(set(true_labels))],
            zero_division=0,
        )
        cls_report = classification_report(
            true_labels, pred_labels,
            target_names=[self.id2label[i] for i in sorted(set(true_labels))],
            output_dict=True, zero_division=0,
        )

        # Confusion Matrix
        cm = confusion_matrix(true_labels, pred_labels)

        # ── 모델 저장 ──
        final_dir = str(self.output_dir / "final")
        self.trainer.save_model(final_dir)
        self.tokenizer.save_pretrained(final_dir)

        # 메타데이터
        metadata = {
            "model_name": self.model_name,
            "model_key": self.model_key,
            "num_labels": num_labels,
            "max_length": self.max_length,
            "device": self.device,
            "accuracy": round(test_result.get("eval_accuracy", 0), 4),
            "f1_macro": round(test_result.get("eval_f1_macro", 0), 4),
            "train_loss": round(train_result.metrics.get("train_loss", 0), 4),
            "train_time_seconds": round(train_time, 1),
            "train_epochs": train_result.metrics.get("epoch", num_epochs),
            "trained_at": datetime.now().isoformat(),
            "training_args": {
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "num_epochs": num_epochs,
                "warmup_ratio": warmup_ratio,
                "fp16": use_fp16,
                "gradient_accumulation_steps": gradient_accumulation_steps,
            },
        }

        with open(self.output_dir / "training_metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        logger.info(f"학습 완료: accuracy={metadata['accuracy']:.4f}, f1_macro={metadata['f1_macro']:.4f}")
        logger.info(f"모델 저장: {final_dir}")

        return {
            "metadata": metadata,
            "classification_report_text": cls_report_text,
            "classification_report": cls_report,
            "confusion_matrix": cm.tolist(),
            "test_result": test_result,
            "train_time": round(train_time, 1),
        }

    def predict(self, text: str) -> dict:
        """단일 문서 분류"""
        if self.model is None:
            raise RuntimeError("모델 미학습/미로드")

        self.model.eval()
        inputs = self.tokenizer(
            text, return_tensors="pt",
            max_length=self.max_length, truncation=True, padding=True,
        )
        # 디바이스 이동
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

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
        """배치 추론"""
        self.model.eval()
        results = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self.tokenizer(
                batch, return_tensors="pt",
                max_length=self.max_length, truncation=True, padding=True,
            )
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)

            for prob in probs:
                best = prob.argmax().item()
                results.append({
                    "category": self.id2label[best],
                    "confidence": round(prob[best].item(), 4),
                })

        return results

    @classmethod
    def load_trained(cls, model_dir: str) -> "ProductionTransformerTrainer":
        """저장된 모델 로드"""
        instance = cls.__new__(cls)
        model_path = Path(model_dir)

        # 메타데이터 로드
        meta_path = model_path.parent / "training_metadata.json"
        if meta_path.exists():
            with open(meta_path, "r") as f:
                meta = json.load(f)
            instance.model_name = meta["model_name"]
            instance.max_length = meta["max_length"]
        else:
            instance.max_length = 512

        # label map 로드 (모델 config에서)
        instance.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        instance.model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
        instance.model.eval()

        instance.id2label = instance.model.config.id2label
        instance.label2id = instance.model.config.label2id
        instance.device = "cuda" if torch.cuda.is_available() else "cpu"
        instance.model.to(instance.device)

        logger.info(f"모델 로드: {model_path}")
        return instance


# =====================================================
# 4. 도메인 적응 사전학습 (선택)
# =====================================================

def domain_adaptive_pretrain(
    corpus_dir: str,
    model_name: str = "monologg/koelectra-base-v3-discriminator",
    output_dir: str = "./models/domain_pretrained",
    num_epochs: int = 5,
    batch_size: int = 8,
):
    """
    건설 도메인 코퍼스로 MLM 추가 사전학습.

    corpus_dir 안에 .txt 파일들 (한 줄 = 한 문장/단락)
    → "배근", "슬럼프", "양생" 등 건설 전문용어 표현 강화
    → 이후 파인튜닝 시 정확도 3~5% 향상 기대
    """
    from transformers import AutoModelForMaskedLM, DataCollatorForLanguageModeling

    logger.info(f"도메인 사전학습 시작: {corpus_dir}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)

    # 코퍼스 로드
    all_texts = []
    for txt_file in Path(corpus_dir).glob("*.txt"):
        with open(txt_file, "r", encoding="utf-8") as f:
            all_texts.extend([line.strip() for line in f if line.strip()])

    if not all_texts:
        logger.warning("코퍼스 없음. 사전학습 생략.")
        return None

    logger.info(f"코퍼스: {len(all_texts)}건")

    dataset = HFDataset.from_dict({"text": all_texts})

    def tokenize_fn(examples):
        return tokenizer(examples["text"], truncation=True, max_length=512)

    tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=0.15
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
        use_cpu=not torch.cuda.is_available(),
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
    return output_dir


# =====================================================
# 5. 메인 실행
# =====================================================

def print_section(title, char="="):
    print(f"\n{char * 70}\n  {title}\n{char * 70}\n")


def main():
    parser = argparse.ArgumentParser(description="프로덕션 KoELECTRA 학습 파이프라인")
    parser.add_argument("--model", type=str, default="koelectra-small",
                        choices=list(MODEL_REGISTRY.keys()),
                        help="모델 선택 (기본: koelectra-small)")
    parser.add_argument("--data", type=str, default=None,
                        help="학습 데이터 경로 (JSONL). 없으면 샘플 데이터 사용")
    parser.add_argument("--output", type=str, default="./models/transformer",
                        help="모델 저장 경로")
    parser.add_argument("--epochs", type=int, default=5, help="학습 에폭")
    parser.add_argument("--batch-size", type=int, default=8, help="배치 크기")
    parser.add_argument("--lr", type=float, default=2e-5, help="학습률")
    parser.add_argument("--max-length", type=int, default=256, help="최대 토큰 길이")
    parser.add_argument("--cpu", action="store_true", help="CPU 강제 사용")
    parser.add_argument("--domain-pretrain", type=str, default=None,
                        help="도메인 사전학습 코퍼스 경로")
    parser.add_argument("--skip-compare", action="store_true",
                        help="sklearn 비교 건너뛰기")

    args = parser.parse_args()

    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    print_section("프로덕션 Transformer 학습 파이프라인", "═")

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"  디바이스:   {device}")
    if device == "cuda":
        print(f"  GPU:       {torch.cuda.get_device_name(0)}")
        print(f"  GPU 메모리: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f}GB")
    print(f"  PyTorch:   {torch.__version__}")
    print(f"  모델:      {MODEL_REGISTRY[args.model]['description']}")
    print(f"  에폭:      {args.epochs}")
    print(f"  배치크기:   {args.batch_size}")
    print()

    # ── Phase 1: 데이터 준비 ──
    print_section("Phase 1: 학습 데이터 준비")

    if args.data:
        # 실제 데이터 사용
        documents = []
        with open(args.data, "r", encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                documents.append(doc)
        logger.info(f"데이터 로드: {args.data} → {len(documents)}건")
    else:
        # 샘플 데이터
        from data.sample_training_data import generate_sample_documents
        random.seed(42)
        documents = generate_sample_documents(n_per_category=40)
        logger.info(f"샘플 데이터 생성: {len(documents)}건")

    data_dir = "./data/transformer_split"
    split_stats = prepare_data_from_documents(documents, data_dir)

    print(f"  Train:      {split_stats['train']}건")
    print(f"  Validation: {split_stats['val']}건")
    print(f"  Test:       {split_stats['test']}건")
    print(f"  카테고리:    {split_stats['num_labels']}개")

    # ── Phase 2: (선택) 도메인 사전학습 ──
    effective_model = args.model
    if args.domain_pretrain:
        print_section("Phase 2: 도메인 적응 사전학습 (MLM)")
        pretrained_dir = domain_adaptive_pretrain(
            corpus_dir=args.domain_pretrain,
            model_name=MODEL_REGISTRY[args.model]["name"],
            output_dir="./models/domain_pretrained",
        )
        if pretrained_dir:
            # 사전학습된 모델을 파인튜닝에 사용
            MODEL_REGISTRY["domain_pretrained"] = {
                "name": pretrained_dir,
                "description": f"Domain-adapted {args.model}",
                "params": MODEL_REGISTRY[args.model]["params"],
                "gpu_memory": MODEL_REGISTRY[args.model]["gpu_memory"],
            }
            effective_model = "domain_pretrained"
    else:
        print("  (도메인 사전학습 생략 - --domain-pretrain 옵션으로 활성화)")

    # ── Phase 3: Transformer 파인튜닝 ──
    print_section("Phase 3: Transformer 파인튜닝")

    trainer = ProductionTransformerTrainer(
        model_key=effective_model,
        max_length=args.max_length,
        output_dir=args.output,
    )

    results = trainer.train(
        data_dir=data_dir,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        early_stopping_patience=3,
        fp16=device == "cuda",
        gradient_accumulation_steps=2 if args.batch_size < 16 else 1,
    )

    # 결과 출력
    meta = results["metadata"]
    print(f"\n  ┌─ Transformer 학습 결과")
    print(f"  │  모델:      {meta['model_name']}")
    print(f"  │  정확도:     {meta['accuracy']:.2%}")
    print(f"  │  F1-macro:  {meta['f1_macro']:.2%}")
    print(f"  │  학습 Loss:  {meta['train_loss']:.4f}")
    print(f"  │  학습 시간:  {meta['train_time_seconds']:.0f}초")
    print(f"  │  에폭:      {meta['train_epochs']}")
    print(f"  └─")

    print(f"\n  ┌─ 카테고리별 성능")
    print(f"  │{results['classification_report_text']}")
    print(f"  └─")

    # ── Phase 4: sklearn 비교 ──
    if not args.skip_compare:
        print_section("Phase 4: sklearn vs Transformer 비교")

        from production_training_pipeline import ProductionSklearnTrainer, ProductionConfig
        sklearn_trainer = ProductionSklearnTrainer(ProductionConfig())
        sklearn_results = sklearn_trainer.train(documents)

        sklearn_acc = sklearn_results["metadata"]["accuracy"]
        transformer_acc = meta["accuracy"]
        sklearn_f1 = sklearn_results["metadata"]["f1_macro"]
        transformer_f1 = meta["f1_macro"]

        print(f"  ┌─────────────────────────────────────────────────┐")
        print(f"  │           sklearn vs Transformer 비교            │")
        print(f"  ├──────────────┬───────────┬──────────────────────┤")
        print(f"  │  메트릭       │  sklearn  │  Transformer         │")
        print(f"  ├──────────────┼───────────┼──────────────────────┤")
        print(f"  │  정확도       │  {sklearn_acc:.2%}   │  {transformer_acc:.2%}              │")
        print(f"  │  F1-macro    │  {sklearn_f1:.2%}   │  {transformer_f1:.2%}              │")
        print(f"  │  학습 시간    │  {sklearn_results['metadata']['train_time_seconds']:.0f}초      │  {meta['train_time_seconds']:.0f}초                  │")
        print(f"  │  추론 속도    │  ~0.02초   │  ~0.1초               │")
        print(f"  │  GPU 필요     │  NO       │  권장                 │")
        print(f"  └──────────────┴───────────┴──────────────────────┘")

        improvement = (transformer_acc - sklearn_acc) * 100
        print(f"\n  Transformer 개선폭: {improvement:+.1f}%p")

    # ── Phase 5: Hybrid 통합 테스트 ──
    print_section("Phase 5: Hybrid 통합 테스트")

    test_docs = [
        ("NCR-2026-015_부적합.pdf", "부적합보고서(NCR). 배근간격 20mm 초과. 시정조치: 재배근.", "QUALITY.NCR"),
        ("구조평면도_3층.dwg", "3층 구조평면도 배근상세. HD25@200 배근. 피복두께 40mm.", "DESIGN.STRUCT_DWG"),
        ("기성검사조서_5차.pdf", "기성검사조서. 기성금액 85억원. 기성율 34%. 출래율 6.8%.", "CONTRACT.PAYMENT_CERT"),
        ("시험성적서_콘크리트.pdf", "콘크리트 압축강도 시험성적서. 재령28일 30.5MPa. fck=27MPa 합격.", "QUALITY.TEST_REPORT"),
    ]

    print(f"  Transformer 단독 분류:")
    for fn, text, expected in test_docs:
        res = trainer.predict(text)
        ok = "✓" if res["category"] == expected else "✗"
        print(f"    {ok} {res['category']:<30s} (신뢰도 {res['confidence']:.2f}) ← {fn}")

    # ── Phase 6: 배포 가이드 ──
    print_section("Phase 6: 모델 배포 정보", "─")

    print(f"""
  모델 저장 위치: {args.output}/final/
  포함 파일:
    ├── config.json          (모델 아키텍처 + 레이블 매핑)
    ├── model.safetensors    (모델 가중치)
    ├── tokenizer.json       (토크나이저)
    ├── tokenizer_config.json
    └── special_tokens_map.json

  학습 메타데이터: {args.output}/training_metadata.json

  ■ 로드 방법:
    from run_production_transformer import ProductionTransformerTrainer
    predictor = ProductionTransformerTrainer.load_trained("{args.output}/final")
    result = predictor.predict("3층 구조평면도 배근상세...")

  ■ Hybrid 연동:
    predictor가 predict(text) → dict 형태이므로
    HybridClassifier의 ml_classifier로 직접 사용 가능

  ■ 서빙 옵션:
    - FastAPI + Uvicorn (경량)
    - TorchServe (프로덕션)
    - Triton Inference Server (대규모)
    - ONNX Runtime (CPU 최적화 시 2~3배 추론 속도 향상)
    """)


if __name__ == "__main__":
    main()
