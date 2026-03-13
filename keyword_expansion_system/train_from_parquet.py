#!/usr/bin/env python3
"""
=============================================================================
통합 학습 파이프라인 (Parquet / CSV / TSV / JSONL)
=============================================================================

사용법:
    # 기본 실행 (sklearn만) — Parquet
    python train_from_parquet.py --data data/docs.parquet

    # Tika 추출 CSV
    python train_from_parquet.py --data data/tika_output.csv

    # CSV + Transformer
    python train_from_parquet.py --data data/tika_output.csv --transformer

    # sklearn + transformer
    python train_from_parquet.py --data data/docs.parquet --transformer

    # 여러 파일 병합 (포맷 혼합 가능)
    python train_from_parquet.py --data "data/*.csv" --transformer
    python train_from_parquet.py --data "data/*.parquet" --transformer

    # 설정 커스터마이즈
    python train_from_parquet.py --data data/docs.csv \
        --text-col "X-TIKA:content" \
        --cat-col doc_type \
        --encoding cp949 \
        --min-docs 10 \
        --epochs 15 \
        --lr 5e-5

=============================================================================
"""

import sys
import os
import json
import time
import argparse
import pickle
import re
import warnings
from pathlib import Path
from collections import Counter

import numpy as np

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.data_loader import TrainingDataLoader, LoaderConfig


# ─── 전처리 ───
STOPWORDS = {"의", "가", "이", "은", "는", "을", "를", "에", "에서", "와", "과",
             "도", "로", "으로", "한", "하는", "된", "하여", "대한", "및", "등"}


def preprocess(text):
    text = re.sub(r"[^\w\s가-힣.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(w for w in text.split() if w not in STOPWORDS and len(w) > 1)


# ─── Sklearn 학습 ───
def train_sklearn(documents, output_dir, cv_folds=5):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import classification_report, accuracy_score, f1_score

    print("\n" + "=" * 60)
    print("  Phase 1: Sklearn (TF-IDF + CalibratedSVC)")
    print("=" * 60)

    texts = [preprocess(d["text"]) for d in documents]
    labels_raw = [d["category"] for d in documents]

    le = LabelEncoder()
    labels = le.fit_transform(labels_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.15, random_state=42, stratify=labels
    )

    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    # GridSearch
    param_grid = {
        "tfidf__max_features": [5000, 10000, 20000, None],
        "tfidf__ngram_range": [(1, 1), (1, 2), (1, 3)],
        "tfidf__sublinear_tf": [True, False],
        "tfidf__min_df": [1, 2],
        "tfidf__max_df": [0.85, 0.9, 1.0],
        "svm__C": [0.1, 0.5, 1.0, 2.0],
    }

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="word")),
        ("svm", LinearSVC(class_weight="balanced", max_iter=5000)),
    ])

    cv = StratifiedKFold(n_splits=min(cv_folds, len(set(y_train))), shuffle=True, random_state=42)

    n_iter = min(80, len(X_train) * 2)
    print(f"  RandomizedSearchCV ({n_iter} iters, {cv.n_splits}-fold)...")

    search = RandomizedSearchCV(
        pipeline, param_grid, n_iter=n_iter, cv=cv,
        scoring="f1_weighted", n_jobs=-1, random_state=42, verbose=0, refit=True,
    )
    start = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - start

    print(f"  Best CV F1: {search.best_score_:.4f} ({elapsed:.1f}s)")

    # Calibrated model
    best_tfidf = {k.replace("tfidf__", ""): v for k, v in search.best_params_.items() if "tfidf__" in k}
    best_svm = {k.replace("svm__", ""): v for k, v in search.best_params_.items() if "svm__" in k}

    cal_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="word", **best_tfidf)),
        ("svm", CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=5000, **best_svm), cv=3)),
    ])
    cal_pipeline.fit(X_train, y_train)

    y_pred = cal_pipeline.predict(X_test)
    y_proba = cal_pipeline.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    avg_conf = float(np.mean(np.max(y_proba, axis=1)))

    print(f"\n  Test Accuracy:  {acc:.2%}")
    print(f"  Test F1:        {f1:.4f}")
    print(f"  Avg Confidence: {avg_conf:.3f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0)}")

    # Save
    model_data = {"pipeline": cal_pipeline, "label_encoder": le,
                  "accuracy": acc, "f1": f1, "best_params": search.best_params_}
    save_path = os.path.join(output_dir, "sklearn_model.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(model_data, f)

    print(f"  Saved: {save_path}")
    return {"accuracy": acc, "f1": f1, "confidence": avg_conf, "model_path": save_path}


# ─── 모델 경로 해석 (로컬/오프라인 우선) ───
def _resolve_model_path(explicit_path=None):
    """
    KoELECTRA 모델 경로를 결정합니다.
    우선순위: 명시적 경로 → 환경변수 → 프로젝트 내 기본 경로 → None(Hub 사용)
    """
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)

    # 환경변수
    env_path = os.environ.get("KOELECTRA_MODEL_PATH")
    if env_path:
        candidates.append(env_path)

    # 프로젝트 내 기본 경로들
    candidates.extend([
        str(PROJECT_ROOT / "models" / "koelectra_base"),
        str(PROJECT_ROOT / "models" / "koelectra-small-v3-discriminator"),
        str(PROJECT_ROOT / "model_koelectra"),
    ])

    for path in candidates:
        if path and os.path.isdir(path):
            config_file = os.path.join(path, "config.json")
            if os.path.exists(config_file):
                return path
    return None


def _load_pretrained_weights(model_source, model_name, torch):
    """
    사전학습 가중치를 로드합니다.
    로컬 경로면 직접 파일에서, 아니면 Hub에서 다운로드합니다.
    """
    if os.path.isdir(model_source):
        # 로컬 디렉토리에서 직접 로드
        safetensors_path = os.path.join(model_source, "model.safetensors")
        bin_path = os.path.join(model_source, "pytorch_model.bin")

        if os.path.exists(safetensors_path):
            import safetensors.torch
            return safetensors.torch.load_file(safetensors_path)
        elif os.path.exists(bin_path):
            return torch.load(bin_path, map_location="cpu")
        else:
            raise FileNotFoundError(
                f"모델 가중치 파일을 찾을 수 없습니다: {model_source}\n"
                f"  model.safetensors 또는 pytorch_model.bin이 필요합니다."
            )
    else:
        # HuggingFace Hub에서 다운로드
        from huggingface_hub import hf_hub_download
        try:
            wf = hf_hub_download(repo_id=model_name, filename="model.safetensors")
            import safetensors.torch
            return safetensors.torch.load_file(wf)
        except Exception:
            wf = hf_hub_download(repo_id=model_name, filename="pytorch_model.bin")
            return torch.load(wf, map_location="cpu")


# ─── Transformer 학습 ───
def train_transformer(documents, output_dir, epochs=15, batch_size=16, lr=8e-5,
                      max_length=128, weight_decay=0.05, label_smoothing=0.1,
                      model_path=None):
    import torch
    from transformers import AutoTokenizer, AutoConfig, ElectraForSequenceClassification, TrainingArguments, Trainer
    from datasets import Dataset
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score, classification_report

    print("\n" + "=" * 60)
    print("  Phase 2: KoELECTRA Transformer")
    print("=" * 60)

    # 모델 경로 결정 (로컬 우선 → HuggingFace Hub)
    MODEL_NAME = "monologg/koelectra-small-v3-discriminator"
    local_model_path = _resolve_model_path(model_path)

    if local_model_path:
        print(f"  모델 소스: 로컬 ({local_model_path})")
    else:
        print(f"  모델 소스: HuggingFace Hub ({MODEL_NAME})")

    model_source = local_model_path or MODEL_NAME

    texts = [d["text"] for d in documents]
    labels = [d["category"] for d in documents]
    unique_labels = sorted(set(labels))
    label2id = {l: i for i, l in enumerate(unique_labels)}
    id2label = {i: l for l, i in label2id.items()}
    encoded = [label2id[l] for l in labels]

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, encoded, test_size=0.15, random_state=42, stratify=encoded
    )

    print(f"  Train: {len(train_texts)}, Test: {len(test_texts)}")
    print(f"  Epochs: {epochs}, LR: {lr}, Batch: {batch_size}")

    # Model with LayerNorm fix
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    config = AutoConfig.from_pretrained(model_source)
    config.num_labels = len(unique_labels)
    config.id2label = id2label
    config.label2id = label2id

    model = ElectraForSequenceClassification(config)

    # 사전학습 가중치 로드 (LayerNorm gamma/beta → weight/bias 변환)
    sd = _load_pretrained_weights(model_source, MODEL_NAME, torch)

    fixed = {}
    for k, v in sd.items():
        nk = k.replace(".gamma", ".weight").replace(".beta", ".bias")
        if "discriminator_predictions" in nk or "position_ids" in nk:
            continue
        fixed[nk] = v
    model.load_state_dict(fixed, strict=False)

    # Dataset
    def make_ds(txts, lbls):
        enc = tokenizer(txts, truncation=True, padding="max_length", max_length=max_length, return_tensors=None)
        enc["labels"] = lbls
        return Dataset.from_dict(enc)

    train_ds = make_ds(train_texts, train_labels)
    test_ds = make_ds(test_texts, test_labels)

    trans_output = os.path.join(output_dir, "transformer_model")
    ckpt_dir = os.path.join(trans_output, "ckpt")
    os.makedirs(trans_output, exist_ok=True)

    args = TrainingArguments(
        output_dir=ckpt_dir, num_train_epochs=epochs,
        per_device_train_batch_size=batch_size, per_device_eval_batch_size=batch_size * 2,
        learning_rate=lr, weight_decay=weight_decay, warmup_steps=20,
        label_smoothing_factor=label_smoothing, eval_strategy="epoch",
        save_strategy="epoch", save_total_limit=1, load_best_model_at_end=False,
        logging_steps=max(1, len(train_texts) // batch_size // 5),
        use_cpu=not torch.cuda.is_available(), fp16=torch.cuda.is_available(),
        dataloader_num_workers=0, report_to="none", seed=42, lr_scheduler_type="cosine",
    )

    def compute_metrics(ep):
        logits, lbls = ep
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(lbls, preds),
                "f1": f1_score(lbls, preds, average="weighted", zero_division=0)}

    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=test_ds, compute_metrics=compute_metrics)

    print(f"\n  Training...")
    start = time.time()
    result = trainer.train()
    elapsed = time.time() - start

    eval_res = trainer.evaluate()
    acc = eval_res.get("eval_accuracy", 0)
    f1_val = eval_res.get("eval_f1", 0)

    print(f"\n  Accuracy:  {acc:.2%}")
    print(f"  F1:        {f1_val:.4f}")
    print(f"  Time:      {elapsed:.1f}s")

    # Detailed report
    pred_out = trainer.predict(test_ds)
    preds = np.argmax(pred_out.predictions, axis=-1)
    print(f"\n{classification_report([id2label[l] for l in test_labels], [id2label[p] for p in preds], zero_division=0)}")

    # Save
    final_dir = os.path.join(trans_output, "final")
    os.makedirs(final_dir, exist_ok=True)
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    with open(os.path.join(final_dir, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump({"label2id": label2id, "id2label": {str(k): v for k, v in id2label.items()}},
                  f, ensure_ascii=False, indent=2)

    # Clean checkpoints
    import shutil
    if os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    print(f"  Saved: {final_dir}")
    return {"accuracy": acc, "f1": f1_val, "time": elapsed, "model_path": final_dir}


# ─── Main ───
def main():
    parser = argparse.ArgumentParser(description="통합 학습 파이프라인 (Parquet/CSV/TSV/JSONL)")
    parser.add_argument("--data", required=True, help="데이터 파일 경로 (.parquet, .csv, .tsv, .jsonl 또는 glob)")
    parser.add_argument("--output", default=str(PROJECT_ROOT / "models"), help="모델 저장 디렉토리")
    parser.add_argument("--text-col", default="text", help="텍스트 컬럼명 (Tika: 'X-TIKA:content')")
    parser.add_argument("--cat-col", default="category", help="카테고리 컬럼명")
    parser.add_argument("--encoding", default="utf-8", help="CSV 인코딩 (utf-8, cp949, euc-kr 등)")
    parser.add_argument("--delimiter", default=None, help="CSV 구분자 (기본: 자동감지)")
    parser.add_argument("--min-docs", type=int, default=5, help="카테고리당 최소 문서 수")
    parser.add_argument("--transformer", action="store_true", help="KoELECTRA 학습 포함")
    parser.add_argument("--epochs", type=int, default=15, help="Transformer epochs")
    parser.add_argument("--lr", type=float, default=8e-5, help="Transformer learning rate")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--max-length", type=int, default=128, help="Max token length")
    parser.add_argument("--model-path", default=None, help="KoELECTRA 로컬 모델 경로 (air-gap용)")

    args = parser.parse_args()

    print("=" * 60)
    print("  건설 문서 분류 - 통합 학습 파이프라인")
    print("=" * 60)

    # 1. 데이터 로드
    config = LoaderConfig(
        text_column=args.text_col,
        category_column=args.cat_col,
        min_docs_per_category=args.min_docs,
        csv_encoding=args.encoding,
        csv_delimiter=args.delimiter,
    )
    loader = TrainingDataLoader(config)
    documents = loader.load(args.data)

    print(f"\n{loader.report.summary()}")

    if len(documents) == 0:
        print("\n  ❌ 유효한 학습 데이터가 없습니다.")
        return

    os.makedirs(args.output, exist_ok=True)

    # 2. Sklearn 학습
    sk_results = train_sklearn(documents, args.output)

    # 3. Transformer 학습 (옵션)
    trans_results = None
    if args.transformer:
        trans_results = train_transformer(
            documents, args.output,
            epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, max_length=args.max_length,
            model_path=args.model_path,
        )

    # 4. 결과 저장
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "data_path": args.data,
        "n_documents": len(documents),
        "n_categories": len(loader.report.category_distribution),
        "sklearn": sk_results,
    }
    if trans_results:
        report["transformer"] = trans_results

    report_path = os.path.join(args.output, "training_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    print(f"\n{'=' * 60}")
    print(f"  ✅ 학습 완료!")
    print(f"  Report: {report_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
