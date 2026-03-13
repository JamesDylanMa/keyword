# 건설 문서 분류 시스템 — Air-gap 설치 가이드

## 개요

Air-gapped (인터넷 미연결) Ubuntu 22.04 서버에 건설 문서 분류 시스템을
설치하기 위한 완전한 오프라인 패키지입니다.

### 패키지 구성

| 파일 | 내용 | 예상 크기 |
|------|------|-----------|
| `pkg1_core.tar.gz` | 프로젝트 코드 + Core wheels (numpy, pandas, sklearn, pyarrow) + apt debs | ~350MB |
| `pkg2_torch_model.tar.gz` | PyTorch CPU wheel + KoELECTRA 사전학습 모델 | ~400MB |

**합계: ~750MB (2GB 미만)**

> sklearn만 사용 시 `pkg1_core.tar.gz`만 필요합니다 (~350MB).

---

## 1단계: 패키지 준비 (인터넷 PC)

인터넷이 연결된 Ubuntu 22.04 (또는 동일 아키텍처 x86_64) 시스템에서 실행합니다.

```bash
cd offline_install/

# 1. wheel + 모델 다운로드
bash 01_download_packages.sh

# 2. 배포 이미지 생성
bash 02_create_packages.sh

# 결과물 확인
ls -lh dist/
#   pkg1_core.tar.gz          ~350MB
#   pkg2_torch_model.tar.gz   ~400MB
#   checksums.sha256
```

### 수동 다운로드 (스크립트 사용 불가 시)

**Core wheels (pip download):**
```bash
mkdir wheels
pip download -d wheels/ --platform manylinux2014_x86_64 \
    --python-version 3.10 --only-binary=:all: \
    numpy==2.2.6 scipy==1.15.3 scikit-learn==1.7.2 \
    pandas==2.3.3 pyarrow==23.0.1
```

**PyTorch CPU:**
```bash
mkdir wheels_torch
pip download -d wheels_torch/ --platform manylinux2014_x86_64 \
    --python-version 3.10 --only-binary=:all: \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0+cpu
```

**KoELECTRA 모델:**
```bash
mkdir model_koelectra
# 방법 1: huggingface-cli
huggingface-cli download monologg/koelectra-small-v3-discriminator \
    --local-dir model_koelectra/

# 방법 2: 수동 다운로드
BASE=https://huggingface.co/monologg/koelectra-small-v3-discriminator/resolve/main
for f in config.json tokenizer_config.json vocab.txt special_tokens_map.json model.safetensors; do
    curl -L -o model_koelectra/$f $BASE/$f
done
```

**apt .deb 패키지:**
```bash
mkdir apt_debs && cd apt_debs
apt-get download python3-pip python3-venv python3-dev \
    python3-setuptools python3-wheel libgomp1 libopenblas-dev
```

---

## 2단계: Air-gap 서버로 전달

USB, SCP (내부망), 또는 물리 미디어로 전달합니다.

```bash
# 체크섬 검증
sha256sum -c checksums.sha256
```

---

## 3단계: Air-gap 서버에서 설치

```bash
# 1. 작업 디렉토리 생성
sudo mkdir -p /opt/doc_classifier
cd /opt/doc_classifier

# 2. 패키지 압축 해제
tar xzf /path/to/pkg1_core.tar.gz
tar xzf /path/to/pkg2_torch_model.tar.gz   # transformer 사용 시

# 3. 자동 설치 실행
bash scripts/03_install_airgap.sh

# 또는 sklearn만 설치
bash scripts/03_install_airgap.sh --sklearn-only
```

### 수동 설치 (스크립트 사용 불가 시)

```bash
# apt 패키지
sudo dpkg -i apt_debs/*.deb
sudo apt-get -f install -y

# 가상환경
python3 -m venv /opt/doc_classifier/venv
source /opt/doc_classifier/venv/bin/activate

# Core 패키지
pip install --no-index --find-links wheels/ \
    numpy scipy scikit-learn pandas pyarrow

# (선택) Transformer 패키지
pip install --no-index --find-links wheels_torch/ torch
pip install --no-index --find-links wheels/ \
    transformers datasets accelerate safetensors tokenizers \
    huggingface-hub tqdm filelock requests PyYAML regex

# 오프라인 모드 설정
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

---

## 4단계: 학습 실행

```bash
# 환경 로드
source /opt/doc_classifier/env.sh

# 프로젝트 디렉토리 이동
cd /opt/doc_classifier/keyword_expansion_system

# === CSV (Tika 추출) 학습 ===
python train_from_parquet.py --data data/tika_output.csv

# === Parquet 학습 ===
python train_from_parquet.py --data data/docs.parquet

# === cp949 인코딩 CSV ===
python train_from_parquet.py --data data/docs.csv --encoding cp949

# === Transformer 포함 학습 ===
python train_from_parquet.py --data data/docs.csv --transformer

# === 로컬 모델 경로 지정 (air-gap) ===
python train_from_parquet.py --data data/docs.csv --transformer \
    --model-path /opt/doc_classifier/model_koelectra

# === 전체 옵션 ===
python train_from_parquet.py \
    --data data/tika_output.csv \
    --text-col "X-TIKA:content" \
    --cat-col category \
    --encoding utf-8 \
    --min-docs 10 \
    --transformer \
    --epochs 20 \
    --lr 8e-5 \
    --batch-size 16 \
    --model-path models/koelectra_base
```

---

## 디렉토리 구조

```
/opt/doc_classifier/
├── venv/                          # Python 가상환경
├── env.sh                         # 환경설정 스크립트
├── model_koelectra/               # KoELECTRA 사전학습 모델
│   ├── config.json
│   ├── vocab.txt
│   ├── tokenizer_config.json
│   └── model.safetensors
├── keyword_expansion_system/      # 프로젝트 코드
│   ├── train_from_parquet.py      # 학습 실행 (메인 진입점)
│   ├── run_hybrid_pipeline.py     # Hybrid 분류기
│   ├── configs/
│   │   └── taxonomy_config.py     # 카테고리/키워드 정의
│   ├── data/
│   │   ├── data_loader.py         # 통합 데이터 로더 (CSV/Parquet/JSONL)
│   │   ├── parquet_loader.py      # (하위호환)
│   │   └── sample_training_data.py
│   ├── ml_models/
│   │   ├── sklearn_classifier.py
│   │   └── transformer_trainer.py
│   └── models/                    # 학습 결과물
│       ├── sklearn_model.pkl
│       └── transformer_tuned/
├── wheels/                        # Python wheel 파일
├── wheels_torch/                  # PyTorch wheel
├── apt_debs/                      # Ubuntu .deb 패키지
└── scripts/                       # 설치 스크립트
```

---

## 환경 요구사항

| 항목 | 최소 | 권장 |
|------|------|------|
| OS | Ubuntu 22.04 LTS | Ubuntu 22.04 LTS |
| Python | 3.10 (기본 포함) | 3.10+ |
| RAM | 4GB (sklearn만) | 8GB+ (transformer) |
| 디스크 | 3GB | 10GB+ |
| CPU | 2코어 | 4코어+ |
| GPU | 불필요 (CPU-only) | 선택사항 |

---

## 문제 해결

### pip3 명령어 없음
```bash
sudo dpkg -i apt_debs/python3-pip*.deb
sudo apt-get -f install -y
```

### python3-venv 없음
```bash
sudo dpkg -i apt_debs/python3-venv*.deb
# 또는 venv 없이 설치
pip3 install --user --no-index --find-links wheels/ numpy
```

### ImportError: libgomp.so.1
```bash
sudo dpkg -i apt_debs/libgomp1*.deb
```

### torch import 오류
```bash
# CPU-only 버전 확인
python3 -c "import torch; print(torch.__version__)"
# 2.6.0+cpu 출력되어야 함
```

### KoELECTRA 모델 로드 실패 (air-gap)
```bash
# 환경변수로 경로 지정
export KOELECTRA_MODEL_PATH=/opt/doc_classifier/model_koelectra

# 또는 CLI 옵션
python train_from_parquet.py --data data.csv --transformer \
    --model-path /opt/doc_classifier/model_koelectra

# 모델 파일 확인
ls -la /opt/doc_classifier/model_koelectra/
# config.json, vocab.txt, model.safetensors 등이 있어야 함
```

### CSV 인코딩 오류
```bash
# 인코딩 자동 감지 실패 시 명시적 지정
python train_from_parquet.py --data data.csv --encoding cp949

# 또는 euc-kr
python train_from_parquet.py --data data.csv --encoding euc-kr
```

---

## 패키지 크기 상세

| 구분 | Wheel 크기 | 설치 크기 |
|------|-----------|-----------|
| numpy | ~18MB | ~29MB |
| scipy | ~40MB | ~103MB |
| scikit-learn | ~12MB | ~41MB |
| pandas | ~14MB | ~41MB |
| pyarrow | ~30MB | ~144MB |
| **Core 소계** | **~120MB** | **~360MB** |
| torch (CPU) | ~280MB | ~690MB |
| transformers | ~8MB | ~73MB |
| 기타 HF | ~15MB | ~20MB |
| **Transformer 소계** | **~310MB** | **~790MB** |
| KoELECTRA 모델 | ~55MB | ~55MB |
| **총계** | **~485MB** | **~1.2GB** |

> 배포 이미지(tar.gz): pkg1 ~350MB + pkg2 ~400MB = **~750MB 총합**
