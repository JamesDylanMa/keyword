#!/bin/bash
# =====================================================
# [인터넷 연결된 PC에서 실행] 오프라인 패키지 다운로드
# =====================================================
# 이 스크립트는 인터넷이 되는 Ubuntu 22.04 (또는 동일 아키텍처)에서
# 실행하여 wheel 파일을 다운로드합니다.
#
# 사전 조건: Python 3.10, pip 설치
# =====================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DOWNLOAD_DIR="${SCRIPT_DIR}/wheels"
TORCH_DIR="${SCRIPT_DIR}/wheels_torch"
MODEL_DIR="${SCRIPT_DIR}/model_koelectra"

echo "=============================================="
echo "  건설 문서 분류 - 오프라인 패키지 다운로드"
echo "=============================================="
echo "  다운로드 경로: ${DOWNLOAD_DIR}"
echo ""

# ─── 디렉토리 생성 ───
mkdir -p "${DOWNLOAD_DIR}"
mkdir -p "${TORCH_DIR}"
mkdir -p "${MODEL_DIR}"

# ─── 1. Core 패키지 다운로드 ───
echo ""
echo ">>> [1/4] Core 패키지 다운로드 (numpy, pandas, sklearn, pyarrow...)"
pip download \
    --dest "${DOWNLOAD_DIR}" \
    --platform manylinux2014_x86_64 \
    --platform manylinux_2_17_x86_64 \
    --platform linux_x86_64 \
    --python-version 3.10 \
    --only-binary=:all: \
    -r "${SCRIPT_DIR}/requirements_core.txt" \
    2>&1 | tail -5

# 순수 파이썬 패키지 (--no-binary)
pip download \
    --dest "${DOWNLOAD_DIR}" \
    --no-deps \
    charset-normalizer==3.4.4 \
    2>/dev/null || true

echo "  Core 패키지 다운로드 완료"

# ─── 2. Transformer 의존성 다운로드 (torch 제외) ───
echo ""
echo ">>> [2/4] Transformer 의존성 다운로드 (transformers, datasets...)"
pip download \
    --dest "${DOWNLOAD_DIR}" \
    --platform manylinux2014_x86_64 \
    --platform manylinux_2_17_x86_64 \
    --platform linux_x86_64 \
    --python-version 3.10 \
    --only-binary=:all: \
    transformers==4.48.3 \
    datasets==3.3.2 \
    accelerate==1.3.0 \
    safetensors==0.5.3 \
    tokenizers==0.21.1 \
    huggingface-hub==0.28.1 \
    tqdm==4.67.3 \
    filelock==3.20.0 \
    requests==2.32.5 \
    urllib3==2.6.3 \
    certifi==2026.1.4 \
    idna==3.11 \
    packaging==26.0 \
    PyYAML==6.0.3 \
    regex==2026.2.28 \
    fsspec==2025.12.0 \
    typing_extensions==4.15.0 \
    Jinja2==3.0.3 \
    MarkupSafe==2.0.1 \
    sympy==1.14.0 \
    xxhash==3.6.0 \
    dill==0.4.0 \
    multiprocess==0.70.16 \
    2>&1 | tail -5

echo "  Transformer 의존성 다운로드 완료"

# ─── 3. PyTorch CPU 다운로드 (별도 저장 - 크기가 크므로) ───
echo ""
echo ">>> [3/4] PyTorch CPU 다운로드 (~280MB)"
pip download \
    --dest "${TORCH_DIR}" \
    --platform manylinux2014_x86_64 \
    --platform manylinux_2_17_x86_64 \
    --platform linux_x86_64 \
    --python-version 3.10 \
    --only-binary=:all: \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0+cpu \
    2>&1 | tail -5

echo "  PyTorch 다운로드 완료"

# ─── 4. KoELECTRA 모델 다운로드 ───
echo ""
echo ">>> [4/4] KoELECTRA-small 모델 다운로드 (~55MB)"

# huggingface-cli 사용 가능하면
if command -v huggingface-cli &>/dev/null; then
    huggingface-cli download monologg/koelectra-small-v3-discriminator \
        --local-dir "${MODEL_DIR}" \
        --local-dir-use-symlinks False
else
    # 수동 다운로드
    BASE_URL="https://huggingface.co/monologg/koelectra-small-v3-discriminator/resolve/main"
    for f in config.json tokenizer_config.json vocab.txt special_tokens_map.json model.safetensors; do
        echo "  Downloading ${f}..."
        curl -L -o "${MODEL_DIR}/${f}" "${BASE_URL}/${f}" 2>/dev/null
    done
fi

echo "  KoELECTRA 모델 다운로드 완료"

# ─── 크기 확인 ───
echo ""
echo "=============================================="
echo "  다운로드 결과"
echo "=============================================="
echo "  Core + Transformer wheels:"
du -sh "${DOWNLOAD_DIR}" | awk '{print "    " $0}'
echo "  PyTorch wheel:"
du -sh "${TORCH_DIR}" | awk '{print "    " $0}'
echo "  KoELECTRA 모델:"
du -sh "${MODEL_DIR}" | awk '{print "    " $0}'

TOTAL_SIZE=$(du -sc "${DOWNLOAD_DIR}" "${TORCH_DIR}" "${MODEL_DIR}" | tail -1 | awk '{print $1}')
echo ""
echo "  총 크기: $((TOTAL_SIZE / 1024)) MB"
echo "=============================================="

echo ""
echo ">>> 다음 단계: 02_create_packages.sh 실행하여 배포 이미지 생성"
