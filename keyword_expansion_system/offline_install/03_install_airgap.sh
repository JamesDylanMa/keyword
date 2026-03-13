#!/bin/bash
# =====================================================
# [Air-gap 서버에서 실행] 오프라인 설치 스크립트
# =====================================================
# Ubuntu 22.04 Air-gap 환경에서 실행합니다.
#
# 사전 조건:
#   - Ubuntu 22.04 (Python 3.10 기본 포함)
#   - pkg1_core.tar.gz, pkg2_torch_model.tar.gz 전달 완료
#
# 사용법:
#   # 1. 패키지 압축 해제
#   mkdir -p /opt/doc_classifier && cd /opt/doc_classifier
#   tar xzf /path/to/pkg1_core.tar.gz
#   tar xzf /path/to/pkg2_torch_model.tar.gz
#
#   # 2. 설치 실행
#   bash scripts/03_install_airgap.sh
#
#   # 3. (선택) sklearn만 사용 시
#   bash scripts/03_install_airgap.sh --sklearn-only
# =====================================================

set -e

# ─── 옵션 파싱 ───
SKLEARN_ONLY=false
INSTALL_DIR="/opt/doc_classifier"

while [[ $# -gt 0 ]]; do
    case $1 in
        --sklearn-only)
            SKLEARN_ONLY=true
            shift ;;
        --install-dir)
            INSTALL_DIR="$2"
            shift 2 ;;
        -h|--help)
            echo "사용법: $0 [--sklearn-only] [--install-dir /path]"
            echo ""
            echo "  --sklearn-only    sklearn 모델만 설치 (PyTorch/Transformer 제외)"
            echo "  --install-dir     설치 경로 (기본: /opt/doc_classifier)"
            exit 0 ;;
        *)
            echo "알 수 없는 옵션: $1"
            exit 1 ;;
    esac
done

# ─── 현재 위치 확인 ───
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_DIR="$(dirname "${SCRIPT_DIR}")"

echo "=============================================="
echo "  건설 문서 분류 시스템 - Air-gap 설치"
echo "=============================================="
echo "  설치 경로: ${INSTALL_DIR}"
echo "  모드: $([ "$SKLEARN_ONLY" = true ] && echo 'sklearn만' || echo '전체 (sklearn + transformer)')"
echo "  Python: $(python3 --version 2>&1)"
echo ""

# ─── 1. 시스템 패키지 설치 ───
echo ">>> [1/5] 시스템 패키지 설치"
if [ -d "${BASE_DIR}/apt_debs" ] && [ "$(ls -A ${BASE_DIR}/apt_debs/*.deb 2>/dev/null)" ]; then
    echo "  apt .deb 패키지 설치 중..."
    sudo dpkg -i "${BASE_DIR}/apt_debs/"*.deb 2>/dev/null || true
    sudo apt-get -f install -y 2>/dev/null || true
    echo "  시스템 패키지 설치 완료"
else
    echo "  apt_debs/ 없음 — 시스템 패키지가 이미 설치되어 있다고 가정"
fi

# python3-pip 확인
if ! command -v pip3 &>/dev/null; then
    echo "  pip3가 없습니다. 수동 설치를 시도합니다..."
    if [ -f "${BASE_DIR}/wheels/pip-*.whl" ]; then
        python3 "${BASE_DIR}/wheels/pip-"*.whl/pip install --no-index --find-links "${BASE_DIR}/wheels" pip
    else
        echo "  ❌ pip3를 설치할 수 없습니다. python3-pip를 먼저 설치하세요."
        echo "     apt_debs/ 디렉토리에 python3-pip .deb 파일이 필요합니다."
        exit 1
    fi
fi

# ─── 2. Python 가상환경 생성 ───
echo ""
echo ">>> [2/5] Python 가상환경 생성"
VENV_DIR="${INSTALL_DIR}/venv"

if [ ! -d "${VENV_DIR}" ]; then
    python3 -m venv "${VENV_DIR}" 2>/dev/null || {
        echo "  python3-venv 없음 — venv 없이 설치합니다 (--user 모드)"
        VENV_DIR=""
    }
fi

if [ -n "${VENV_DIR}" ]; then
    source "${VENV_DIR}/bin/activate"
    echo "  가상환경: ${VENV_DIR}"
else
    echo "  가상환경 없이 --user 모드로 설치"
    PIP_EXTRA="--user"
fi

# ─── 3. Core 패키지 설치 ───
echo ""
echo ">>> [3/5] Core 패키지 설치 (numpy, pandas, sklearn, pyarrow...)"

WHEEL_DIR="${BASE_DIR}/wheels"
if [ ! -d "${WHEEL_DIR}" ] || [ -z "$(ls -A ${WHEEL_DIR}/ 2>/dev/null)" ]; then
    echo "  ❌ wheels/ 디렉토리가 없거나 비어있습니다."
    echo "     pkg1_core.tar.gz를 먼저 압축 해제하세요."
    exit 1
fi

pip3 install --no-index --find-links "${WHEEL_DIR}" ${PIP_EXTRA:-} \
    numpy scipy scikit-learn pandas pyarrow joblib threadpoolctl charset-normalizer \
    2>&1 | grep -E "^(Successfully|Requirement|ERROR)" || true

echo "  Core 패키지 설치 완료"

# ─── 4. Transformer 패키지 설치 (선택) ───
if [ "$SKLEARN_ONLY" = false ]; then
    echo ""
    echo ">>> [4/5] Transformer 패키지 설치 (PyTorch, transformers...)"

    TORCH_DIR="${BASE_DIR}/wheels_torch"

    # PyTorch 설치
    if [ -d "${TORCH_DIR}" ] && [ "$(ls -A ${TORCH_DIR}/*.whl 2>/dev/null)" ]; then
        echo "  PyTorch CPU 설치 중..."
        pip3 install --no-index --find-links "${TORCH_DIR}" ${PIP_EXTRA:-} \
            torch \
            2>&1 | grep -E "^(Successfully|Requirement|ERROR)" || true
    else
        echo "  ⚠ wheels_torch/ 없음 — pkg2_torch_model.tar.gz 압축 해제 필요"
        echo "    PyTorch 설치를 건너뜁니다."
    fi

    # HuggingFace 패키지 설치
    pip3 install --no-index --find-links "${WHEEL_DIR}" ${PIP_EXTRA:-} \
        transformers datasets accelerate safetensors tokenizers huggingface-hub \
        tqdm filelock requests urllib3 certifi idna packaging PyYAML regex \
        fsspec typing_extensions Jinja2 MarkupSafe sympy xxhash dill \
        2>&1 | grep -E "^(Successfully|Requirement|ERROR)" || true

    echo "  Transformer 패키지 설치 완료"
else
    echo ""
    echo ">>> [4/5] Transformer 설치 건너뜀 (--sklearn-only)"
fi

# ─── 5. 프로젝트 코드 + 모델 배치 ───
echo ""
echo ">>> [5/5] 프로젝트 코드 배치"

# 프로젝트 코드 복사
PROJECT_DEST="${INSTALL_DIR}/keyword_expansion_system"
if [ -d "${BASE_DIR}/keyword_expansion_system" ]; then
    mkdir -p "${PROJECT_DEST}"
    cp -r "${BASE_DIR}/keyword_expansion_system/"* "${PROJECT_DEST}/"
    echo "  프로젝트 코드: ${PROJECT_DEST}"
else
    echo "  ⚠ keyword_expansion_system/ 없음 — 코드가 이미 배치되어 있다고 가정"
fi

# KoELECTRA 모델 배치
MODEL_SRC="${BASE_DIR}/model_koelectra"
MODEL_DEST="${PROJECT_DEST}/models/koelectra_base"
if [ "$SKLEARN_ONLY" = false ] && [ -d "${MODEL_SRC}" ] && [ "$(ls -A ${MODEL_SRC} 2>/dev/null)" ]; then
    mkdir -p "${MODEL_DEST}"
    cp -r "${MODEL_SRC}/"* "${MODEL_DEST}/"
    echo "  KoELECTRA 모델: ${MODEL_DEST}"

    # 모델 경로를 환경변수로 설정
    echo "export KOELECTRA_MODEL_PATH=${MODEL_DEST}" >> "${INSTALL_DIR}/env.sh"
else
    echo "  KoELECTRA 모델 건너뜀"
fi

# models 디렉토리 생성
mkdir -p "${PROJECT_DEST}/models"

# ─── 환경 설정 파일 생성 ───
cat > "${INSTALL_DIR}/env.sh" << ENVEOF
#!/bin/bash
# 건설 문서 분류 시스템 환경 설정
# source /opt/doc_classifier/env.sh

export DOC_CLASSIFIER_HOME="${INSTALL_DIR}/keyword_expansion_system"
export KOELECTRA_MODEL_PATH="${MODEL_DEST}"

# 가상환경 활성화
if [ -d "${VENV_DIR}" ]; then
    source "${VENV_DIR}/bin/activate"
fi

# HuggingFace 오프라인 모드 (인터넷 접근 차단)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cd "\${DOC_CLASSIFIER_HOME}"
echo "건설 문서 분류 시스템 환경 로드 완료"
echo "  프로젝트: \${DOC_CLASSIFIER_HOME}"
echo "  Python: \$(python3 --version)"
ENVEOF
chmod +x "${INSTALL_DIR}/env.sh"

# ─── 설치 검증 ───
echo ""
echo "=============================================="
echo "  설치 검증"
echo "=============================================="

echo -n "  Python 3.10  ... "
python3 -c "import sys; assert sys.version_info[:2] >= (3, 10)" && echo "OK" || echo "FAIL"

echo -n "  numpy        ... "
python3 -c "import numpy; print(f'OK ({numpy.__version__})')" 2>/dev/null || echo "FAIL"

echo -n "  pandas       ... "
python3 -c "import pandas; print(f'OK ({pandas.__version__})')" 2>/dev/null || echo "FAIL"

echo -n "  pyarrow      ... "
python3 -c "import pyarrow; print(f'OK ({pyarrow.__version__})')" 2>/dev/null || echo "FAIL"

echo -n "  scikit-learn ... "
python3 -c "import sklearn; print(f'OK ({sklearn.__version__})')" 2>/dev/null || echo "FAIL"

if [ "$SKLEARN_ONLY" = false ]; then
    echo -n "  torch        ... "
    python3 -c "import torch; print(f'OK ({torch.__version__})')" 2>/dev/null || echo "FAIL"

    echo -n "  transformers ... "
    python3 -c "import transformers; print(f'OK ({transformers.__version__})')" 2>/dev/null || echo "FAIL"

    echo -n "  KoELECTRA    ... "
    if [ -f "${MODEL_DEST}/config.json" ]; then
        echo "OK (${MODEL_DEST})"
    else
        echo "FAIL (모델 파일 없음)"
    fi
fi

echo ""
echo "=============================================="
echo "  설치 완료!"
echo "=============================================="
echo ""
echo "  사용법:"
echo "    source ${INSTALL_DIR}/env.sh"
echo "    cd ${PROJECT_DEST}"
echo ""
echo "    # Tika CSV로 학습"
echo "    python train_from_parquet.py --data data/tika_output.csv"
echo ""
echo "    # Parquet로 학습"
echo "    python train_from_parquet.py --data data/docs.parquet"
echo ""
echo "    # Transformer 포함 학습"
echo "    python train_from_parquet.py --data data/docs.csv --transformer"
echo "=============================================="
