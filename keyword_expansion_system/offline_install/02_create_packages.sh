#!/bin/bash
# =====================================================
# [인터넷 연결된 PC에서 실행] 배포 이미지 생성
# =====================================================
# 01_download_packages.sh 실행 후 이 스크립트를 실행합니다.
# 2GB 미만의 tar.gz 이미지 2개를 생성합니다.
#
# 출력:
#   pkg1_core.tar.gz     — 프로젝트 코드 + Core wheels + apt debs (~350MB)
#   pkg2_torch_model.tar.gz — PyTorch wheel + KoELECTRA 모델 (~400MB)
# =====================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
OUTPUT_DIR="${SCRIPT_DIR}/dist"

echo "=============================================="
echo "  배포 이미지 생성"
echo "=============================================="

mkdir -p "${OUTPUT_DIR}"

# ─── apt 패키지 다운로드 (Ubuntu 22.04 시스템 의존성) ───
echo ""
echo ">>> [1/4] apt 패키지 다운로드"
APT_DIR="${SCRIPT_DIR}/apt_debs"
mkdir -p "${APT_DIR}"

# Python3.10은 Ubuntu 22.04 기본 포함이지만, pip/venv가 없을 수 있음
apt-get download \
    python3-pip \
    python3-venv \
    python3-dev \
    python3-setuptools \
    python3-wheel \
    libgomp1 \
    2>/dev/null || echo "  (일부 apt 패키지는 수동 다운로드 필요)"

# 다운로드된 .deb 파일을 APT_DIR로 이동
mv *.deb "${APT_DIR}/" 2>/dev/null || true

echo "  apt 패키지 준비 완료"

# ─── 패키지 1: Core (코드 + wheels + apt) ───
echo ""
echo ">>> [2/4] pkg1_core.tar.gz 생성"

# 임시 스테이징 디렉토리
STAGING="${SCRIPT_DIR}/_staging_pkg1"
rm -rf "${STAGING}"
mkdir -p "${STAGING}/keyword_expansion_system"
mkdir -p "${STAGING}/wheels"
mkdir -p "${STAGING}/apt_debs"
mkdir -p "${STAGING}/scripts"

# 프로젝트 코드 복사 (models 제외 — 학습으로 생성됨)
rsync -a --exclude='models/' --exclude='offline_install/' --exclude='__pycache__' \
    "${PROJECT_DIR}/" "${STAGING}/keyword_expansion_system/"

# Core wheels 복사
cp "${SCRIPT_DIR}/wheels/"*.whl "${STAGING}/wheels/" 2>/dev/null || true
cp "${SCRIPT_DIR}/wheels/"*.tar.gz "${STAGING}/wheels/" 2>/dev/null || true

# apt debs 복사
cp "${APT_DIR}/"*.deb "${STAGING}/apt_debs/" 2>/dev/null || true

# 설치 스크립트 복사
cp "${SCRIPT_DIR}/03_install_airgap.sh" "${STAGING}/scripts/"
cp "${SCRIPT_DIR}/requirements_core.txt" "${STAGING}/scripts/"
cp "${SCRIPT_DIR}/requirements_transformer.txt" "${STAGING}/scripts/"
cp "${SCRIPT_DIR}/apt_packages.txt" "${STAGING}/scripts/" 2>/dev/null || true

# tar.gz 생성
cd "${STAGING}/.."
tar czf "${OUTPUT_DIR}/pkg1_core.tar.gz" -C "${STAGING}" .
rm -rf "${STAGING}"

SIZE1=$(du -sh "${OUTPUT_DIR}/pkg1_core.tar.gz" | awk '{print $1}')
echo "  pkg1_core.tar.gz: ${SIZE1}"

# ─── 패키지 2: PyTorch + KoELECTRA 모델 ───
echo ""
echo ">>> [3/4] pkg2_torch_model.tar.gz 생성"

STAGING="${SCRIPT_DIR}/_staging_pkg2"
rm -rf "${STAGING}"
mkdir -p "${STAGING}/wheels_torch"
mkdir -p "${STAGING}/model_koelectra"

# PyTorch wheel 복사
cp "${SCRIPT_DIR}/wheels_torch/"*.whl "${STAGING}/wheels_torch/" 2>/dev/null || true

# KoELECTRA 모델 복사
cp -r "${SCRIPT_DIR}/model_koelectra/"* "${STAGING}/model_koelectra/"

# tar.gz 생성
cd "${STAGING}/.."
tar czf "${OUTPUT_DIR}/pkg2_torch_model.tar.gz" -C "${STAGING}" .
rm -rf "${STAGING}"

SIZE2=$(du -sh "${OUTPUT_DIR}/pkg2_torch_model.tar.gz" | awk '{print $1}')
echo "  pkg2_torch_model.tar.gz: ${SIZE2}"

# ─── 체크섬 생성 ───
echo ""
echo ">>> [4/4] 체크섬 생성"
cd "${OUTPUT_DIR}"
sha256sum pkg1_core.tar.gz pkg2_torch_model.tar.gz > checksums.sha256
cat checksums.sha256

# ─── 결과 ───
echo ""
echo "=============================================="
echo "  배포 이미지 생성 완료"
echo "=============================================="
echo ""
echo "  ${OUTPUT_DIR}/pkg1_core.tar.gz        ${SIZE1}"
echo "  ${OUTPUT_DIR}/pkg2_torch_model.tar.gz  ${SIZE2}"
echo "  ${OUTPUT_DIR}/checksums.sha256"
echo ""
echo "  이 파일들을 USB 등으로 air-gap 서버에 전달한 후"
echo "  03_install_airgap.sh 를 실행하세요."
echo "=============================================="
