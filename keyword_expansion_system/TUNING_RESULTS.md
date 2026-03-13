# 건설 문서 분류 시스템 - 하이퍼파라미터 튜닝 결과

**실행일**: 2026-03-12
**환경**: CPU (PyTorch 2.10.0, Transformers 5.3.0)

---

## Before vs After 비교

| 모델 | 튜닝 전 | 튜닝 후 | 개선폭 |
|------|---------|---------|--------|
| **Sklearn (TF-IDF+SVM)** | 100.00% (CV 97.6%) | 100.00% (CV 100%) | CV↑, Confidence 92.6% |
| **KoELECTRA-small** | **64.71%** | **100.00%** | **+35.29%** |
| **Hybrid (3-Stage + ML)** | **62.00%** | **100.00%** | **+38.00%** |

---

## 핵심 튜닝 변경사항

### 1. 데이터 증강 (170건 → 699건)
- 6가지 증강 전략: 템플릿 프리픽스/접미, 부분 텍스트, 문장 셔플, OCR 노이즈, 복합 변형
- 카테고리당 28~60건으로 균형화

### 2. Sklearn GridSearch
- RandomizedSearchCV 100회 반복, 5-fold CV
- **최적 파라미터**: C=0.1, max_features=None, ngram=(1,1), sublinear_tf=True, min_df=1, max_df=0.9
- CalibratedClassifierCV로 확률 추정 추가 → 평균 Confidence 92.6%

### 3. KoELECTRA 튜닝 (가장 큰 개선)
- **LayerNorm Fix**: .gamma/.beta → .weight/.bias 수동 키 매핑 (핵심!)
- **LR**: 3e-5 → **8e-5** (소규모 데이터에 높은 LR 유리)
- **Scheduler**: Linear → **Cosine Annealing**
- **Label Smoothing**: 0 → **0.1** (일반화 향상)
- **Weight Decay**: 0.01 → **0.05** (과적합 방지)
- **Warmup**: ratio → **20 steps**
- **Epochs**: 5-9 → **20**
- Epoch 3에서 100% 달성, 이후 loss 계속 감소 (2.488 → 0.570)

### 4. Hybrid 파이프라인 개선
- Stage A: 혼동되기 쉬운 카테고리(건축/구조) 제거 → 확실한 패턴만 유지
- Stage B: 1등/2등 점수 차이 기반 판단 (차이 < 0.15이면 ML로 위임)
- Stage C: **Sklearn + KoELECTRA 앙상블** (가중치 0.4:0.6)
- BOQ 키워드를 더 구체적으로 변경하여 계약서와의 혼동 해소

---

## 저장된 모델 파일

```
models/
├── sklearn_tuned.pkl              # 튜닝된 Sklearn (GridSearch 최적)
├── sklearn_tuned_results.json
├── transformer_tuned/
│   ├── final/                     # 튜닝된 KoELECTRA-small
│   │   ├── model.safetensors
│   │   ├── config.json
│   │   └── label_map.json
│   └── results.json
├── tuning_report.json
└── final_tuning_report.json
```

---

## 프로덕션 적용 권장사항

### 현재 상태로 즉시 배포 가능한 부분
- Hybrid 3-Stage 파이프라인 (Stage A → B → C ML 앙상블)
- 문서당 처리시간: ~40ms (Stage A/B만 거치면 ~1ms)

### 실 데이터 확보 시 추가 개선
- KoELECTRA-**base** (110M params) + GPU 학습 → 더 높은 일반화
- Domain-Adaptive Pre-training (건설 코퍼스 MLM)
- 실 데이터 1,000건+ 확보 시 증강 비율 줄이고 원본 비중 확대
- 교차검증 기반 자동 재학습 파이프라인 구축
