# 건설 문서 분류 시스템 - 학습 결과 보고서

**실행일**: 2026-03-12
**데이터**: 170건 (원본 34건 + 증강 136건), 13개 카테고리
**환경**: CPU (PyTorch 2.10.0, Transformers 5.3.0)

---

## 1. 모델별 성능 비교

| 모델 | Accuracy | F1 (Weighted) | 학습 시간 | 추론 속도 |
|------|----------|---------------|-----------|-----------|
| **Sklearn (TF-IDF + SVM)** | **100.00%** | **0.976** | 0.4초 | ~1ms/건 |
| KoELECTRA-small (9 epochs) | 64.71% | 0.578 | 329초 | ~20ms/건 |
| Hybrid (3-Stage) | 62.00% | N/A | N/A | ~1ms/건 |

### 분석

**Sklearn이 우세한 이유:**
- 현재 데이터가 170건으로 매우 적어 TF-IDF 기반 키워드 매칭이 효과적
- 증강 데이터가 원본의 패턴을 유지하므로 TF-IDF가 쉽게 분리
- 교차검증(CV) 정확도 97.6%로 일반화 능력도 양호

**KoELECTRA가 낮은 이유:**
- 170건은 딥러닝에 절대적으로 부족 (최소 1,000건 권장)
- koelectra-small (14M params) 사용 - production에서는 base (110M) 권장
- CPU 학습으로 9 epochs만 진행 (GPU 환경에서 20+ epochs 권장)
- LayerNorm 키 매핑 이슈로 사전학습 가중치 일부 손실

---

## 2. 저장된 모델 위치

```
models/
├── sklearn_model.pkl           # Sklearn TF-IDF + CalibratedSVC
├── sklearn_results.json        # Sklearn 평가 결과
├── transformer_model_v2/
│   ├── final/                  # KoELECTRA-small 학습 모델
│   │   ├── model.safetensors
│   │   ├── config.json
│   │   ├── tokenizer_config.json
│   │   └── label_map.json
│   └── results.json
└── training_report.json        # 전체 비교 리포트
```

---

## 3. 프로덕션 배포 권장 사항

### 즉시 배포 가능 (현재 상태)
1. **Sklearn 모델을 Hybrid Stage C에 통합**
2. Stage A (정규식/파일명) → Stage B (키워드 점수) → Stage C (Sklearn ML)
3. 예상 처리 속도: 문서당 1~5ms

### 실 데이터 확보 후 (1,000건+)
1. KoELECTRA-base 모델로 재학습 (GPU 필수)
2. Domain-Adaptive Pre-training (건설 코퍼스 MLM)
3. 10~20 epochs, learning_rate 2e-5~5e-5
4. Deployment Gate Check: Accuracy ≥ 90%, F1 ≥ 0.85

### 재학습 트리거 조건
- 정확도 5% 이상 하락
- 신규 검증 데이터 100건 이상 축적
- 30일 경과

---

## 4. 실행 스크립트

```bash
# Sklearn 학습
python step2_sklearn.py

# KoELECTRA 학습 (GPU 권장)
python step3_transformer_v2.py

# Hybrid 통합 테스트
python run_hybrid_pipeline.py

# 전체 파이프라인 (비교 포함)
python step4_finalize.py
```
