# ml-insurance-predictor
# 의료비 예측 및 생활 습관 개선 분석 서비스

공개 의료비 데이터셋(`insurance.csv`)을 기반으로 머신러닝 회귀 모델을 학습하고, `joblib`로 저장한 모델을 불러와 터미널(CLI)에서 활용할 수 있도록 구현한 과제 프로젝트입니다.

## 1. 프로젝트 개요
- **문제 유형:** 회귀(Regression) — 사용자 입력 특성(나이, 성별, BMI, 자녀 수, 흡연 여부, 지역)을 바탕으로 연간 의료 비용 예측
- **개발 환경:** Python, VS Code, GitHub Copilot
- **모델 저장 및 활용:** `train.py`에서 `GradientBoostingRegressor` 및 `GridSearchCV`를 통해 모델을 학습하고 `insurance_model.joblib`로 저장한 뒤, `app.py`에서 불러와 추론 수행

## 2. 주요 세부 기능 (3가지)
1. **예상 의료비 예측 (`feature_1_predict_medical_cost`)**: 사용자가 입력한 정보를 바탕으로 연간 및 월 환산 예상 의료비를 출력합니다.
2. **생활 습관 개선 비용 절감 시뮬레이션 (`feature_2_simulate_cost_reduction`)**: 비흡연 및 적정 BMI(22.5) 적용 시나리오와 현재 조건을 비교하여 예상 절감액을 계산합니다.
3. **기준 프로필 비교 요약 리포트 (`feature_3_compare_benchmark`)**: 동일한 연령·지역·자녀 조건의 비흡연(BMI 22.0) 기준 프로필과 예상 비용 차이를 요약합니다.

## 3. 실행 방법
```bash
pip install -r requirements.txt
python train.py
python app.py