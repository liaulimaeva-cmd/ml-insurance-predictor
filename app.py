import os
import joblib
import pandas as pd


MODEL_PATH = "insurance_model.joblib"


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "저장된 모델 파일(insurance_model.joblib)을 찾을 수 없습니다. 먼저 train.py를 실행하세요."
        )
    return joblib.load(MODEL_PATH)


def get_user_profile() -> dict:
    print("\n--- 사용자 정보 입력 ---")
    age = int(input("나이(예: 25): ").strip())
    sex = input("성별(male / female): ").strip().lower()
    bmi = float(input("BMI 지수(예: 24.5): ").strip())
    children = int(input("부양 자녀 수(예: 0): ").strip())
    smoker = input("흡연 여부(yes / no): ").strip().lower()
    region = input("거주 지역(southwest / southeast / northwest / northeast): ").strip().lower()

    return {
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region,
    }


def predict_cost(model, profile: dict) -> float:
    df_input = pd.DataFrame([profile])
    prediction = model.predict(df_input)[0]
    return float(prediction)


# 세부 기능 1: 사용자 입력 기반 예상 비용 예측
def feature_1_predict_medical_cost(model):
    print("\n[기능 1] 사용자 입력 기반 예상 의료비 예측")
    profile = get_user_profile()
    predicted_cost = predict_cost(model, profile)
    print(f"\n예상 연간 의료 비용: ${predicted_cost:,.2f}")
    print(f"예상 월 평균 환산 비용: ${predicted_cost / 12:,.2f}")


# 세부 기능 2: 금연 및 BMI 개선 시나리오 기반 비용 절감 분석
def feature_2_simulate_cost_reduction(model):
    print("\n[기능 2] 생활 습관 개선(금연·BMI 조정) 시나리오 비용 절감 시뮬레이션")
    profile = get_user_profile()
    current_cost = predict_cost(model, profile)

    improved_profile = profile.copy()
    improved_profile["smoker"] = "no"
    if improved_profile["bmi"] > 24.9:
        improved_profile["bmi"] = 22.5

    improved_cost = predict_cost(model, improved_profile)
    savings = current_cost - improved_cost

    print(f"\n현재 조건 예상 비용: ${current_cost:,.2f}")
    print(f"개선 시나리오(비흡연, BMI {improved_profile['bmi']}) 예상 비용: ${improved_cost:,.2f}")
    if savings > 0:
        print(f"예상 연간 절감 가능 금액: ${savings:,.2f}")
    else:
        print("현재 조건에서 추가적인 생활 습관 개선 절감 폭이 크지 않습니다.")


# 세부 기능 3: 연령대/흡연 여부 기준 비교 요약 리포트
def feature_3_compare_benchmark(model):
    print("\n[기능 3] 기준 프로필 대비 비용 비교 및 요약 리포트")
    profile = get_user_profile()
    user_cost = predict_cost(model, profile)

    benchmark_profile = {
        "age": profile["age"],
        "sex": profile["sex"],
        "bmi": 22.0,
        "children": profile["children"],
        "smoker": "no",
        "region": profile["region"],
    }
    benchmark_cost = predict_cost(model, benchmark_profile)
    diff = user_cost - benchmark_cost

    print("\n--- 요약 리포트 ---")
    print(f"입력 프로필 예상 비용: ${user_cost:,.2f}")
    print(f"동일 연령·지역 비흡연(BMI 22.0) 기준 비용: ${benchmark_cost:,.2f}")
    print(f"기준 대비 차이: ${diff:+,.2f}")


def main():
    model = load_model()
    while True:
        print("\n==========================================")
        print("의료비 예측 및 생활 습관 분석 CLI 서비스")
        print("1. 예상 의료비 예측 (세부 기능 1)")
        print("2. 생활 습관 개선 비용 절감 시뮬레이션 (세부 기능 2)")
        print("3. 기준 프로필 비교 요약 리포트 (세부 기능 3)")
        print("0. 종료")
        print("==========================================")

        choice = input("메뉴를 선택하세요: ").strip()
        if choice == "1":
            feature_1_predict_medical_cost(model)
        elif choice == "2":
            feature_2_simulate_cost_reduction(model)
        elif choice == "3":
            feature_3_compare_benchmark(model)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("잘못된 입력입니다. 0부터 3 사이의 숫자를 입력하세요.")


if __name__ == "__main__":
    main()