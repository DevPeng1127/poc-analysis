import pandas as pd
import time
import torch
from transformers import pipeline

# CSV 파일 로드
INPUT_FILE = 'daiso_poc_data.csv'

try:
    df = pd.read_csv(INPUT_FILE)
    print(f"Reading {INPUT_FILE}...")

    # 컬럼 타입 설정
    cols_to_fix = ['[M2] KcElec 예측', '[M2] 판정', '[M2] 속도(ms)']
    for col in cols_to_fix:
        if col not in df.columns:
            df[col] = None
        df[col] = df[col].astype('object')

except FileNotFoundError:
    print(f"Error: {INPUT_FILE} not found.")
    exit(1)

# 1. 로컬 모델 설정 (M2)
MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

print(f"Loading Local Model: {MODEL_NAME}...")

device = 0 if torch.cuda.is_available() else -1
print(f"Using Device: {'GPU' if device == 0 else 'CPU'}")

classifier = pipeline(
    "zero-shot-classification",
    model=MODEL_NAME,
    device=device,
    dtype=torch.float32
)

# ==============================================================================
# [Final-Final] N 라벨을 구체적인 '질문 형태'로 변경하여 방어력 극대화
# ==============================================================================

# Group 1: Y (Target) - "매장 안에서 할 법한 질문"
labels_target = [
    "상품 재고 확인 및 위치 찾기",
    "매장 시설, 운영 시간, 결제 방식 문의",
    "생활 문제 해결을 위한 상품 추천"
]

# Group 2: N (Ignore) - "매장 밖에서 할 법한 질문" (질문 형태를 구체적으로 명시)
labels_ignore = [
    "안부 인사 및 사적인 잡담",                 # (안녕, 이름 뭐야)
    "주식, 날씨, 연예인 등 외부 정보에 대한 질문", # (비트코인 얼마야?, 지민 생일 뭐야?)
    "타 브랜드(맥도날드, 편의점)에 대한 질문",    # (맥도날드 가격 알려줘)
    "단순한 불만 토로 및 혼잣말"                 # (아 배 아파, 짜증나)
]

# 전체 후보 라벨
candidate_labels = labels_target + labels_ignore

print("Model Loaded! Starting classification (Merged Labels)...")

total_rows = len(df)
for index, row in df.iterrows():
    utterance = row['사용자 발화 (Utterance)']

    if pd.isna(utterance) or str(utterance).strip() == "":
        continue

    print(f"[{index+1}/{total_rows}] Processing: {utterance}")

    start_time = time.time()

    try:
        output = classifier(utterance, candidate_labels, multi_label=False)
        top_label = output['labels'][0]
        score = output['scores'][0]

        if top_label in labels_target:
            pred = 'Y'
        else:
            pred = 'N'

        end_time = time.time()
        elapsed_ms = round((end_time - start_time) * 1000)

        df.at[index, '[M2] KcElec 예측'] = pred
        df.at[index, '[M2] 속도(ms)'] = elapsed_ms

        gt = row['[GT] 정답']

        if pd.isna(gt):
            judge = ''
        elif str(gt).strip().upper() == str(pred).strip().upper():
            judge = 'O'
        else:
            judge = 'X'

        df.at[index, '[M2] 판정'] = judge

        print(f"  -> Pred: {pred} [{top_label}] ({score:.2f}), GT: {gt}, Judge: {judge}")

    except Exception as e:
        print(f"  Error: {e}")
        df.at[index, '[M2] 판정'] = 'Error'

    if (index + 1) % 10 == 0:
        try:
            df.to_csv(INPUT_FILE, index=False, encoding='utf-8-sig')
        except PermissionError:
            print("⚠️ 저장 실패! 엑셀 켜져 있음.")

try:
    df.to_csv(INPUT_FILE, index=False, encoding='utf-8-sig')
    print("All done! Results saved.")
except PermissionError:
    print("❌ 최종 저장 실패! 엑셀을 꺼주세요.")