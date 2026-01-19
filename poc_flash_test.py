import os
import csv
import time
import google.generativeai as genai

# 환경 변수에서 API 키 가져오기
API_KEY = os.environ.get("GOOGLE_API_KEY")

if not API_KEY:
    print("Error: GOOGLE_API_KEY environment variable is not set.")
    exit(1)

# Gemini 설정
genai.configure(api_key=API_KEY)

# 모델 설정 (Gemini 1.5 Flash)
generation_config = {
    "temperature": 0.0,  # 분류 작업이므로 일관된 결과를 위해 0으로 설정
    "top_p": 1,
    "top_k": 1,
    "max_output_tokens": 5,
}

model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    generation_config=generation_config,
    system_instruction="너는 다이소 AI 라우터다. 입력된 문장이 매장 이용과 관련되면 Y, 아니면 N만 출력해"
)

INPUT_FILE = 'daiso_poc_data.csv'

def process_csv():
    print(f"Reading {INPUT_FILE}...")
    
    rows = []
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)
            rows.append(header)
            data_rows = list(reader)
    except FileNotFoundError:
        print(f"Error: File {INPUT_FILE} not found.")
        return

    # 컬럼 인덱스 찾기
    try:
        idx_utterance = header.index('사용자 발화 (Utterance)')
        idx_gt = header.index('[GT] 정답')
        idx_pred = header.index('[M1] Flash 예측')
        idx_speed = header.index('[M1] 속도(ms)')
        idx_judge = header.index('[M1] 판정')
    except ValueError as e:
        print(f"Error: Required column not found in CSV. {e}")
        return

    total_count = len(data_rows)
    print(f"Total rows to process: {total_count}")

    correct_count = 0

    for i, row in enumerate(data_rows):
        utterance = row[idx_utterance]
        gt = row[idx_gt].strip().upper()
        
        # 빈 행 건너뛰기
        if not utterance:
            continue

        print(f"[{i+1}/{total_count}] Processing: {utterance}")

        # API 호출 및 시간 측정
        start_time = time.time()
        try:
            response = model.generate_content(utterance)
            prediction = response.text.strip().upper()
            
            # 결과 정제 (Y/N만 남기기)
            if 'Y' in prediction:
                prediction = 'Y'
            elif 'N' in prediction:
                prediction = 'N'
            # 그 외의 경우 모델이 뱉은 값 그대로 두거나 예외 처리
            
        except Exception as e:
            print(f"  Error invoking API: {e}")
            prediction = "ERROR"
        
        end_time = time.time()
        duration_ms = int((end_time - start_time) * 1000)

        # 판정 (정답 비교)
        if prediction == gt:
            judge = 'O'
            correct_count += 1
        else:
            judge = 'X'
        
        if prediction == "ERROR":
            judge = 'Error'

        # 결과 저장
        row[idx_pred] = prediction
        row[idx_speed] = str(duration_ms)
        row[idx_judge] = judge

        print(f"  -> Pred: {prediction}, GT: {gt}, Time: {duration_ms}ms, Judge: {judge}")
        
        # API 속도 제한 고려 (무료 티어 429 에러 방지를 위해 2초 대기)
        time.sleep(2)

    # 결과 파일 쓰기
    print(f"\nWriting results to {INPUT_FILE}...")
    with open(INPUT_FILE, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    
    accuracy = (correct_count / total_count) * 100 if total_count > 0 else 0
    print(f"Processing complete. Accuracy: {accuracy:.2f}%")

if __name__ == "__main__":
    process_csv()
