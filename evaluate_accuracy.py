import json
import time
import os
from app.core.orchestrator import Orchestrator

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN VÀ MODEL
# ==========================================
GOLDEN_DATA_PATH = "data/golden_cases.json" 
MODEL_TO_TEST = "models/gemini-2.5-flash"   

def run_evaluation():
    print("="*60)
    print(f"🏥 KHỞI ĐỘNG HỆ THỐNG ĐÁNH GIÁ ĐỘ CHÍNH XÁC (TAO BENCHMARK)")
    print(f"📦 Dữ liệu: {GOLDEN_DATA_PATH}")
    print(f"🤖 Model test: {MODEL_TO_TEST}")
    print("="*60)

    # Đọc file Golden Cases
    if not os.path.exists(GOLDEN_DATA_PATH):
        print(f"❌ Không tìm thấy file {GOLDEN_DATA_PATH}. Vui lòng kiểm tra lại.")
        return

    with open(GOLDEN_DATA_PATH, "r", encoding="utf-8") as f:
        cases = json.load(f)

    total_cases = len(cases)
    if total_cases == 0:
        print("⚠️ File data trống!")
        return

    # Khởi tạo Hệ thống
    orchestrator = Orchestrator(model_name=MODEL_TO_TEST)
    
    # Biến lưu trữ điểm số Metrics
    metrics = {
        "correct_risk": 0,
        "correct_diagnosis": 0,
        "total_time": 0.0,
        "total_cost": 0.0,
        "failed_cases": []
    }

    print(f"🔍 Bắt đầu chấm điểm {total_cases} ca lâm sàng...\n")

    # ==========================================
    # 2. VÒNG LẶP CHẤM ĐIỂM TỪNG CA BỆNH
    # ==========================================
    for i, case in enumerate(cases):
        # 2.1. Trích xuất dữ liệu từ file JSON của bạn
        case_id = case.get("id", f"Case_{i+1}")
        symptoms = case.get("input", "")
        history = case.get("history", "")
        
        expected_result = case.get("expected_result", {})
        expected_risk = expected_result.get("risk_level", "").upper()
        
        # Bắt bài "cái bẫy" từ vựng (MEDIUM -> MODERATE)
        if expected_risk == "MEDIUM":
            expected_risk = "MODERATE"
            
        # Lấy từ khóa chẩn đoán (Nếu không có thì lấy lệnh Action)
        expected_keyword = expected_result.get("diagnosis_keyword", "")
        if not expected_keyword and "action" in expected_result:
            expected_keyword = expected_result.get("action")
            
        expected_keywords = [expected_keyword] if expected_keyword else []

        print(f"\n▶️ Đang xử lý [{case_id}] ({i+1}/{total_cases})...")
        start_time = time.time()

        # 2.2. Chế độ Auto-Retry chống sập API (Thử tối đa 3 lần/ca)
        max_retries = 3
        success = False
        
        for attempt in range(max_retries):
            try:
                # Gọi hệ thống TAO hội chẩn
                result = orchestrator.process_case(symptoms=symptoms, medical_history=history)
                final_diag = result.get("final_diagnosis", {})

                # Xử lý Enum Rủi ro của AI để có thể so sánh chuỗi
                ai_risk_raw = final_diag.get("risk_assessment", "")
                if hasattr(ai_risk_raw, "name"):
                    ai_risk = ai_risk_raw.name.upper()
                else:
                    ai_risk = str(ai_risk_raw).replace("RiskLevel.", "").upper()
                    
                ai_diagnosis_text = final_diag.get("diagnosis_summary", "").lower()

                # --- CHẤM ĐIỂM ---
                # Chấm điểm 1: Mức độ rủi ro (Exact Match)
                risk_match = (ai_risk == expected_risk)
                if risk_match:
                    metrics["correct_risk"] += 1

                # Chấm điểm 2: Chẩn đoán chính (Keyword Match)
                diag_match = any(kw.lower() in ai_diagnosis_text for kw in expected_keywords)
                if diag_match or not expected_keywords: 
                    metrics["correct_diagnosis"] += 1

                # Cộng dồn chi phí & thời gian
                metrics["total_cost"] += result.get("total_cost", 0.0)
                metrics["total_time"] += (time.time() - start_time)

                # Lưu lại log nếu AI đoán sai
                if not risk_match or not diag_match:
                    metrics["failed_cases"].append({
                        "id": case_id,
                        "expected_risk": expected_risk,
                        "ai_risk": ai_risk,
                        "missing_keywords": [kw for kw in expected_keywords if kw.lower() not in ai_diagnosis_text]
                    })
                
                success = True
                break # Thoát vòng lặp retry nếu xử lý thành công
                
            except Exception as e:
                error_msg = str(e).lower()
                # Nếu dính lỗi Rate Limit từ Google API
                if "429" in error_msg or "quota" in error_msg or "exhausted" in error_msg:
                    wait_time = 15 * (attempt + 1)
                    print(f"  ⚠️ API quá tải! Đang đợi {wait_time}s để thử lại (Lần {attempt+1}/{max_retries})...")
                    time.sleep(wait_time)
                else:
                    print(f"  ❌ Lỗi code/hệ thống tại {case_id}: {e}")
                    metrics["failed_cases"].append({"id": case_id, "error": str(e)})
                    break # Lỗi khác (không phải do Rate Limit) thì bỏ qua ca này luôn

        if not success:
            print(f"  ⏭️ Bỏ qua {case_id} do lỗi liên tục.")

        # 2.3. Ép hệ thống nghỉ ngơi (Throttling) giữa các ca bệnh
        if i < total_cases - 1:
            print("⏳ Cho AI 'thở' 10 giây trước ca tiếp theo...")
            time.sleep(10)

    # ==========================================
    # 3. TÍNH TOÁN VÀ IN BÁO CÁO METRICS
    # ==========================================
    accuracy_risk = (metrics["correct_risk"] / total_cases) * 100 if total_cases > 0 else 0
    accuracy_diag = (metrics["correct_diagnosis"] / total_cases) * 100 if total_cases > 0 else 0
    avg_time = metrics["total_time"] / total_cases if total_cases > 0 else 0

    print("\n" + "="*60)
    print("📊 BẢNG KẾT QUẢ ĐÁNH GIÁ (EVALUATION METRICS)")
    print("="*60)
    print(f"✅ Accuracy (Mức độ rủi ro):   {accuracy_risk:.2f}% ({metrics['correct_risk']}/{total_cases})")
    print(f"✅ Accuracy (Chẩn đoán bệnh):  {accuracy_diag:.2f}% ({metrics['correct_diagnosis']}/{total_cases})")
    print(f"⏱️ Thời gian phản hồi TB:       {avg_time:.2f} giây/ca")
    print(f"💰 Tổng chi phí API:           ${metrics['total_cost']:.5f}")
    
    if metrics["failed_cases"]:
        print("\n⚠️ CÁC CA BỆNH CHẨN ĐOÁN SAI/SÓT:")
        for fail in metrics["failed_cases"]:
            if "error" in fail:
                print(f"  - {fail['id']}: Lỗi hệ thống ({fail['error']})")
            else:
                print(f"  - {fail['id']}: Sai Rủi ro (Đoán {fail['ai_risk']}, Chuẩn là {fail['expected_risk']}) | Bỏ sót Keywords: {fail['missing_keywords']}")

if __name__ == "__main__":
    run_evaluation()