import logging
import time
from typing import Dict, Any
from types import SimpleNamespace

from app.agents.medical_agent import DynamicMedicalAgent
from app.models.enums import Tier, EscalationDecision

logger = logging.getLogger(__name__)

class Orchestrator:
    def __init__(self, model_name: str = "models/gemini-2.5-flash"):
        self.model_name = model_name
        self.history = []
        self.logs = []
        self.total_cost = 0.0
        self.total_tokens = 0

    def log(self, message: str):
        logger.info(message)
        self.logs.append(message)

    def process_case(self, symptoms: str, medical_history: str = "") -> Dict[str, Any]:
        start_time = time.time()
        
        # CHẾ ĐỘ LAZY RECRUITING: Khởi tạo luôn Bác sĩ Triage (Tier 1) thay vì gọi Recruiter
        current_role = "Emergency Triage Physician"
        case = SimpleNamespace(symptoms=symptoms, medical_history=medical_history)
        final_diagnosis = None
        
        # Lịch sử dạng nén (Context Compression) để giảm Token
        compressed_history = ""
        
        tiers_to_run = [Tier.TIER_1_INITIAL, Tier.TIER_2_SPECIALIST, Tier.TIER_3_CONSULTANT]

        for tier in tiers_to_run:
            self.log(f"--- Running {tier.name}: {current_role} ---")
            
            # Gọi Agent xử lý
            agent = DynamicMedicalAgent(
                model_name=self.model_name, 
                tier=tier, 
                role_name=current_role
            )
            
            diagnosis = agent.process_case(case, history=compressed_history)
            self.history.append(diagnosis)
            
            # Nén thông tin cốt lõi để truyền cho tuyến sau (nếu có)
            compressed_history += f"\n[{tier.name} - {current_role}] suspected: '{diagnosis.diagnosis_summary}'. Reason: {diagnosis.reasoning}"
            
            if getattr(diagnosis, 'metrics', None):
                self.total_tokens += (diagnosis.metrics.input_tokens + diagnosis.metrics.output_tokens)
                self.total_cost += diagnosis.metrics.total_cost_usd

            final_diagnosis = diagnosis
            self.log(f"✅ Decision: {diagnosis.escalation_decision.name} | Risk: {diagnosis.risk_assessment.name}")

            # Đánh giá kết quả (Thoát sớm - Fail Fast)
            if diagnosis.escalation_decision == EscalationDecision.COMPLETED:
                self.log("🏁 Consultation Completed early (Saved API Requests).")
                break
            elif diagnosis.escalation_decision == EscalationDecision.REJECT:
                self.log("❌ Consultation Rejected/Failed.")
                break
            else:
                self.log("🔼 Escalating to next tier...")
                # ZERO-SHOT ROUTING: Lấy chức danh bác sĩ do Tier trước đề xuất
                next_role = diagnosis.recommended_next_specialty
                if next_role and next_role.lower() != "none":
                    current_role = next_role
                    self.log(f"🔄 Routing to recommended specialist: {current_role}")
                else:
                    current_role = "Senior Internal Medicine Specialist" # Fallback an toàn
                    self.log("⚠️ No specific routing recommended, falling back to Senior Specialist.")

        end_time = time.time()
        
        final_diag_dict = {}
        if final_diagnosis:
            if hasattr(final_diagnosis, 'model_dump'):
                final_diag_dict = final_diagnosis.model_dump()
            elif hasattr(final_diagnosis, 'dict'):
                final_diag_dict = final_diagnosis.dict()
            else:
                final_diag_dict = final_diagnosis.__dict__
            
        return {
            "final_diagnosis": final_diag_dict,
            "total_time_ms": (end_time - start_time) * 1000,
            "total_cost": self.total_cost,
            "total_tokens": self.total_tokens,
            "logs": self.logs
        }