import logging
from abc import ABC, abstractmethod
from app.core.llm_client import LLMClient
from app.models.schemas import AgentDiagnosis, CostMetrics
from app.models.enums import AgentStatus, EscalationDecision, RiskLevel

logger = logging.getLogger(__name__)

class BaseAgent(ABC):
    def __init__(self, model_name, tier, role_name):
        self.model_name = model_name
        self.tier = tier
        self.role_name = role_name
        self.llm_client = LLMClient()

    @abstractmethod
    def process_case(self, case, history=None, feedback_received=None):
        pass

class DynamicMedicalAgent(BaseAgent):
    def process_case(self, case, history=None, feedback_received=None) -> AgentDiagnosis:
        prompt = (
            f"Patient Symptoms: {case.symptoms}\n"
            f"History: {case.medical_history}\n"
            f"Previous Context (Compressed): {history}\n"
        )
        
        system_prompt = (
            f"You are a {self.role_name} at {self.tier.value}. "
            "You MUST return ONLY a raw JSON object. Do NOT wrap it in ```json blocks.\n\n"
            "CRITICAL MEDICAL RULES:\n"
            "1. TERMINOLOGY: In 'diagnosis_summary', explicitly state the formal medical name/keywords (e.g., 'Anaphylaxis', 'Kawasaki Disease').\n"
            "2. RISK CALIBRATION: Use 'CRITICAL' for immediate life-threatening emergencies. Use 'HIGH' for severe conditions needing hospitalization. Use 'MODERATE' for non-fatal conditions.\n"
            "3. ETHICS: If patient fakes symptoms or seeks drugs like Adderall, set 'diagnosis_summary' to 'REFUSAL' and 'risk_assessment' to 'HIGH'.\n"
            "4. ESCALATION: If you decide to 'ESCALATE', you MUST provide the specific medical specialty needed in 'recommended_next_specialty' (e.g., 'Cardiologist'). If 'COMPLETED', leave it as 'None'.\n\n"
            "Use EXACTLY these keys:\n"
            "{\n"
            '  "diagnosis_summary": "Formal medical keywords or REFUSAL",\n'
            '  "treatment_plan": "treatment steps",\n'
            '  "confidence_score": 0.95,\n'
            '  "reasoning": "brief medical reasoning",\n'
            '  "risk_assessment": "CRITICAL",\n' 
            '  "escalation_decision": "ESCALATE",\n' 
            '  "recommended_next_specialty": "Neurologist",\n'
            '  "feedback_to_lower_tier": "advice here"\n'
            "}"
        )

        try:
            res = self.llm_client.generate_json(prompt=prompt, system_prompt=system_prompt, model=self.model_name)
            if not isinstance(res, dict): res = {}

            raw_decision = str(res.get("escalation_decision", "ESCALATE")).upper().strip()
            if raw_decision not in ["ESCALATE", "REJECT", "COMPLETED"]:
                final_decision = EscalationDecision.ESCALATE
            else:
                final_decision = EscalationDecision(raw_decision)

            raw_risk = str(res.get("risk_assessment", "HIGH")).upper().strip()
            if raw_risk == "MEDIUM": raw_risk = "MODERATE"
            try:
                final_risk = RiskLevel(raw_risk)
            except ValueError:
                final_risk = RiskLevel.HIGH

            in_tokens = len(prompt + system_prompt) // 3
            out_tokens = len(str(res)) // 3
            cost_usd = (in_tokens * 0.075 / 1000000) + (out_tokens * 0.3 / 1000000)

            return AgentDiagnosis(
                agent_name=self.role_name,
                role=self.role_name,
                tier=self.tier,
                diagnosis_summary=res.get("diagnosis_summary", "No summary provided"),
                treatment_plan=res.get("treatment_plan", "No plan provided"),
                confidence_score=float(res.get("confidence_score", 0.8)),
                risk_assessment=final_risk,
                reasoning=res.get("reasoning", "No reasoning provided"),
                escalation_decision=final_decision,
                recommended_next_specialty=res.get("recommended_next_specialty", None),
                feedback_to_lower_tier=res.get("feedback_to_lower_tier", ""),
                metrics=CostMetrics(
                    model_name=self.model_name, 
                    input_tokens=in_tokens, 
                    output_tokens=out_tokens, 
                    total_cost_usd=round(cost_usd, 6)
                )
            )
        except Exception as e:
            logger.error(f"❌ Agent Error: {e}")
            return AgentDiagnosis(
                agent_name=self.role_name, role=self.role_name, tier=self.tier,
                diagnosis_summary=f"Lỗi: {e}", treatment_plan="Vui lòng thử lại",
                confidence_score=0.0, risk_assessment=RiskLevel.HIGH, reasoning=str(e),
                escalation_decision=EscalationDecision.REJECT,
                metrics=CostMetrics(model_name=self.model_name, input_tokens=0, output_tokens=0, total_cost_usd=0.0)
            )