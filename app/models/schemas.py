from pydantic import BaseModel, ConfigDict
from typing import Optional, List
from app.models.enums import Tier, RiskLevel, EscalationDecision

class SystemState(BaseModel):
    status: str = "active"
    current_tier: Optional[Tier] = None

class PatientCase(BaseModel):
    case_id: Optional[str] = None
    symptoms: str
    medical_history: Optional[str] = ""
    timestamp: Optional[str] = None

class CostMetrics(BaseModel):
    model_config = ConfigDict(protected_namespaces=()) 
    model_name: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost_usd: float = 0.0

class AgentDiagnosis(BaseModel):
    agent_name: str
    role: str
    tier: Tier
    diagnosis_summary: str
    treatment_plan: str
    confidence_score: float
    risk_assessment: RiskLevel = RiskLevel.HIGH
    reasoning: str
    escalation_decision: EscalationDecision = EscalationDecision.ESCALATE 
    # BIẾN MỚI: Bác sĩ tự đề xuất chuyên gia tiếp theo nếu ca bệnh khó
    recommended_next_specialty: Optional[str] = None 
    feedback_to_lower_tier: Optional[str] = None
    metrics: Optional[CostMetrics] = None