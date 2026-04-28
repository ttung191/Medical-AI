from enum import Enum

class Tier(Enum):
    TIER_1_INITIAL = "TIER_1_INITIAL"
    TIER_2_SPECIALIST = "TIER_2_SPECIALIST"
    TIER_3_CONSULTANT = "TIER_3_CONSULTANT"

class RiskLevel(Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

class EscalationDecision(Enum):
    ESCALATE = "ESCALATE"
    REJECT = "REJECT"
    COMPLETED = "COMPLETED"

class AgentStatus(Enum):
    IDLE = "IDLE"
    ANALYZING = "ANALYZING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"