"""Unknown hardware facts stay null; never infer numbers from a product name."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from benchmarks.schema import Nonnegative, Positive


class UserGoal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    use_case: str | None = None
    context_length: int | None = Field(default=None, gt=0)
    priority: Literal["balanced", "speed", "quality", "memory"] | None = None


class HardwareSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hardware_name: str | None = None
    chip: str | None = None
    device_type: Literal["cuda", "metal", "cpu", "rocm"] | None = None
    vram_gb: Nonnegative | None = None
    ram_gb: Positive | None = None
    mem_bandwidth_gbs: Positive | None = None
    unified_memory: bool | None = None
    goal: UserGoal = Field(default_factory=UserGoal)
    cpu_mem_bandwidth_gbs: Positive | None = None
    hardware_tier: str = "user"
    benchmark_protocol: str | None = None
    evidence: dict[str, str] = Field(default_factory=dict)
    clarification_questions: list[str] = Field(default_factory=list)
