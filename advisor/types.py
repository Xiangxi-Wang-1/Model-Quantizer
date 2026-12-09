from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True)
class Evidence:
    value: float | str | None
    label: Literal["measured", "external", "estimated"]
    source: str
    method: str = ""

    def to_dict(self):
        return asdict(self)
