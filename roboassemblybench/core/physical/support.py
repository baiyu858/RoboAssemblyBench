"""Task-bound physical support, independent of part names and assembly family."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SupportBinding:
    robot: str
    inserting_robot: str
    object: str
    cycle: str
    contact_box_offset: tuple[float, float, float]
    contact_box_scale: tuple[float, float, float]
    max_position_drift: float = 0.003
    max_orientation_drift: float = math.radians(5)

    def __post_init__(self):
        for key in ('robot', 'inserting_robot', 'object', 'cycle'):
            if not isinstance(getattr(self, key), str) or not getattr(self, key).strip():
                raise ValueError(f'SupportBinding.{key} must be a nonempty name')
        if self.robot == self.inserting_robot:
            raise ValueError('Support and insertion require different robots')
        for key in ('contact_box_offset', 'contact_box_scale'):
            value = getattr(self, key)
            if (
                not isinstance(value, (list, tuple))
                or len(value) != 3
                or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value)
            ):
                raise ValueError(f'SupportBinding.{key} must be a finite three-vector')
            if key == 'contact_box_scale' and any(x <= 0 for x in value):
                raise ValueError('Support contact region must have positive dimensions')
            object.__setattr__(self, key, tuple(value))
        for key in ('max_position_drift', 'max_orientation_drift'):
            value = getattr(self, key)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'SupportBinding.{key} must be finite and positive')

    def to_dict(self):
        data = asdict(self)
        for key in ('contact_box_offset', 'contact_box_scale'):
            data[key] = list(data[key])
        return data

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


def phase_support(phase):
    """Read old saved episodes as well as newly compiled generic bindings."""
    return phase.get('support_binding') or phase.get('plumbers_base_support')
