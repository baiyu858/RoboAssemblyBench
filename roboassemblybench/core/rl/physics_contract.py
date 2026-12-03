"""Require the trained numerical contact policy at deployment."""
import math


def require_physics_contract(task, contract):
    if contract is None:
        return  # Legacy weights predate this recorded contract.
    if set(contract) != {'stabilization_thresholds'}:
        raise ValueError('Unknown insertion physics contract')
    for name, expected in contract['stabilization_thresholds'].items():
        value = task._object_prims[name].GetAttribute('physxRigidBody:stabilizationThreshold').Get()
        if value is None or not math.isclose(float(value), expected, rel_tol=1e-6, abs_tol=1e-10):
            raise ValueError(f'{name}: runtime stabilization {value} differs from trained value {expected}')
