"""Motion planners and trajectory audits by motion type."""

from __future__ import annotations

from collections.abc import Callable

from . import ballistic, incline, planar, transition
from .contracts import MotionAuditContext, MotionDerivationContext, MotionPlan


Deriver = Callable[[MotionDerivationContext, MotionPlan], MotionPlan]
Auditor = Callable[[MotionAuditContext], None]


_DERIVERS: dict[str, Deriver] = {
    **{motion: planar.derive for motion in planar.MOTIONS},
    **{motion: ballistic.derive for motion in ballistic.MOTIONS},
    **{motion: incline.derive for motion in incline.MOTIONS},
    **{motion: transition.derive for motion in transition.MOTIONS},
}

_AUDITORS: dict[str, Auditor] = {
    **{motion: planar.audit for motion in planar.MOTIONS},
    **{motion: ballistic.audit for motion in ballistic.MOTIONS},
    **{motion: incline.audit for motion in incline.MOTIONS},
    **{motion: transition.audit for motion in transition.MOTIONS},
}


def derive_motion(
    context: MotionDerivationContext, plan: MotionPlan
) -> MotionPlan:
    return _DERIVERS[context.motion](context, plan)


def audit_motion(context: MotionAuditContext) -> None:
    _AUDITORS[context.motion](context)
