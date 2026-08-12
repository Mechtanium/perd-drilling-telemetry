"""Deterministic authoritative physical pipe-tally generation."""

from __future__ import annotations

import math

import numpy as np

from .models import PipeJoint, RunPlan


def generate_physical_pipe_tally(
    plan: RunPlan,
    *,
    seed: int,
    required_pipe_length_m: float,
    stand_joint_count: int,
    pipe_length_std_m: float = 0.6,
    maximum_stand_length_m: float | None = None,
) -> tuple[PipeJoint, ...]:
    """Sample one bounded physical tally for the complete rig operation.

    This tally is not a partition of the drilled interval. It is surface
    inventory. Samples are drawn exactly
    once at composition, retain full precision, and are grouped into stands by
    the rig without any nominal-length reconstruction.
    """

    if required_pipe_length_m <= 0.0 or not math.isfinite(required_pipe_length_m):
        raise ValueError("required_pipe_length_m must be finite and positive")
    if stand_joint_count <= 0:
        raise ValueError("stand_joint_count must be positive")
    if pipe_length_std_m < 0.0 or not math.isfinite(pipe_length_std_m):
        raise ValueError("pipe_length_std_m must be finite and non-negative")
    mean_m = plan.pipe_length_m
    minimum_m = max(1.0, 0.75 * mean_m)
    maximum_m = 1.25 * mean_m
    rng = np.random.default_rng(seed)
    joints: list[PipeJoint] = []
    total_m = 0.0
    while total_m + 1.0e-9 < required_pipe_length_m:
        sampled_m = (
            mean_m
            if pipe_length_std_m == 0.0
            else float(rng.normal(mean_m, pipe_length_std_m))
        )
        length_m = min(max(sampled_m, minimum_m), maximum_m)
        number = len(joints) + 1
        position_in_stand = (number - 1) % stand_joint_count
        if maximum_stand_length_m is not None:
            if maximum_stand_length_m <= 0.0:
                raise ValueError("maximum_stand_length_m must be positive")
            current_stand_length_m = (
                sum(joint.joint_length_m for joint in joints[-position_in_stand:])
                if position_in_stand
                else 0.0
            )
            remaining_joint_count = stand_joint_count - position_in_stand - 1
            maximum_for_joint_m = (
                maximum_stand_length_m
                - current_stand_length_m
                - remaining_joint_count * minimum_m
            )
            if maximum_for_joint_m < minimum_m - 1.0e-9:
                raise ValueError(
                    "Pipe-length bounds cannot form a stand within rig block travel"
                )
            length_m = min(length_m, maximum_for_joint_m)
        bottom_m = total_m + length_m
        joints.append(
            PipeJoint(
                well_id=plan.well_id,
                run_id=plan.run_id,
                job_number=plan.job_number,
                section=plan.section,
                joint_number=number,
                joint_length_m=length_m,
                top_md_m=total_m,
                bottom_md_m=bottom_m,
                # The generated operational policy requests one survey after
                # each physical stand, never one impossible request per joint
                # in a multi-joint stand.
                planned_survey=number % stand_joint_count == 0,
                joint_id=f"J-{number:04d}",
                source_classification="SYNTHETIC",
            )
        )
        total_m = bottom_m
    if joints and not joints[-1].planned_survey:
        final = joints[-1]
        joints[-1] = PipeJoint(
            well_id=final.well_id,
            run_id=final.run_id,
            job_number=final.job_number,
            section=final.section,
            joint_number=final.joint_number,
            joint_length_m=final.joint_length_m,
            top_md_m=final.top_md_m,
            bottom_md_m=final.bottom_md_m,
            planned_survey=True,
            joint_id=final.joint_id,
            source_classification=final.source_classification,
        )
    return tuple(joints)
