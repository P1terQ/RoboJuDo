from typing import Any

from pydantic import model_validator

from robojudo.config import Config
from robojudo.controller import CtrlCfg
from robojudo.environment import EnvCfg
from robojudo.policy import PolicyCfg
from robojudo.tools.debug_log import DebugCfg


class PipelineCfg(Config):
    pipeline_type: str  # name of the pipeline class
    # ===== Pipeline Config =====
    device: str = "cpu"

    debug: DebugCfg = DebugCfg()

    run_fullspeed: bool = False
    """If True, run the pipeline at full speed, ignoring the desired frequency"""

    do_safety_check: bool = False
    """
    If True, perform safety check after each step.
    We recommend enabling this, however if motion is very aggressive, you may disable it.
    """


class RlPipelineCfg(PipelineCfg):
    pipeline_type: str = "RlPipeline"
    print_command_interval: int = 0
    """Log the policy velocity command every N control steps; zero disables logging."""

    # ===== Pipeline Config =====
    robot: str  # robot name, e.g. "g1"

    env: EnvCfg | Any
    ctrl: list[CtrlCfg | Any] = []
    policy: PolicyCfg | Any


class RlMultiPolicyPipelineCfg(PipelineCfg):
    pipeline_type: str = "RlMultiPolicyPipeline"

    # ===== Pipeline Config =====
    robot: str  # robot name, e.g. "g1"

    env: EnvCfg | Any
    ctrl: list[CtrlCfg | Any] = []

    policies: list[PolicyCfg | Any] = []
    """First policy as init, rest as extra policies, can be switched to"""


class RlLocoMimicPipelineCfg(PipelineCfg):
    pipeline_type: str = "RlLocoMimicPipeline"

    # ===== Pipeline Config =====
    robot: str  # robot name, e.g. "g1"

    env: EnvCfg | Any
    ctrl: list[CtrlCfg | Any] = []

    loco_policy: PolicyCfg | Any
    """LocoMotion policy, as init"""
    mimic_policies: list[PolicyCfg | Any] = []
    """MotionMimic policies, can be switched to"""

    print_mimic_timestep_interval: int = 0
    """If positive, log active mimic policy timestep every N steps in simulation."""

    recoverable_safety_check: bool = False
    """If True, posture safety enters damping instead of shutting down."""

    safety_angle_threshold: float = 1.0
    """Base tilt angle threshold in radians for posture safety."""

    safety_damping_gain: float = 8.0
    """Damping gain used while recoverable posture safety is active."""

    durations_loco_mimic: list[int] = [0, 75, 25]
    """Interpolation durations [start delay, blend, end delay] when switching from loco to mimic."""

    durations_mimic_loco: list[int] = [25, 75, 0]
    """Interpolation durations [start delay, blend, end delay] when switching from mimic to loco."""

    loco_mimic_ready_dof_pos: list[float] | None = None
    """Optional intermediate ready pose before blending to the mimic motion's first frame."""

    durations_loco_ready: list[int] | None = None
    """Optional interpolation durations [start delay, blend, end delay] from loco/current pose to ready pose."""

    durations_ready_mimic: list[int] | None = None
    """Optional interpolation durations [start delay, blend, end delay] from ready pose to mimic first frame."""

    loco_mimic_interpolate_all_dofs: bool = False
    """If True, apply loco-to-mimic interpolation targets to all DoFs, not only override indices."""

    # ===== Loco-held mimic ready Config =====
    mimic_ready_duration_s: float = 0.0
    """If positive, hold locomotion before mimic switch for this many seconds."""

    mimic_ready_zero_loco_command: bool = True
    """If True, command zero velocity to the locomotion policy during the mimic ready phase."""

    mimic_ready_joint_names: list[str] = []
    """Joint names controlled during the mimic ready phase."""

    mimic_ready_dof_pos: list[float] | None = None
    """Ready targets for mimic_ready_joint_names, or a full env DoF target when names are omitted."""

    mimic_ready_policy_prefixes: list[str] = []
    """Only selected mimic policies with these policy_name prefixes use the mimic ready phase. Empty means all."""

    short_motion_policy_prefixes: list[str] = []
    """Selected mimic policies with these policy_name prefixes use short-motion transition durations."""

    short_motion_durations_loco_mimic: list[int] = [0, 0, 0]
    """Interpolation durations for loco-to-mimic when selected mimic policy matches short_motion_policy_prefixes."""

    short_motion_durations_mimic_loco: list[int] = [0, 0, 0]
    """Interpolation durations for mimic-to-loco when current mimic policy matches short_motion_policy_prefixes."""

    # ===== Upper body override Config =====
    upper_dof_num: int = 0
    upper_dof_pos_default: list[float] | None = []
    """Default positions of the upper body DOFs"""
    upper_dof_override_indices: list[int] | None = []
    """Indices of the upper body DOFs to be overridden"""
    hold_loco_override_dofs: bool = True
    """If True, hold override DoFs during normal locomotion, not only transitions."""

    @model_validator(mode="after")
    def check_upper_dof(self):
        if self.upper_dof_pos_default is not None:
            if len(self.upper_dof_pos_default) != self.upper_dof_num:
                raise ValueError(
                    f"Length of upper_dof_pos_default ({len(self.upper_dof_pos_default)}) "
                    f"must be equal to upper_dof_num ({self.upper_dof_num})"
                )
        if self.upper_dof_override_indices is not None:
            for idx in self.upper_dof_override_indices:
                if idx < -self.upper_dof_num or idx >= 0:
                    raise ValueError(
                        f"upper_dof_override_indices contains invalid index {idx}, "
                        f"must be in [-{self.upper_dof_num}, 0)"
                    )
        if self.loco_mimic_ready_dof_pos is not None and len(self.loco_mimic_ready_dof_pos) == 0:
            self.loco_mimic_ready_dof_pos = None
        if self.mimic_ready_duration_s < 0:
            raise ValueError("mimic_ready_duration_s cannot be negative")
        if self.mimic_ready_dof_pos is not None and len(self.mimic_ready_dof_pos) == 0:
            self.mimic_ready_dof_pos = None
        if (
            self.mimic_ready_dof_pos is not None
            and self.mimic_ready_joint_names
            and len(self.mimic_ready_dof_pos) != len(self.mimic_ready_joint_names)
        ):
            raise ValueError(
                "Length of mimic_ready_dof_pos "
                f"({len(self.mimic_ready_dof_pos)}) must match mimic_ready_joint_names "
                f"({len(self.mimic_ready_joint_names)})"
            )

        return self
