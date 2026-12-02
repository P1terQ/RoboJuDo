from robojudo.config import cfg_registry
from robojudo.controller.ctrl_cfgs import KeyboardCtrlCfg, UnitreeCtrlCfg
from robojudo.pipeline.pipeline_cfgs import RlLocoMimicPipelineCfg, RlPipelineCfg

from .env.h2_env_cfg import H2DoF
from .env.h2_mujuco_env_cfg import H2MujocoEnvCfg
from .env.h2_real_env_cfg import H2RealEnvCfg, H2UnitreeCfg
from .policy.h2_amp_mjlab_policy_cfg import H2AmpMjlabPolicyCfg
from .policy.h2_whole_body_tracking_policy_cfg import H2WholeBodyTrackingPolicyCfg


_H2_STIFF_WAIST_STIFFNESS = H2DoF().stiffness.copy()
_H2_STIFF_WAIST_DAMPING = H2DoF().damping.copy()
_H2_STIFF_WAIST_STIFFNESS[12:15] = [200.0, 200.0, 200.0]
_H2_STIFF_WAIST_DAMPING[12:15] = [5.0, 2.5, 5.0]


class H2StiffWaistDoF(H2DoF):
    stiffness: list[float] | None = _H2_STIFF_WAIST_STIFFNESS
    damping: list[float] | None = _H2_STIFF_WAIST_DAMPING


@cfg_registry.register
class h2_amp_loco(RlPipelineCfg):
    """
    H2-AMP-Loco: AMP_mjlab H2 flat locomotion policy, Sim2Sim.
    """

    robot: str = "h2"

    env: H2MujocoEnvCfg = H2MujocoEnvCfg(forward_kinematic=None, update_with_fk=False, born_place_align=True)
    ctrl: list[KeyboardCtrlCfg] = [
        KeyboardCtrlCfg(),
    ]
    do_safety_check: bool = False

    policy: H2AmpMjlabPolicyCfg = H2AmpMjlabPolicyCfg()


@cfg_registry.register
class h2_amp_loco_real(h2_amp_loco):
    """
    H2-AMP-Loco Sim2Real interface.
    """

    env: H2RealEnvCfg = H2RealEnvCfg(
        env_type="UnitreeCppEnv",
        unitree=H2UnitreeCfg(
            net_if="eth0",
        ),
    )

    ctrl: list[UnitreeCtrlCfg] = [
        UnitreeCtrlCfg(),
    ]

    do_safety_check: bool = True


@cfg_registry.register
class h2_locomimic(RlLocoMimicPipelineCfg):
    """
    H2 locomotion + whole-body-tracking mimic policy, Sim2Sim.
    """

    robot: str = "h2"
    env: H2MujocoEnvCfg = H2MujocoEnvCfg()
    print_mimic_timestep_interval: int = 25

    ctrl: list[KeyboardCtrlCfg] = [
        KeyboardCtrlCfg(
            triggers={
                "i": "[SIM_REBORN]",
                "p": "[SIM_RANDOM_FALL]",
                "o": "[SHUTDOWN]",
                "]": "[POLICY_LOCO]",
                "[": "[POLICY_MIMIC]",
                ";": "[POLICY_SWITCH],NEXT",
                "'": "[POLICY_SWITCH],LAST",
            }
        ),
    ]

    loco_policy: H2AmpMjlabPolicyCfg = H2AmpMjlabPolicyCfg()

    do_safety_check: bool = True
    recoverable_safety_check: bool = True
    safety_angle_threshold: float = 1.0
    safety_damping_gain: float = 8.0

    durations_loco_mimic: list[int] = [0, 50, 0]
    durations_mimic_loco: list[int] = [0, 0, 0]
    loco_mimic_interpolate_all_dofs: bool = False
    upper_dof_num: int = 19
    upper_dof_pos_default: list[float] | None = None
    upper_dof_override_indices: list[int] | None = [
        -19,
        -16,
        -15,
        -14,
        -13,
        -12,
        -11,
        -10,
        -9,
        -8,
        -7,
        -6,
        -5,
        -4,
        -3,
        -2,
        -1,
    ]
    hold_loco_override_dofs: bool = False
    mimic_ready_duration_s: float = 0.0
    mimic_ready_zero_loco_command: bool = True
    mimic_ready_policy_prefixes: list[str] = []
    short_motion_policy_prefixes: list[str] = []
    mimic_ready_joint_names: list[str] = [
        "waist_yaw_joint",
        "waist_roll_joint",
        "waist_pitch_joint",
        "head_pitch_joint",
        "head_yaw_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ]
    mimic_ready_dof_pos: list[float] | None = [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.2,
        0.2,
        0.0,
        0.6,
        0.0,
        0.0,
        0.0,
        0.2,
        -0.2,
        0.0,
        0.6,
        0.0,
        0.0,
        0.0,
    ]

    mimic_policies: list[H2WholeBodyTrackingPolicyCfg] = [
        H2WholeBodyTrackingPolicyCfg(
            policy_name="soma_body_stretch_1_004__A069",
            start_timestep=0,
            max_timestep=312,
        ),
        H2WholeBodyTrackingPolicyCfg(
            policy_name="soma_dance_basic_chaines_180_R_001__A306",
            start_timestep=0,
            max_timestep=205,
        ),
        H2WholeBodyTrackingPolicyCfg(
            policy_name="h2_wbt_dorand_soma_high_jump",
            start_timestep=0,
            max_timestep=133,
        ),
        H2WholeBodyTrackingPolicyCfg(
            policy_name="h2_wbt_dorand_soma_dance_hiphop",
            start_timestep=0,
            max_timestep=288,
        ),
        H2WholeBodyTrackingPolicyCfg(
            policy_name="h2_wbt_dorand_soma_throw_ball",
            start_timestep=0,
            max_timestep=145,
        ),
    ]


@cfg_registry.register
class h2_locomimic_real(h2_locomimic):
    """
    H2 locomotion + whole-body-tracking mimic policy, Sim2Real.
    Warning: make sure the policy is stable in sim before using it on hardware.
    """

    env: H2RealEnvCfg = H2RealEnvCfg(
        env_type="UnitreeCppEnv",
        unitree=H2UnitreeCfg(
            net_if="eth0",
        ),
    )

    ctrl: list[UnitreeCtrlCfg] = [
        UnitreeCtrlCfg(
            combination_init_buttons=[],
            triggers={
                "A": "[SHUTDOWN]",
                "Select": "[POLICY_LOCO]",
                "Start": "[POLICY_MIMIC]",
                "R1": "[POLICY_SWITCH],NEXT",
                "L1": "[POLICY_SWITCH],LAST",
            },
        ),
    ]

    do_safety_check: bool = True
    recoverable_safety_check: bool = True
    safety_angle_threshold: float = 1.0
    safety_damping_gain: float = 8.0


@cfg_registry.register
class h2_locomimic_real_upper_locked(h2_locomimic_real):
    """
    H2 LocoMimic Sim2Real with the upper body held in the default pose during locomotion.
    The waist uses the stiffer gains from Unitree's H2 low-level example.
    """

    env: H2RealEnvCfg = H2RealEnvCfg(
        env_type="UnitreeCppEnv",
        unitree=H2UnitreeCfg(
            net_if="eth0",
        ),
        dof=H2StiffWaistDoF(),
    )

    hold_loco_override_dofs: bool = True
    upper_dof_override_indices: list[int] | None = list(range(-19, 0))
    upper_dof_pos_default: list[float] | None = [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.2,
        0.2,
        0.0,
        0.6,
        0.0,
        0.0,
        0.0,
        0.2,
        -0.2,
        0.0,
        0.6,
        0.0,
        0.0,
        0.0,
    ]


cfg_registry.registered_modules["H2-AMP-Loco"] = h2_amp_loco
cfg_registry.registered_modules["H2-AMP-Loco-Real"] = h2_amp_loco_real
cfg_registry.registered_modules["H2-LocoMimic"] = h2_locomimic
cfg_registry.registered_modules["H2-LocoMimic-Real"] = h2_locomimic_real
cfg_registry.registered_modules["H2-LocoMimic-Real-UpperLocked"] = h2_locomimic_real_upper_locked
