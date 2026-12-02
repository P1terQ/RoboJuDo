from robojudo.config import ASSETS_DIR, cfg_registry
from robojudo.controller.ctrl_cfgs import (
    JoystickCtrlCfg,  # noqa: F401
    KeyboardCtrlCfg,  # noqa: F401
    MujocoDepthCtrlCfg,  # noqa: F401
    RealSenseDepthCtrlCfg,  # noqa: F401
    UnitreeCtrlCfg,  # noqa: F401
)
from robojudo.environment.env_cfgs import MujocoDomainRandCfg
from robojudo.pipeline.pipeline_cfgs import RlLocoMimicPipelineCfg, RlPipelineCfg  # noqa: F401
from robojudo.tools.tool_cfgs import ForwardKinematicCfg  # noqa: F401

from .ctrl.g1_motion_ctrl_cfg import (  # noqa: F401
    G1MotionCtrlCfg,
    G1MotionKungfuBotCtrlCfg,
)
from .env.g1_mujuco_env_cfg import G1MujocoEnvCfg  # noqa: F401
from .env.g1_real_env_cfg import G1RealEnvCfg, G1UnitreeCfg  # noqa: F401
from .policy.g1_amp_mjlab_policy_cfg import G1AmpMjlabPolicyCfg, G1InstinctBlindAmpPolicyCfg  # noqa: F401
from .policy.g1_amp_whole_body_shadowing_policy_cfg import G1AmpWholeBodyShadowingPolicyCfg  # noqa: F401
from .policy.g1_asap_policy_cfg import G1AsapLocoPolicyCfg, G1AsapPolicyCfg  # noqa: F401
from .policy.g1_instinct_parkour_policy_cfg import (  # noqa: F401
    G1InstinctNativeAmpParkourPolicyCfg,
    G1InstinctParkourPolicyCfg,
    G1OfficialParkourPolicyCfg,
)
from .policy.g1_instinct_shadowing_policy_cfg import (  # noqa: F401
    G1InstinctShadowingDoF,
    G1InstinctShadowingPolicyCfg,
)
from .policy.g1_kungfubot_policy_cfg import (  # noqa: F401
    G1KungfuBotGeneralPolicyCfg,
    G1KungfuBotPolicyCfg,
    G1PBHCHooksPunchPolicyCfg,
    G1PBHCRoundhouseKickPolicyCfg,
)
from .policy.g1_unitree_policy_cfg import G1UnitreePolicyCfg, G1UnitreeWoGaitPolicyCfg  # noqa: F401
from .policy.g1_whole_body_tracking_policy_cfg import G1WholeBodyTrackingPolicyCfg  # noqa: F401

# ======================== Custom Configs ======================== #
"""
Add your custom config here.
"""


@cfg_registry.register
class g1_blind_amp_rough_no_shoe(RlPipelineCfg):
    """Blind AMP rough locomotion checkpoint from InstinctMJ, model_42500."""

    robot: str = "g1"
    _xml: str = (ASSETS_DIR / "robots/g1/g1_29dof_torsobase_popsicle_ground_parkour_scene.xml").as_posix()
    _policy_dof = G1InstinctBlindAmpPolicyCfg().obs_dof
    env: G1MujocoEnvCfg = G1MujocoEnvCfg(
        xml=_xml,
        dof=_policy_dof,
        forward_kinematic=ForwardKinematicCfg(
            xml_path=_xml,
            debug_viz=False,
            kinematic_joint_names=_policy_dof.joint_names,
        ),
        update_with_fk=False,
        torso_name="torso_link",
        born_place_align=True,
        init_root_pos=[0.0, 0.0, 0.82],
        init_root_quat_wxyz=[1.0, 0.0, 0.0, 0.0],
        viewer_lookat_offset=[0.0, 0.0, -0.107],
        viewer_geomgroup=[1, 1, 1, 0, 0, 0],
    )
    ctrl: list[KeyboardCtrlCfg | JoystickCtrlCfg] = [
        KeyboardCtrlCfg(
            triggers={
                "i": "[SIM_REBORN]",
                "p": "[SIM_RANDOM_FALL]",
                "o": "[SHUTDOWN]",
            }
        ),
        JoystickCtrlCfg(),
    ]
    policy: G1InstinctBlindAmpPolicyCfg = G1InstinctBlindAmpPolicyCfg(
        policy_name="Unitree-G1-Blind-AMP-Rough-NoShoe_model_42500",
        command_deadband=0.1,
        commands_map=[[-1.5, 0.0, 3.0], [1.0, 0.0, -1.0], [1.5707963267948966, 0.0, -1.5707963267948966]],
    )
    do_safety_check: bool = True


@cfg_registry.register
class g1_blind_amp_rough_shoe(g1_blind_amp_rough_no_shoe):
    """Run the same October 6 no-shoe checkpoint on the shoe model."""

    env: G1MujocoEnvCfg = g1_blind_amp_rough_no_shoe().env.model_copy(deep=True)
    env.xml = (ASSETS_DIR / "robots/g1/g1_29dof_torsobase_popsicle_ground_parkour_scene_shoe.xml").as_posix()
    env.forward_kinematic.xml_path = env.xml
    policy: G1InstinctBlindAmpPolicyCfg = g1_blind_amp_rough_no_shoe().policy.model_copy(
        deep=True,
        update={"observation_xml": env.xml},
    )


@cfg_registry.register
class g1_amp_parkour(RlPipelineCfg):
    """
    AMP parkour actor + depth encoder, Sim2Sim.

    The MuJoCo/DoF setup follows InstinctMJ's torso-root parkour model; the
    policy-specific parts are the actor, depth encoder, and simulated depth input.
    """

    robot: str = "g1"
    _xml: str = (ASSETS_DIR / "robots/g1/g1_29dof_torsobase_popsicle_ground_parkour_scene.xml").as_posix()
    env: G1MujocoEnvCfg = G1MujocoEnvCfg(
        xml=_xml,
        dof=G1InstinctShadowingDoF(),
        forward_kinematic=ForwardKinematicCfg(
            xml_path=_xml,
            debug_viz=False,
            kinematic_joint_names=G1InstinctShadowingDoF().joint_names,
        ),
        update_with_fk=False,
        torso_name="torso_link",
        born_place_align=False,
        viewer_lookat_offset=[0.0, 0.0, -0.107],
        viewer_geomgroup=[1, 1, 1, 0, 0, 0],
    )
    ctrl: list[KeyboardCtrlCfg | MujocoDepthCtrlCfg] = [
        KeyboardCtrlCfg(
            triggers={
                "i": "[SIM_REBORN]",
                "p": "[SIM_RANDOM_FALL]",
                "o": "[SHUTDOWN]",
            }
        ),
        MujocoDepthCtrlCfg(),
    ]
    policy: G1InstinctParkourPolicyCfg = G1InstinctParkourPolicyCfg()
    do_safety_check: bool = True


@cfg_registry.register
class g1_amp_parkour_terrain(g1_amp_parkour):
    """
    AMP parkour actor + depth encoder on a MuJoCo test course.

    The course is a single-lane route: stairs up/down, a high platform,
    a gap, slopes up/down, and a final out-of-distribution staircase with
    10 up/down OOD stairs with 14 cm risers and 28 cm treads. Velocity commands
    come only from keyboard input.
    """

    _xml: str = (ASSETS_DIR / "robots/g1/g1_29dof_torsobase_popsicle_parkour_terrain.xml").as_posix()
    env: G1MujocoEnvCfg = G1MujocoEnvCfg(
        xml=_xml,
        dof=G1InstinctShadowingDoF(),
        forward_kinematic=ForwardKinematicCfg(
            xml_path=_xml,
            debug_viz=False,
            kinematic_joint_names=G1InstinctShadowingDoF().joint_names,
        ),
        update_with_fk=False,
        torso_name="torso_link",
        born_place_align=False,
        viewer_lookat_offset=[0.0, 0.0, -0.107],
        viewer_geomgroup=[1, 1, 1, 0, 0, 0],
    )
    ctrl: list[KeyboardCtrlCfg | MujocoDepthCtrlCfg] = [
        KeyboardCtrlCfg(
            triggers={
                "i": "[SIM_REBORN]",
                "p": "[SIM_RANDOM_FALL]",
                "o": "[SHUTDOWN]",
            }
        ),
        MujocoDepthCtrlCfg(
            visualize_depth=True,
            randomize_depth=True,
            depth_noise_std=0.02,
        ),
    ]
    #! mj
    policy: G1InstinctParkourPolicyCfg = G1InstinctParkourPolicyCfg(
        # policy_name="2026-08-23_12-16-14_8-23-0-edge_stumble"
        # policy_name="2026-09-11_15-04-34_9-11-airtime05-dontwait05"
        # policy_name="2026-09-14_00-48-26_9-13-nominclearance-width33"
        # policy_name="2026-09-15_20-12-04_9-15-tunestumblestand"
        # policy_name="2026-09-16_15-50-29_9-16-tune_terrainprop_feetclosereward"
        # policy_name="2026-09-20_20-53-39_ablate_cmd_push"
        policy_name = "2026-09-23_11-50-24_923_ablte"
    )

    #! lab
    # policy: G1OfficialParkourPolicyCfg = G1OfficialParkourPolicyCfg()suan


@cfg_registry.register
class g1_amp_parkour_hybrid_teacher_encoder_terrain(g1_amp_parkour_terrain):
    """Hybrid student with the latest teacher depth encoder on the parkour course."""

    policy: G1InstinctParkourPolicyCfg = G1InstinctParkourPolicyCfg(
        policy_name="2026-10-28_15-22-32_10-28-tunecurriculum",
        use_policy_normalizer=True,
        init_root_pos=[0.0, 0.0, 0.82],
        # AMP_mjlab/InstinctMJ action encoding, in G1InstinctShadowingDoF order.
        # Do not reuse the legacy parkour scales: hip pitch and wrist pitch/yaw
        # use different scales in the aligned blind teacher checkpoint.
        action_scales=[
            *[0.43857731392336724, 0.43857731392336724, 0.5475464629911068],
            *[0.35066146637882434, 0.35066146637882434, 0.5475464629911068, 0.35066146637882434],
            *[0.43857731392336724, 0.43857731392336724],
            *[0.35066146637882434, 0.35066146637882434, 0.5475464629911068, 0.35066146637882434],
            *[0.43857731392336724, 0.43857731392336724],
            *[0.43857731392336724] * 5,
            *[0.2903252328080005, 0.2903252328080005],
            *[0.43857731392336724] * 5,
            *[0.2903252328080005, 0.2903252328080005],
        ],
        # Use the teacher run's rough-terrain command range for keyboard input:
        # vx=(-0.3, 0.8), vy=(-0.25, 0.25), and yaw=(-1, 1).
        lin_vel_deadband=0.0,
        ang_vel_deadband=0.0,
        cmd_px_range=[0.0, 0.8],
        cmd_nx_range=[0.0, 0.3],
        cmd_py_range=[0.0, 0.25],
        cmd_ny_range=[0.0, 0.25],
        cmd_pyaw_range=[0.0, 1.0],
        cmd_nyaw_range=[0.0, 1.0],
        # Hybrid algorithm curriculum overrides env.yaml's initial rough ranges
        # at iterations 10000-20000; model_50000 uses these final ranges.
        joystick_command_ranges=((-0.6, 1.8), (-0.5, 0.5), (-1.2, 1.2)),
        joystick_deadband=0.1,
    )

    # Keep a fallen simulated robot in place so recovery can be evaluated.
    # Reset remains manual via the I key.
    do_safety_check: bool = False

    ctrl: list[KeyboardCtrlCfg | JoystickCtrlCfg | MujocoDepthCtrlCfg] = [
        KeyboardCtrlCfg(
            triggers={
                "i": "[SIM_REBORN]",
                "p": "[SIM_RANDOM_FALL]",
                "u": "[SIM_PUSH]",
                "o": "[SHUTDOWN]",
            }
        ),
        JoystickCtrlCfg(
            combination_init_buttons=[],
            triggers={
                "A": "[SHUTDOWN]",
                "B": "[SIM_REBORN]",
                "X": "[SIM_PUSH]",
                "Y": "[SIM_RANDOM_FALL]",
            },
        ),
        MujocoDepthCtrlCfg(
            visualize_depth=True,
            randomize_depth=True,
            depth_noise_std=0.02,
        ),
    ]


@cfg_registry.register
class g1_amp_parkour_hybrid_newteachers_terrain(g1_amp_parkour_hybrid_teacher_encoder_terrain):
    """November 1 new-teacher student, with its training action scales."""

    policy: G1InstinctParkourPolicyCfg = (
        g1_amp_parkour_hybrid_teacher_encoder_terrain().policy.model_copy(
            deep=True,
            update={
                "policy_name": "2026-11-01_15-14-12_11-1-hybrid-newteachers",
                "action_scales": G1InstinctParkourPolicyCfg().action_scales,
            },
        )
    )


@cfg_registry.register
class g1_amp_parkour_hybrid_blindscale_terrain(g1_amp_parkour_hybrid_teacher_encoder_terrain):
    """November 1 depth student trained in the blind teacher's action scale."""

    policy: G1InstinctParkourPolicyCfg = (
        g1_amp_parkour_hybrid_teacher_encoder_terrain().policy.model_copy(
            deep=True,
            update={"policy_name": "2026-11-01_18-57-05_11-1-hybrid-blindscale"},
        )
    )


@cfg_registry.register
class g1_amp_parkour_aligned_blind_terrain(g1_amp_parkour_terrain):
    """No-shoe aligned blind teacher, model_35000 from October 9."""

    policy: G1InstinctParkourPolicyCfg = g1_amp_parkour_terrain().policy.model_copy(
        deep=True,
        update={
            "policy_name": "2026-10-09_19-15-44_10-9-aligned_blind",
            "action_scales": G1InstinctParkourPolicyCfg().action_scales,
            "init_root_pos": [0.0, 0.0, 0.82],
            "joystick_command_ranges": ((-1.5, 3.0), (-1.0, 1.0), (-1.5707963267948966, 1.5707963267948966)),
        },
    )
    ctrl: list[KeyboardCtrlCfg | JoystickCtrlCfg] = [
        controller for controller in g1_amp_parkour_terrain().ctrl
        if not isinstance(controller, MujocoDepthCtrlCfg)
    ]


@cfg_registry.register
class g1_amp_parkour_no_shoe_edge_curriculum_terrain(g1_amp_parkour_hybrid_teacher_encoder_terrain):
    """No-shoe edge-curriculum MoE policy, model_28000 from October 28."""

    policy: G1InstinctParkourPolicyCfg = (
        g1_amp_parkour_hybrid_teacher_encoder_terrain().policy.model_copy(
            deep=True,
            update={
                "policy_name": "2026-10-28_14-05-59_10-28-no-step-stair-curriculum",
                "action_scales": G1InstinctParkourPolicyCfg().action_scales,
                "init_root_pos": [0.0, 0.0, 0.9],
                "joystick_command_ranges": ((-1.5, 3.0), (-1.0, 1.0), (-1.5707963267948966, 1.5707963267948966)),
            },
        )
    )


@cfg_registry.register
class g1_amp_parkour_no_shoe_stair_contact_edge_terrain(g1_amp_parkour_no_shoe_edge_curriculum_terrain):
    """November 20 no-shoe stair-contact edge-curriculum MoE policy with domain randomization."""

    env: G1MujocoEnvCfg = g1_amp_parkour_no_shoe_edge_curriculum_terrain().env.model_copy(deep=True)
    env.domain_rand = MujocoDomainRandCfg(
        enabled=True,
        friction=True,
        friction_range=(0.3, 1.6),
        mass=True,
        com=True,
        pd_gains=True,
        action_delay=True,
        observation_noise=True,
    )
    policy: G1InstinctParkourPolicyCfg = g1_amp_parkour_no_shoe_edge_curriculum_terrain().policy.model_copy(
        deep=True,
        update={
            "policy_name": "2026-11-20_11-25-52_11-20-noshoe-stair-contact-edge",
            "action_scales": G1InstinctParkourPolicyCfg().action_scales,
        },
    )


@cfg_registry.register
class g1_amp_parkour_stumblevolume_tuneslope_no_shoe(g1_amp_parkour_no_shoe_edge_curriculum_terrain):
    """No-shoe sim2sim variant of the November 7 stumble-volume policy."""

    policy: G1InstinctParkourPolicyCfg = g1_amp_parkour_no_shoe_edge_curriculum_terrain().policy.model_copy(
        deep=True,
        update={
            "policy_name": "2026-11-07_15-30-29_11-7-stumblevolume-tuneslope",
            "action_scales": G1InstinctParkourPolicyCfg().action_scales,
        },
    )


@cfg_registry.register
class g1_amp_parkour_shoe_edge_terrain(g1_amp_parkour_hybrid_teacher_encoder_terrain):
    """Shoe edge-curriculum MoE policy, model_28000 from November 4."""

    env: G1MujocoEnvCfg = g1_amp_parkour_terrain().env.model_copy(deep=True)
    env.xml = (ASSETS_DIR / "robots/g1/g1_29dof_torsobase_popsicle_parkour_terrain_shoe.xml").as_posix()
    env.forward_kinematic.xml_path = env.xml
    policy: G1InstinctParkourPolicyCfg = (
        g1_amp_parkour_hybrid_teacher_encoder_terrain().policy.model_copy(
            deep=True,
            update={
                "policy_name": "2026-11-04_23-24-19_11-4-shoe-2733-standstill",
                "action_scales": G1InstinctParkourPolicyCfg().action_scales,
                "init_root_pos": [0.0, 0.0, 0.9],
                "joystick_command_ranges": ((0.0, 1.0), (0.0, 0.0), (-1.0, 1.0)),
            },
        )
    )


@cfg_registry.register
class g1_amp_parkour_hybrid_native_amp_shoe_terrain(g1_amp_parkour_shoe_edge_terrain):
    """Native AMP42500/depth28000 hybrid student, November 11 model_36000."""

    print_command_interval: int = 10

    policy: G1InstinctNativeAmpParkourPolicyCfg = G1InstinctNativeAmpParkourPolicyCfg(
        **g1_amp_parkour_hybrid_teacher_encoder_terrain().policy.model_dump(
            exclude={"policy_type", "history_length", "policy_name", "init_root_pos", "joystick_command_ranges"}
        ),
        policy_name="2026-11-11_21-50-24_native-amp42500-depth28000",
        init_root_pos=[0.0, 0.0, 0.9],
        joystick_command_ranges=((-0.6, 1.8), (-0.5, 0.5), (-1.2, 1.2)),
    )


@cfg_registry.register
class g1_amp_parkour_hybrid_native_amp_alignterrain_shoe_terrain(g1_amp_parkour_hybrid_native_amp_shoe_terrain):
    """Native AMP aligned-terrain hybrid student, November 12 model_28000."""

    policy: G1InstinctNativeAmpParkourPolicyCfg = (
        g1_amp_parkour_hybrid_native_amp_shoe_terrain().policy.model_copy(
            deep=True,
            update={
                "policy_name": "2026-11-12_11-06-22_native-amp-alignterrain",
                "joystick_command_ranges": ((-0.6, 1.8), (-0.5, 0.5), (-1.2, 1.2)),
            },
        )
    )


@cfg_registry.register
class g1_amp_parkour_hybrid_native_amp_no_shoe_terrain(g1_amp_parkour_hybrid_native_amp_shoe_terrain):
    """Native AMP/depth hybrid student from November 24 on the no-shoe terrain model."""

    env: G1MujocoEnvCfg = g1_amp_parkour_no_shoe_edge_curriculum_terrain().env.model_copy(deep=True)
    policy: G1InstinctNativeAmpParkourPolicyCfg = (
        g1_amp_parkour_hybrid_native_amp_shoe_terrain().policy.model_copy(
            deep=True,
            update={
                "policy_name": "2026-11-24_18-27-25_noshoe-blind42500-depth26000",
                "observation_xml": g1_amp_parkour_no_shoe_edge_curriculum_terrain().env.xml,
            },
        )
    )
    env.domain_rand = MujocoDomainRandCfg(
        enabled=True,
        friction=True,
        friction_range=(0.3, 1.6),
        mass=False,
        com=False,
        pd_gains=False,
        action_delay=False,
        observation_noise=False,
    )


@cfg_registry.register
class g1_amp_parkour_hybrid_native_amp_no_shoe_sim2real_terrain(g1_amp_parkour_hybrid_native_amp_no_shoe_terrain):
    """November 26 sim2real-trained no-shoe student with matching randomization."""

    env: G1MujocoEnvCfg = g1_amp_parkour_hybrid_native_amp_no_shoe_terrain().env.model_copy(deep=True)
    policy: G1InstinctNativeAmpParkourPolicyCfg = (
        g1_amp_parkour_hybrid_native_amp_no_shoe_terrain().policy.model_copy(
            deep=True,
            update={"policy_name": "2026-11-26_21-15-03_11-26-dorand"},
        )
    )
    env.domain_rand = MujocoDomainRandCfg(
        enabled=True,
        friction=True,
        friction_range=(0.3, 1.6),
        mass=False,
        com=True,
        com_offset=(0.025, 0.025, 0.0),
        pd_gains=False,
        action_delay=True,
        action_delay_steps=(0, 2),
        observation_noise=True,
        base_ang_vel_noise=0.2,
        projected_gravity_noise=0.05,
        joint_pos_noise=0.01,
        joint_vel_noise=0.5,
        encoder_bias_range=(-0.015, 0.015),
    )


@cfg_registry.register
class g1_amp_parkour_stumblevolume_tuneslope(g1_amp_parkour_shoe_edge_terrain):
    """Shoe stumble-volume slope-tuning policy, model_28000 from November 7."""

    policy: G1InstinctParkourPolicyCfg = g1_amp_parkour_shoe_edge_terrain().policy.model_copy(
        deep=True,
        update={
            "policy_name": "2026-11-07_15-30-29_11-7-stumblevolume-tuneslope",
            "action_scales": G1InstinctParkourPolicyCfg().action_scales,
            "debug_command_mapping": True,
        },
    )


@cfg_registry.register
class g1_amp_parkour_aligned_blind_shoe_terrain(g1_amp_parkour_shoe_edge_terrain):
    """Shoe aligned blind teacher, model_50000 from November 4."""

    policy: G1InstinctParkourPolicyCfg = g1_amp_parkour_shoe_edge_terrain().policy.model_copy(
        deep=True,
        update={
            "policy_name": "2026-11-04_11-30-02_11-4-shoe-blind-action-scale",
            "init_root_pos": [0.0, 0.0, 0.82],
            "joystick_command_ranges": ((-1.5, 3.0), (-1.0, 1.0), (-1.5707963267948966, 1.5707963267948966)),
        },
    )
    ctrl: list[KeyboardCtrlCfg | JoystickCtrlCfg] = [
        controller for controller in g1_amp_parkour_shoe_edge_terrain().ctrl
        if not isinstance(controller, MujocoDepthCtrlCfg)
    ]


@cfg_registry.register
class g1_amp_parkour_aligned_blind_shoe_native_scale_terrain(g1_amp_parkour_aligned_blind_shoe_terrain):
    """Shoe aligned blind teacher with native action scales, November 9 model_25000."""

    policy: G1InstinctParkourPolicyCfg = g1_amp_parkour_aligned_blind_shoe_terrain().policy.model_copy(
        deep=True,
        update={
            "policy_name": "2026-11-09_12-11-00_11-9-shoe-blind-native-scale",
            "action_scales": g1_amp_parkour_hybrid_teacher_encoder_terrain().policy.action_scales.copy(),
        },
    )


@cfg_registry.register
class g1_amp_parkour_aligned_blind_shoe_standstill_terrain(g1_amp_parkour_aligned_blind_shoe_native_scale_terrain):
    """Shoe blind standstill continuation, November 11 model_37500."""

    policy: G1InstinctParkourPolicyCfg = (
        g1_amp_parkour_aligned_blind_shoe_native_scale_terrain().policy.model_copy(
            deep=True,
            update={"policy_name": "2026-11-11_10-47-51_shoe-blind-standstill-resume25k"},
        )
    )


@cfg_registry.register
class g1_amp_parkour_real(g1_amp_parkour):
    """
    InstinctMJ parkour AMP actor + depth encoder, Sim2Real.

    Warning: only use after validating the exact depth source and commands in sim.
    """

    env: G1RealEnvCfg = G1RealEnvCfg(
        unitree=G1UnitreeCfg(
            net_if="eth0",
        ),
    )
    ctrl: list[UnitreeCtrlCfg | RealSenseDepthCtrlCfg] = [
        UnitreeCtrlCfg(
            combination_init_buttons=[],
            triggers={
                "A": "[SHUTDOWN]",
            },
        ),
        RealSenseDepthCtrlCfg(
            enabled=False,
            required=False,
        ),
    ]
    do_safety_check: bool = True


@cfg_registry.register
class g1_locomimic_whole_body_tracking(RlLocoMimicPipelineCfg):
    """
    Locomotion + whole_body_tracking mimic policy, Sim2Sim.
    """

    robot: str = "g1"
    env: G1MujocoEnvCfg = G1MujocoEnvCfg()
    print_mimic_timestep_interval: int = 25
    ctrl: list[KeyboardCtrlCfg | JoystickCtrlCfg] = [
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

    loco_policy: G1AmpMjlabPolicyCfg = G1AmpMjlabPolicyCfg()
    do_safety_check: bool = True
    recoverable_safety_check: bool = True
    safety_angle_threshold: float = 1.0
    safety_damping_gain: float = 8.0

    durations_loco_mimic: list[int] = [0, 75, 25]
    durations_mimic_loco: list[int] = [25, 75, 0]
    loco_mimic_ready_dof_pos: list[float] | None = None
    loco_mimic_interpolate_all_dofs: bool = False
    mimic_ready_duration_s: float = 0.8
    mimic_ready_zero_loco_command: bool = True
    mimic_ready_policy_prefixes: list[str] = ["seed/"]
    short_motion_policy_prefixes: list[str] = ["seed/"]
    short_motion_durations_loco_mimic: list[int] = [0, 0, 0]
    short_motion_durations_mimic_loco: list[int] = [0, 0, 0]
    mimic_ready_joint_names: list[str] = [
        "waist_yaw_joint",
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

    mimic_policies: list[G1WholeBodyTrackingPolicyCfg | G1AmpWholeBodyShadowingPolicyCfg] = [
        G1WholeBodyTrackingPolicyCfg(
            policy_name="jump1_subject1_lafan_mjlab_wbt",
            start_timestep=0,
            max_timestep=12222),

        G1WholeBodyTrackingPolicyCfg(
            policy_name="walk2_subject1_lafan_mjlab_wbt",
            start_timestep=0,
            max_timestep=11909),

        G1AmpWholeBodyShadowingPolicyCfg(
            policy_name="walk1_subject2_lafan_mjlab_shadowing",
            start_timestep=0,
            max_timestep=13065),

        G1AmpWholeBodyShadowingPolicyCfg(
            policy_name="dance1_subject1_lafan_mjlab_shadowing",
            start_timestep=1880, #0, 跳过前面那段乱跑
            max_timestep=6574),

        G1AmpWholeBodyShadowingPolicyCfg(
            policy_name="fight1_subject2_lafan_mjlab_shadowing",
            start_timestep=2400, # 0,
            max_timestep=12244),

        G1WholeBodyTrackingPolicyCfg(
            policy_name="seed/itching_head_perturb",
            start_timestep=0,
            max_timestep=122,
        ),
        G1WholeBodyTrackingPolicyCfg(
            policy_name="seed/i_got_this",
            start_timestep=0,
            max_timestep=164,
        ),
        G1WholeBodyTrackingPolicyCfg(
            policy_name="seed/kneeling_down_perturb",
            start_timestep=0,
            max_timestep=469,
        ),
        G1WholeBodyTrackingPolicyCfg(
            policy_name="seed/greetings_hat",
            start_timestep=0,
            max_timestep=216,
        ),
        G1WholeBodyTrackingPolicyCfg(
            policy_name="seed/thinking_perturb",
            start_timestep=0,
            max_timestep=584,
        ),
    ]


@cfg_registry.register
class g1_locomimic_wbt_seed(g1_locomimic_whole_body_tracking):
    """SEED-only compatibility task."""

    print_mimic_timestep_interval: int = 10
    durations_loco_mimic: list[int] = [0, 0, 0]
    durations_mimic_loco: list[int] = [0, 0, 0]
    mimic_ready_policy_prefixes: list[str] = []
    short_motion_policy_prefixes: list[str] = []

    mimic_policies: list[G1WholeBodyTrackingPolicyCfg] = [
        G1WholeBodyTrackingPolicyCfg(
            policy_name="seed/itching_head_perturb",
            start_timestep=0,
            max_timestep=122,
        ),
        G1WholeBodyTrackingPolicyCfg(
            policy_name="seed/i_got_this",
            start_timestep=0,
            max_timestep=164,
        ),
        G1WholeBodyTrackingPolicyCfg(
            policy_name="seed/kneeling_down_perturb",
            start_timestep=0,
            max_timestep=469,
        ),
        G1WholeBodyTrackingPolicyCfg(
            policy_name="seed/greetings_hat",
            start_timestep=0,
            max_timestep=216,
        ),
        G1WholeBodyTrackingPolicyCfg(
            policy_name="seed/thinking_perturb",
            start_timestep=0,
            max_timestep=584,
        ),
    ]


@cfg_registry.register
class g1_locomimic_whole_body_tracking_instinct(g1_locomimic_whole_body_tracking):
    """
    Locomotion + WBT + InstinctMJ shadowing policies, Sim2Sim.
    Loads large InstinctMJ motion clips at startup.
    """

    print_mimic_timestep_interval: int = 25
    durations_loco_mimic: list[int] = [0, 75, 25]
    durations_mimic_loco: list[int] = [25, 75, 0]
    mimic_ready_duration_s: float = 0.0
    mimic_ready_dof_pos: list[float] | None = None
    mimic_ready_joint_names: list[str] = []
    mimic_ready_policy_prefixes: list[str] = []
    short_motion_policy_prefixes: list[str] = []

    mimic_policies: list[G1WholeBodyTrackingPolicyCfg | G1InstinctShadowingPolicyCfg] = [
        G1WholeBodyTrackingPolicyCfg(
            policy_name="jump1_subject1_lafan_isaacgym_wbt",
            max_timestep=12222),

        G1WholeBodyTrackingPolicyCfg(
            policy_name="walk1_subject2_lafan_isaacgym_wbt",
            max_timestep=13065),

        G1WholeBodyTrackingPolicyCfg(
            policy_name="jump1_subject1_lafan_mjlab_wbt",
            start_timestep=0,
            max_timestep=12222),

        G1WholeBodyTrackingPolicyCfg(
            policy_name="walk2_subject1_lafan_mjlab_wbt",
            start_timestep=0,
            max_timestep=11909),

        G1InstinctShadowingPolicyCfg(
            policy_name="InstinctMJ_WholebodyWalk_20260624",
            start_timestep=0,
            max_timestep=-1,
            motion_files=[
                (ASSETS_DIR / "motions/g1/instinct_shadowing/walk1_subject1_retargeted.npz").as_posix(),
                (ASSETS_DIR / "motions/g1/instinct_shadowing/walk1_subject2_retargeted.npz").as_posix(),
                (ASSETS_DIR / "motions/g1/instinct_shadowing/walk1_subject5_retargeted.npz").as_posix(),
                (ASSETS_DIR / "motions/g1/instinct_shadowing/walk2_subject1_retargeted.npz").as_posix(),
                (ASSETS_DIR / "motions/g1/instinct_shadowing/walk2_subject3_retargeted.npz").as_posix(),
                (ASSETS_DIR / "motions/g1/instinct_shadowing/walk2_subject4_retargeted.npz").as_posix(),
                (ASSETS_DIR / "motions/g1/instinct_shadowing/walk3_subject1_retargeted.npz").as_posix(),
                (ASSETS_DIR / "motions/g1/instinct_shadowing/walk3_subject2_retargeted.npz").as_posix(),
                (ASSETS_DIR / "motions/g1/instinct_shadowing/walk3_subject3_retargeted.npz").as_posix(),
            ],
        ),

        G1InstinctShadowingPolicyCfg(
            policy_name="InstinctMJ_Walk1Subject2_20260624",
            start_timestep=0,
            max_timestep=-1,
            motion_files=[
                (ASSETS_DIR / "motions/g1/instinct_shadowing/walk1_subject2_retargeted.npz").as_posix(),
            ],
        ),
    ]


@cfg_registry.register
class g1_locomimic_pbhc_hooks_punch(g1_locomimic_whole_body_tracking):
    """
    Locomotion + PBHC original Hooks Punch KungfuBot policy, Sim2Sim.
    """

    durations_loco_mimic: list[int] = [0, 150, 25]
    durations_mimic_loco: list[int] = [25, 75, 0]
    mimic_ready_duration_s: float = 0.0
    mimic_ready_dof_pos: list[float] | None = None
    mimic_ready_joint_names: list[str] = []
    mimic_ready_policy_prefixes: list[str] = []
    short_motion_policy_prefixes: list[str] = []

    ctrl: list[KeyboardCtrlCfg | JoystickCtrlCfg | G1MotionKungfuBotCtrlCfg] = [
        KeyboardCtrlCfg(
            triggers={
                "i": "[SIM_REBORN]",
                "p": "[SIM_RANDOM_FALL]",
                "o": "[SHUTDOWN]",
                "]": "[POLICY_LOCO]",
                "[": "[POLICY_MIMIC]",
                "r": "[MOTION_RESET]",
                "<": "[MOTION_FADE_IN]",
                ">": "[MOTION_FADE_OUT]",
            }
        ),
        G1MotionKungfuBotCtrlCfg(
            motion_name="kungfubot/Hooks_punch",
            auto_play=False,
            loop_motion=False,
            hold_final_motion=True,
        ),
    ]

    mimic_policies: list[G1PBHCHooksPunchPolicyCfg] = [
        G1PBHCHooksPunchPolicyCfg(),
    ]


@cfg_registry.register
class g1_locomimic_pbhc_roundhouse_kick(g1_locomimic_whole_body_tracking):
    """
    Locomotion + PBHC original Roundhouse Kick KungfuBot policy, Sim2Sim.
    """

    durations_loco_mimic: list[int] = [0, 75, 25]
    durations_mimic_loco: list[int] = [25, 75, 0]
    mimic_ready_duration_s: float = 0.0
    mimic_ready_dof_pos: list[float] | None = None
    mimic_ready_joint_names: list[str] = []
    mimic_ready_policy_prefixes: list[str] = []
    short_motion_policy_prefixes: list[str] = []

    ctrl: list[KeyboardCtrlCfg | JoystickCtrlCfg | G1MotionKungfuBotCtrlCfg] = [
        KeyboardCtrlCfg(
            triggers={
                "i": "[SIM_REBORN]",
                "p": "[SIM_RANDOM_FALL]",
                "o": "[SHUTDOWN]",
                "]": "[POLICY_LOCO]",
                "[": "[POLICY_MIMIC]",
                "r": "[MOTION_RESET]",
                "<": "[MOTION_FADE_IN]",
                ">": "[MOTION_FADE_OUT]",
            }
        ),
        G1MotionKungfuBotCtrlCfg(
            motion_name="kungfubot/Roundhouse_kick",
            auto_play=False,
            loop_motion=False,
            hold_final_motion=True,
        ),
    ]

    mimic_policies: list[G1PBHCRoundhouseKickPolicyCfg] = [
        G1PBHCRoundhouseKickPolicyCfg(),
    ]


@cfg_registry.register
class g1_locomimic_whole_body_tracking_real(g1_locomimic_whole_body_tracking):
    """
    Locomotion + whole_body_tracking mimic policy, Sim2Real.
    Warning: make sure the policy is stable in sim before using it on hardware.
    """

    env: G1RealEnvCfg = G1RealEnvCfg(
        unitree=G1UnitreeCfg(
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
