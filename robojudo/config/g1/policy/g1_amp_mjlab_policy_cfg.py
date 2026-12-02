from robojudo.config import ASSETS_DIR
from robojudo.config.g1.env.g1_env_cfg import G1_29DoF
from robojudo.config.g1.policy.g1_instinct_shadowing_policy_cfg import G1InstinctShadowingDoF
from robojudo.policy.policy_cfgs import AmpMjlabPolicyCfg
from robojudo.tools.tool_cfgs import DoFConfig


class G1AmpMjlabDoF(G1_29DoF):
    default_pos: list[float] | None = [
        *[-0.312, 0.0, 0.0, 0.669, -0.363, 0.0],
        *[-0.312, 0.0, 0.0, 0.669, -0.363, 0.0],
        *[0.0, 0.0, 0.0],
        *[0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0],
        *[0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0],
    ]

    stiffness: list[float] | None = [
        *[99.09842777666111, 99.09842777666111, 40.17923863450712, 99.09842777666111],
        *[28.50124619574858, 28.50124619574858],
        *[99.09842777666111, 99.09842777666111, 40.17923863450712, 99.09842777666111],
        *[28.50124619574858, 28.50124619574858],
        *[40.17923863450712, 28.50124619574858, 28.50124619574858],
        *[14.25062309787429, 14.25062309787429, 14.25062309787429, 14.25062309787429],
        *[14.25062309787429, 8.611032447370201, 8.611032447370201],
        *[14.25062309787429, 14.25062309787429, 14.25062309787429, 14.25062309787429],
        *[14.25062309787429, 8.611032447370201, 8.611032447370201],
    ]

    damping: list[float] | None = [
        *[6.308801853496639, 6.308801853496639, 2.557889775413375, 6.308801853496639],
        *[1.814445686584846, 1.814445686584846],
        *[6.308801853496639, 6.308801853496639, 2.557889775413375, 6.308801853496639],
        *[1.814445686584846, 1.814445686584846],
        *[2.557889775413375, 1.814445686584846, 1.814445686584846],
        *[0.907222843292423, 0.907222843292423, 0.907222843292423, 0.907222843292423],
        *[0.907222843292423, 0.548195351665136, 0.548195351665136],
        *[0.907222843292423, 0.907222843292423, 0.907222843292423, 0.907222843292423],
        *[0.907222843292423, 0.548195351665136, 0.548195351665136],
    ]

    torque_limits: list[float] | None = [
        *[139.0, 139.0, 88.0, 139.0, 50.0, 50.0],
        *[139.0, 139.0, 88.0, 139.0, 50.0, 50.0],
        *[88.0, 50.0, 50.0],
        *[25.0, 25.0, 25.0, 25.0, 25.0, 10.0, 10.0],
        *[25.0, 25.0, 25.0, 25.0, 25.0, 10.0, 10.0],
    ]


class G1AmpMjlabPolicyCfg(AmpMjlabPolicyCfg):
    robot: str = "g1"

    obs_dof: DoFConfig = G1AmpMjlabDoF()
    action_dof: DoFConfig = obs_dof

    action_scales: list[float] = [
        *[0.35066146637882434, 0.35066146637882434, 0.5475464629911068, 0.35066146637882434],
        *[0.43857731392336724, 0.43857731392336724],
        *[0.35066146637882434, 0.35066146637882434, 0.5475464629911068, 0.35066146637882434],
        *[0.43857731392336724, 0.43857731392336724],
        *[0.5475464629911068, 0.43857731392336724, 0.43857731392336724],
        *[0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.43857731392336724],
        *[0.43857731392336724, 0.2903252328080005, 0.2903252328080005],
        *[0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.43857731392336724],
        *[0.43857731392336724, 0.2903252328080005, 0.2903252328080005],
    ]


class G1InstinctBlindAmpPolicyCfg(G1AmpMjlabPolicyCfg):
    """October 6 InstinctMJ blind rough actor, in torso-root MuJoCo joint order."""

    policy_type: str = "InstinctBlindAmpPolicy"
    policy_name: str = "Unitree-G1-Blind-AMP-Rough-NoShoe_model_42500"
    obs_dof: DoFConfig = G1InstinctShadowingDoF()
    action_dof: DoFConfig = obs_dof
    action_scales: list[float] = [
        dict(zip(G1AmpMjlabDoF().joint_names, G1AmpMjlabPolicyCfg().action_scales, strict=True))[name]
        for name in G1InstinctShadowingDoF().joint_names
    ]

    @property
    def normalizer_file(self) -> str:
        return (
            ASSETS_DIR / "models/g1/amp_mjlab/2026-10-06_22-41-19_amp-aligned-v2/policy_normalizer.npz"
        ).as_posix()

    observation_xml: str = (
        ASSETS_DIR / "robots/g1/g1_29dof_torsobase_popsicle_ground_parkour_scene.xml"
    ).as_posix()
