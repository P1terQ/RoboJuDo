from robojudo.config import ASSETS_DIR
from robojudo.config.h2.env.h2_env_cfg import H2DoF
from robojudo.policy.policy_cfgs import BeyondMimicPolicyCfg
from robojudo.tools.tool_cfgs import DoFConfig


H2_WBT_BODY_NAMES: list[str] = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "torso_link",
    "head_yaw_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]


class H2WholeBodyTrackingPolicyCfg(BeyondMimicPolicyCfg):
    """H2 whole-body tracking export loaded through BeyondMimicPolicy."""

    robot: str = "h2"
    policy_name: str = "soma_wave_R_001__A428"
    max_timestep: int = 219

    obs_dof: DoFConfig = H2DoF()
    action_dof: DoFConfig = obs_dof

    without_state_estimator: bool = True
    use_modelmeta_config: bool = False
    use_motion_from_model: bool = True
    anchor_body_name: str | None = "torso_link"
    body_names: list[str] = H2_WBT_BODY_NAMES

    action_beta: float = 1.0
    action_scales: list[float] = [
        0.9081879704775305,
        0.9081879704775305,
        2.2399628122400332,
        0.9081879704775305,
        0.16665937929087954,
        0.586641015103896,
        0.9081879704775305,
        0.9081879704775305,
        2.2399628122400332,
        0.9081879704775305,
        0.16665937929087954,
        0.586641015103896,
        0.7466542707466777,
        1.578878330124122,
        1.578878330124122,
        0.43857731392336724,
        0.43857731392336724,
        2.2806020324015095,
        1.0525855534160813,
        1.0525855534160813,
        1.0525855534160813,
        1.0525855534160813,
        0.14900174065901428,
        0.14900174065901428,
        2.2806020324015095,
        1.0525855534160813,
        1.0525855534160813,
        1.0525855534160813,
        1.0525855534160813,
        0.14900174065901428,
        0.14900174065901428,
    ]

    @property
    def policy_file(self) -> str:
        policy_file = ASSETS_DIR / "models" / self.robot / "whole_body_tracking" / f"{self.policy_name}.onnx"
        return policy_file.as_posix()
