from robojudo.config import ASSETS_DIR
from robojudo.config.g1.env.g1_env_cfg import G1_29DoF
from robojudo.policy.policy_cfgs import PolicyCfg
from robojudo.tools.tool_cfgs import DoFConfig


class G1InstinctShadowingDoF(G1_29DoF):
    # InstinctMJ whole-body shadowing trains on MuJoCo/MJCF natural joint order.
    # RoboJuDo's env keeps the usual Unitree order; PolicyWrapper maps by name.
    joint_names: list[str] = [
        "waist_pitch_joint",
        "waist_roll_joint",
        "waist_yaw_joint",
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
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

    default_pos: list[float] | None = [
        *[0.0, 0.0, 0.0],
        *[-0.312, 0.0, 0.0, 0.669, -0.363, 0.0],
        *[-0.312, 0.0, 0.0, 0.669, -0.363, 0.0],
        *[0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0],
        *[0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0],
    ]

    stiffness: list[float] | None = [
        *[28.50124619574858, 28.50124619574858, 40.17923847137318],
        *[40.17923847137318, 99.09842777666113, 40.17923847137318, 99.09842777666113],
        *[28.50124619574858, 28.50124619574858],
        *[40.17923847137318, 99.09842777666113, 40.17923847137318, 99.09842777666113],
        *[28.50124619574858, 28.50124619574858],
        *[14.25062309787429, 14.25062309787429, 14.25062309787429, 14.25062309787429],
        *[14.25062309787429, 16.77832748089279, 16.77832748089279],
        *[14.25062309787429, 14.25062309787429, 14.25062309787429, 14.25062309787429],
        *[14.25062309787429, 16.77832748089279, 16.77832748089279],
    ]

    damping: list[float] | None = [
        *[1.814445686584846, 1.814445686584846, 2.5578897650279457],
        *[2.5578897650279457, 6.3088018534966395, 2.5578897650279457, 6.3088018534966395],
        *[1.814445686584846, 1.814445686584846],
        *[2.5578897650279457, 6.3088018534966395, 2.5578897650279457, 6.3088018534966395],
        *[1.814445686584846, 1.814445686584846],
        *[0.907222843292423, 0.907222843292423, 0.907222843292423, 0.907222843292423],
        *[0.907222843292423, 1.06814150219, 1.06814150219],
        *[0.907222843292423, 0.907222843292423, 0.907222843292423, 0.907222843292423],
        *[0.907222843292423, 1.06814150219, 1.06814150219],
    ]

    torque_limits: list[float] | None = [
        *[50.0, 50.0, 88.0],
        *[88.0, 139.0, 88.0, 139.0, 50.0, 50.0],
        *[88.0, 139.0, 88.0, 139.0, 50.0, 50.0],
        *[25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0],
        *[25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0],
    ]
    position_limits: list[list[float]] | None = None


class G1InstinctShadowingPolicyCfg(PolicyCfg):
    """InstinctMJ whole-body shadowing actor exported as actor-only ONNX."""

    policy_type: str = "InstinctShadowingPolicy"
    disable_autoload: bool = True
    robot: str = "g1"

    policy_name: str = "InstinctMJ_WholebodyWalk_20260624"

    obs_dof: DoFConfig = G1InstinctShadowingDoF()
    action_dof: DoFConfig = obs_dof

    action_beta: float = 1.0
    action_scales: list[float] = [
        *[0.43857731392336724, 0.43857731392336724, 0.5475464652142303],
        *[0.5475464652142303, 0.3506614663788243, 0.5475464652142303, 0.3506614663788243],
        *[0.43857731392336724, 0.43857731392336724],
        *[0.5475464652142303, 0.3506614663788243, 0.5475464652142303, 0.3506614663788243],
        *[0.43857731392336724, 0.43857731392336724],
        *[0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.43857731392336724],
        *[0.43857731392336724, 0.07450087032950714, 0.07450087032950714],
        *[0.43857731392336724, 0.43857731392336724, 0.43857731392336724, 0.43857731392336724],
        *[0.43857731392336724, 0.07450087032950714, 0.07450087032950714],
    ]

    motion_files: list[str] = []
    motion_index: int = 0
    start_timestep: int = 0
    max_timestep: int = -1
    num_reference_frames: int = 10
    control_dt: float = 0.02
    use_torso_frame: bool = True

    @property
    def policy_dir(self) -> str:
        return (ASSETS_DIR / f"models/{self.robot}/instinct_shadowing/{self.policy_name}").as_posix()

    @property
    def policy_file(self) -> str:
        return (ASSETS_DIR / f"models/{self.robot}/instinct_shadowing/{self.policy_name}/actor.onnx").as_posix()

    @property
    def normalizer_file(self) -> str:
        return (ASSETS_DIR / f"models/{self.robot}/instinct_shadowing/{self.policy_name}/policy_normalizer.npz").as_posix()
