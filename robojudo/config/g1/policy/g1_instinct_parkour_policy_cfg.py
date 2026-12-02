from robojudo.config import ASSETS_DIR
from robojudo.config.g1.policy.g1_instinct_shadowing_policy_cfg import G1InstinctShadowingDoF
from robojudo.policy.policy_cfgs import PolicyCfg
from robojudo.tools.tool_cfgs import DoFConfig

_OFFICIAL_PARKOUR_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "waist_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "waist_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "waist_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
]


def _reorder_by_name(values: list[float] | None, src_names: list[str], dst_names: list[str]) -> list[float] | None:
    if values is None:
        return None
    src_by_name = dict(zip(src_names, values, strict=True))
    return [src_by_name[name] for name in dst_names]


class G1OfficialParkourDoF(G1InstinctShadowingDoF):
    """Official instinct_onboard G1_29Dof_TorsoBase simulation joint order."""

    joint_names: list[str] = _OFFICIAL_PARKOUR_JOINT_NAMES
    default_pos: list[float] | None = _reorder_by_name(
        G1InstinctShadowingDoF().default_pos,
        G1InstinctShadowingDoF().joint_names,
        _OFFICIAL_PARKOUR_JOINT_NAMES,
    )
    stiffness: list[float] | None = _reorder_by_name(
        G1InstinctShadowingDoF().stiffness,
        G1InstinctShadowingDoF().joint_names,
        _OFFICIAL_PARKOUR_JOINT_NAMES,
    )
    damping: list[float] | None = _reorder_by_name(
        G1InstinctShadowingDoF().damping,
        G1InstinctShadowingDoF().joint_names,
        _OFFICIAL_PARKOUR_JOINT_NAMES,
    )
    torque_limits: list[float] | None = _reorder_by_name(
        G1InstinctShadowingDoF().torque_limits,
        G1InstinctShadowingDoF().joint_names,
        _OFFICIAL_PARKOUR_JOINT_NAMES,
    )


class G1InstinctParkourPolicyCfg(PolicyCfg):
    """InstinctMJ parkour AMP policy exported as actor + depth encoder ONNX."""

    policy_type: str = "InstinctParkourPolicy"
    disable_autoload: bool = True
    robot: str = "g1"

    policy_name: str = "2026-08-23_12-16-14_8-23-0-edge_stumble"
    policy_dir_override: str | None = None
    export_subdir: str = ""
    use_policy_normalizer: bool = True

    # Parkour is trained on the InstinctMJ torso-base MuJoCo joint order.
    obs_dof: DoFConfig = G1InstinctShadowingDoF()
    action_dof: DoFConfig = obs_dof

    action_beta: float = 1.0
    action_clip: float | None = None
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

    history_length: int = 8
    depth_frames: int = 8
    depth_height: int = 18
    depth_width: int = 32
    depth_input_height: int = 36
    depth_input_width: int = 64
    depth_range: list[float] = [0.0, 2.5]
    depth_output_range: list[float] = [0.0, 1.0]
    depth_crop_region: list[int] = [18, 0, 16, 16]
    constant_depth_value: float = 0.56
    use_torso_frame: bool = False
    init_root_pos: list[float] = [0.0, 0.0, 0.9]
    init_root_quat_wxyz: list[float] = [1.0, 0.0, 0.0, 0.0]

    lin_vel_deadband: float = 0.5
    ang_vel_deadband: float = 0.5
    cmd_px_range: list[float] = [0.5, 0.5]
    cmd_nx_range: list[float] = [0.0, 0.0]
    cmd_py_range: list[float] = [0.0, 0.0]
    cmd_ny_range: list[float] = [0.0, 0.0]
    cmd_pyaw_range: list[float] = [0.0, 1.0]
    cmd_nyaw_range: list[float] = [0.0, 1.0]
    default_command: list[float] = [0.0, 0.0, 0.0]
    # Optional analog command limits, independent of the keyboard presets.
    joystick_command_ranges: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None
    joystick_deadband: float = 0.1
    debug_command_mapping: bool = False
    debug_command_interval: int = 25

    @property
    def policy_dir(self) -> str:
        if self.policy_dir_override is not None:
            return self.policy_dir_override
        return (ASSETS_DIR / f"models/{self.robot}/instinct_parkour/{self.policy_name}").as_posix()

    @property
    def artifact_dir(self) -> str:
        if self.export_subdir:
            return f"{self.policy_dir}/{self.export_subdir}"
        return self.policy_dir

    @property
    def policy_file(self) -> str:
        return f"{self.artifact_dir}/actor.onnx"

    @property
    def depth_encoder_file(self) -> str:
        return f"{self.artifact_dir}/0-depth_encoder.onnx"

    @property
    def normalizer_file(self) -> str | None:
        if not self.use_policy_normalizer:
            return None
        return f"{self.policy_dir}/policy_normalizer.npz"

    @property
    def history_obs_size(self) -> int:
        return 3 + 3 + 3 + self.obs_dof.num_dofs + self.obs_dof.num_dofs + self.action_dof.num_dofs


class G1InstinctNativeAmpParkourPolicyCfg(G1InstinctParkourPolicyCfg):
    """Native AMP four-frame pelvis history and depth, with a sliced checkpoint normalizer."""

    policy_type: str = "InstinctNativeAmpParkourPolicy"
    history_length: int = 4
    observation_xml: str = (
        ASSETS_DIR / "robots/g1/g1_29dof_torsobase_popsicle_parkour_terrain_shoe.xml"
    ).as_posix()


class G1OfficialParkourPolicyCfg(G1InstinctParkourPolicyCfg):
    """Bundled official parkour export: raw/scaled proprio + depth latent."""

    policy_name: str = "official"
    policy_dir_override: str | None = None
    export_subdir: str = ""
    use_policy_normalizer: bool = False

    # Match instinct_onboard.agents.parkour_agent.ParkourAgent defaults.
    ang_vel_deadband: float = 0.15

    obs_dof: DoFConfig = G1OfficialParkourDoF()
    action_dof: DoFConfig = obs_dof
    action_scales: list[float] = _reorder_by_name(
        G1InstinctParkourPolicyCfg().action_scales,
        G1InstinctShadowingDoF().joint_names,
        _OFFICIAL_PARKOUR_JOINT_NAMES,
    )
