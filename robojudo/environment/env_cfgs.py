from typing import Literal

from pydantic import Field, model_validator

from robojudo.config import Config
from robojudo.tools.tool_cfgs import DoFConfig, ForwardKinematicCfg, ZedOdometryCfg


class EnvCfg(Config):
    env_type: str  # name of the environment class
    is_sim: bool = False

    urdf: str | None = None
    xml: str
    body_names: list[str] | None = None

    dof: DoFConfig

    forward_kinematic: ForwardKinematicCfg | None = None
    update_with_fk: bool = False
    """Whether to update info from fk"""
    torso_name: str = "torso_link"
    """Name of the torso link, used in fk info extraction"""

    born_place_align: bool = True
    """Whether to align the born place to zero position and heading"""


class MujocoDomainRandCfg(Config):
    enabled: bool = False
    seed: int | None = None
    friction: bool = True
    friction_range: tuple[float, float] = (0.3, 1.6)
    mass: bool = True
    mass_scale_range: tuple[float, float] = (0.9, 1.1)
    com: bool = True
    com_offset: tuple[float, float, float] = (0.02, 0.02, 0.02)
    pd_gains: bool = True
    gain_scale_range: tuple[float, float] = (0.9, 1.1)
    action_delay: bool = True
    # Delay is measured in policy/control steps, not physics substeps.
    action_delay_steps: tuple[int, int] = (0, 2)
    observation_noise: bool = True
    base_ang_vel_noise: float = 0.0
    projected_gravity_noise: float = 0.0
    joint_pos_noise: float = 0.01
    joint_vel_noise: float = 1.0
    encoder_bias_range: tuple[float, float] = (0.0, 0.0)

    @model_validator(mode="after")
    def check_ranges(self):
        for name in ("friction_range", "mass_scale_range", "gain_scale_range"):
            low, high = getattr(self, name)
            if not 0 < low <= high:
                raise ValueError(f"{name} must satisfy 0 < low <= high")
        low, high = self.encoder_bias_range
        if low > high:
            raise ValueError("encoder_bias_range must satisfy low <= high")
        low, high = self.action_delay_steps
        if not 0 <= low <= high:
            raise ValueError("action_delay_steps must satisfy 0 <= low <= high")
        if min(
            *self.com_offset,
            self.base_ang_vel_noise,
            self.projected_gravity_noise,
            self.joint_pos_noise,
            self.joint_vel_noise,
        ) < 0:
            raise ValueError("COM offsets and observation noise amplitudes must be nonnegative")
        return self


class MujocoEnvCfg(EnvCfg):
    env_type: str = "MujocoEnv"
    is_sim: bool = True
    # ====== ENV CONFIGURATION ======
    sim_duration: float = 60.0
    sim_dt: float = 0.001
    sim_decimation: int = 20
    domain_rand: MujocoDomainRandCfg = Field(default_factory=MujocoDomainRandCfg)

    # Optional free-root initialization for policies whose checkpoint only
    # provides the joint default pose.
    init_root_pos: list[float] | None = None
    init_root_quat_wxyz: list[float] | None = None

    visualize_extras: bool = True  # TODO: remove
    headless: bool = False

    random_heading: bool = False
    """Randomize the robot's yaw heading on each spawn/reborn (useful for testing heading alignment)."""

    viewer_lookat_offset: list[float] = [0.0, 0.0, 0.0]
    """Viewer-only offset added to the free-root camera lookat."""

    viewer_geomgroup: list[int] | None = None
    """Optional MuJoCo viewer geom group visibility mask, length 6."""


class RobotEnvCfg(EnvCfg):
    env_type: str = "DummyEnv"
    is_sim: bool = False
    # ====== ENV CONFIGURATION ======
    act: bool = True

    odometry_type: Literal["NONE", "DUMMY", "ZED"] = "NONE"
    zed_cfg: ZedOdometryCfg | None = None
    """ZED odometry config, if odometry_type is "ZED", this must be set"""

    @model_validator(mode="after")
    def check_zed_config(self):
        if self.odometry_type == "ZED" and self.zed_cfg is None:
            raise ValueError("zed_cfg must be set if odometry_type is 'ZED'")
        return self


class UnitreeEnvCfg(RobotEnvCfg):
    """
    Configuration for Unitree Robot environment.
    """

    class UnitreeCfg(Config):
        """Unitree SDK configuration"""

        net_if: str = "eth0"
        """network interface to communicate with the robot"""

        robot: Literal["h1", "g1", "h2"]
        msg_type: Literal["hg", "go"]
        control_mode: str = "position"
        hand_type: Literal["Dex-3", "Inspire", "NONE"] = "NONE"

        lowcmd_topic: str = "rt/lowcmd"
        lowstate_topic: str = "rt/lowstate"

        enable_odometry: bool = False
        sport_state_topic: str = "rt/odommodestate"

        control_dt: float = 0.02
        """control command dt"""

    env_type: str = "UnitreeEnv"  # For unitree_sdk2py
    # env_type: str = "UnitreeCppEnv" # For unitree_cpp
    """UnitreeEnv for unitree_sdk2py, UnitreeCppEnv for unitree_cpp, check README for more details"""

    unitree: UnitreeCfg

    odometry_type: Literal["NONE", "DUMMY", "UNITREE", "ZED"] = "DUMMY"  # pyright: ignore[reportIncompatibleVariableOverride]

    joint2motor_idx: list[int] | None = None
    """Mapping from env dof to motor index, None for direct mapping"""
    weak_motor: list[int] = []

    hand_retarget: None = None  # TODO

    @model_validator(mode="after")
    def check_joint2motor_idx(self):
        if self.joint2motor_idx is not None and len(self.joint2motor_idx) != self.dof.num_dofs:
            raise ValueError("joint2motor_idx length must match dof.num_dofs")
        return self
