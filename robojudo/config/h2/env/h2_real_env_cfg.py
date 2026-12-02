from typing import Literal

from robojudo.environment.env_cfgs import UnitreeEnvCfg

from .h2_env_cfg import H2EnvCfg


class H2UnitreeCfg(UnitreeEnvCfg.UnitreeCfg):
    robot: Literal["h1", "g1", "h2"] = "h2"

    msg_type: Literal["hg", "go"] = "hg"
    hand_type: Literal["Dex-3", "Inspire", "NONE"] = "NONE"

    enable_odometry: bool = False


class H2RealEnvCfg(H2EnvCfg, UnitreeEnvCfg):
    env_type: str = "UnitreeCppEnv"

    unitree: UnitreeEnvCfg.UnitreeCfg = H2UnitreeCfg(
        net_if="eth0",
    )

    odometry_type: Literal["NONE", "DUMMY", "UNITREE", "ZED"] = "DUMMY"

    # H2EnvCfg keeps head joints before arm joints. The official Unitree H2
    # low-level motor order keeps waist at 12/13/14, arms at 15..28, and head at 29/30.
    joint2motor_idx: list[int] | None = [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        29,
        30,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
    ]
