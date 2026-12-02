from robojudo.config.h2.env.h2_env_cfg import H2DoF
from robojudo.policy.policy_cfgs import AmpMjlabPolicyCfg
from robojudo.tools.tool_cfgs import DoFConfig


class H2AmpMjlabPolicyCfg(AmpMjlabPolicyCfg):
    robot: str = "h2"
    policy_name: str = "Unitree-H2-AMP-Flat-Loco_model_110000"


    obs_dof: DoFConfig = H2DoF()
    action_dof: DoFConfig = obs_dof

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

    commands_map: list[list[float]] = [
        [-1.5, 0.0, 3.0],
        [1.0, 0.0, -1.0],
        [1.57, 0.0, -1.57],
    ]
    command_deadband: float | None = 0.10
    debug_command_mapping: bool = True
