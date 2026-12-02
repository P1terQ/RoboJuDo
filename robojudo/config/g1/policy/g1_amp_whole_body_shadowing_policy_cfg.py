from robojudo.config import ASSETS_DIR
from robojudo.config.g1.env.g1_env_cfg import G1_29DoF
from robojudo.policy.policy_cfgs import PolicyCfg
from robojudo.tools.tool_cfgs import DoFConfig


class G1AmpWholeBodyShadowingPolicyCfg(PolicyCfg):
    """AMP_mjlab whole-body shadowing ONNX with bundled reference motion."""

    policy_type: str = "AmpWholeBodyShadowingPolicy"
    disable_autoload: bool = True
    robot: str = "g1"

    policy_name: str = "walk1_subject2_lafan_mjlab_shadowing"

    obs_dof: DoFConfig = G1_29DoF()
    action_dof: DoFConfig = obs_dof

    action_beta: float = 1.0
    action_scales: list[float] = [
        0.351,
        0.351,
        0.548,
        0.351,
        0.439,
        0.439,
        0.351,
        0.351,
        0.548,
        0.351,
        0.439,
        0.439,
        0.548,
        0.439,
        0.439,
        0.439,
        0.439,
        0.439,
        0.439,
        0.439,
        0.290,
        0.290,
        0.439,
        0.439,
        0.439,
        0.439,
        0.439,
        0.290,
        0.290,
    ]

    start_timestep: int = 0
    max_timestep: int = 13065
    num_reference_frames: int = 10
    control_dt: float = 0.02

    @property
    def policy_file(self) -> str:
        policy_file = ASSETS_DIR / f"models/{self.robot}/whole_body_shadowing/{self.policy_name}.onnx"
        return policy_file.as_posix()
