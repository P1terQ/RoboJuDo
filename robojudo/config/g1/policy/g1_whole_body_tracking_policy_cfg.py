from robojudo.config import ASSETS_DIR
from robojudo.config.g1.policy.g1_beyondmimic_policy_cfg import G1BeyondMimicPolicyCfg


class G1WholeBodyTrackingPolicyCfg(G1BeyondMimicPolicyCfg):
    """G1 whole_body_tracking export loaded through BeyondMimicPolicy."""

    policy_name: str = "jump1_subject1_lafan_isaacgym_wbt"
    max_timestep: int = 12222
    without_state_estimator: bool = True
    use_modelmeta_config: bool = True
    use_motion_from_model: bool = True

    @property
    def policy_file(self) -> str:
        policy_file = ASSETS_DIR / "models" / self.robot / "whole_body_tracking" / f"{self.policy_name}.onnx"
        return policy_file.as_posix()
