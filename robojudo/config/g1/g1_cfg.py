from robojudo.config import cfg_registry
from robojudo.controller.ctrl_cfgs import JoystickCtrlCfg, KeyboardCtrlCfg, UnitreeCtrlCfg
from robojudo.pipeline.pipeline_cfgs import RlLocoMimicPipelineCfg, RlPipelineCfg

from .env.g1_mujuco_env_cfg import G1MujocoEnvCfg
from .env.g1_real_env_cfg import G1RealEnvCfg, G1UnitreeCfg
from .policy.g1_amp_mjlab_policy_cfg import G1AmpMjlabPolicyCfg
from .policy.g1_asap_policy_cfg import G1AsapPolicyCfg
from .policy.g1_unitree_policy_cfg import G1UnitreePolicyCfg, G1UnitreeWoGaitPolicyCfg


@cfg_registry.register
class g1(RlPipelineCfg):
    """Basic G1 simulation configuration retained for LocoMimic development."""

    robot: str = "g1"
    env: G1MujocoEnvCfg = G1MujocoEnvCfg()
    ctrl: list[JoystickCtrlCfg | KeyboardCtrlCfg] = [JoystickCtrlCfg()]
    policy: G1UnitreeWoGaitPolicyCfg = G1UnitreeWoGaitPolicyCfg()


@cfg_registry.register
class g1_real(g1):
    """Basic G1 UnitreeCpp real-robot configuration."""

    env: G1RealEnvCfg = G1RealEnvCfg(
        env_type="UnitreeCppEnv",
        unitree=G1UnitreeCfg(net_if="eth0"),
    )
    ctrl: list[UnitreeCtrlCfg] = [UnitreeCtrlCfg()]
    do_safety_check: bool = True


@cfg_registry.register
class g1_locomimic(RlLocoMimicPipelineCfg):
    """Basic G1 Unitree locomotion plus ASAP mimic configuration."""

    robot: str = "g1"
    env: G1MujocoEnvCfg = G1MujocoEnvCfg()
    ctrl: list[KeyboardCtrlCfg | JoystickCtrlCfg] = [
        KeyboardCtrlCfg(triggers_extra={"]": "[POLICY_LOCO]", "[": "[POLICY_MIMIC]"}),
        JoystickCtrlCfg(triggers_extra={"RB+Down": "[POLICY_LOCO]", "RB+Up": "[POLICY_MIMIC]"}),
    ]
    loco_policy: G1UnitreePolicyCfg = G1UnitreePolicyCfg()
    mimic_policies: list[G1AsapPolicyCfg] = [G1AsapPolicyCfg()]


@cfg_registry.register
class g1_amp_mjlab(RlPipelineCfg):
    """G1 AMP locomotion policy used by the whole-body LocoMimic task."""

    robot: str = "g1"
    env: G1MujocoEnvCfg = G1MujocoEnvCfg(forward_kinematic=None, update_with_fk=False, born_place_align=True)
    ctrl: list[KeyboardCtrlCfg | JoystickCtrlCfg] = [KeyboardCtrlCfg()]
    policy: G1AmpMjlabPolicyCfg = G1AmpMjlabPolicyCfg()
