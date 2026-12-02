from robojudo.environment.env_cfgs import MujocoEnvCfg

from .h2_env_cfg import H2EnvCfg


class H2MujocoEnvCfg(H2EnvCfg, MujocoEnvCfg):
    env_type: str = MujocoEnvCfg.model_fields["env_type"].default
    is_sim: bool = MujocoEnvCfg.model_fields["is_sim"].default
