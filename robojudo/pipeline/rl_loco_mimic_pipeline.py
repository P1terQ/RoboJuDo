import logging
from collections.abc import Callable
from enum import Enum, auto

import numpy as np

import robojudo.environment
from robojudo.controller import CtrlManager
from robojudo.environment import Environment
from robojudo.pipeline import Pipeline, pipeline_registry
from robojudo.pipeline.pipeline_cfgs import RlLocoMimicPipelineCfg
from robojudo.pipeline.rl_multi_policy_pipeline import PolicyManager, RlMultiPolicyPipeline
from robojudo.pipeline.rl_pipeline import PolicyWrapper
from robojudo.policy import PolicyCfg
from robojudo.tools.dof import DoFAdapter
from robojudo.utils.progress import ProgressBar
from robojudo.utils.util_func import get_gravity_orientation

logger = logging.getLogger(__name__)


class PolicyInterpManager(PolicyManager):
    class InterpState(Enum):
        IDLE = auto()
        START = auto()
        IN_PROGRESS = auto()
        END = auto()

    def __init__(
        self,
        cfg_policy_loco: PolicyCfg,
        cfg_policies: list[PolicyCfg],
        env: Environment,
        loco_dof_pos: np.ndarray | None = None,
        durations_loco_mimic: list[int] | None = None,
        durations_mimic_loco: list[int] | None = None,
        loco_mimic_ready_dof_pos: np.ndarray | None = None,
        durations_loco_ready: list[int] | None = None,
        durations_ready_mimic: list[int] | None = None,
        device: str = "cpu",
    ):
        cfg_policies_all = [cfg_policy_loco] + cfg_policies
        super().__init__(cfg_policies_all, env, device)

        self.policy_loco_id = 0
        self.policy_mimic_num = len(cfg_policies)
        assert self.policy_mimic_num > 0, "At least one mimic policy is required for switching."
        self.policy_mimic_ids = list(range(1, self.policy_mimic_num + 1))
        self.policy_mimic_idx = 0

        # Interpolation variables
        self.interp_state = self.InterpState.IDLE
        self.interp_timestep = 0
        self.interp_durations = [20, 40, 20]  # [start, in-progress, end] in steps
        self.interp_pbar = None
        self.interp_callback_start = None
        self.interp_callback_end = None

        self.loco_dof_pos = (
            loco_dof_pos.copy()
            if loco_dof_pos is not None
            else self.policy_by_id(self.policy_loco_id).get_init_dof_pos()
        )
        self.override_dof_pos = self.loco_dof_pos.copy()
        self.durations_loco_mimic = durations_loco_mimic or [0, 75, 25]
        self.durations_mimic_loco = durations_mimic_loco or [25, 75, 0]
        self.loco_mimic_ready_dof_pos = loco_mimic_ready_dof_pos
        self.durations_loco_ready = durations_loco_ready or self.durations_loco_mimic
        self.durations_ready_mimic = durations_ready_mimic or self.durations_loco_mimic

    @staticmethod
    def _is_immediate_interpolation(durations: list[int]) -> bool:
        return all(duration == 0 for duration in durations)

    def _clear_interpolation(self):
        self.timer.clear()
        if self.interp_pbar:
            self.interp_pbar.close()
            self.interp_pbar = None
        self.interp_state = self.InterpState.IDLE
        self.interp_callback_start = None
        self.interp_callback_end = None

    def _finish_immediate_interpolation(self, get_target_pos, callback_start=None, callback_end=None):
        self._clear_interpolation()
        if callback_start is not None:
            callback_start()
        target_pos = get_target_pos()
        self.interp_start_pos = self.env.dof_pos.copy()
        self.interp_target_pos = target_pos
        self.override_dof_pos = target_pos.copy()
        if callback_end is not None:
            callback_end()

    def _interpolate_init(
        self,
        get_target_pos: Callable[[], np.ndarray],
        durations: list[int],
        callback_start=None,
        callback_end=None,
    ):
        if self._is_immediate_interpolation(durations):
            self._finish_immediate_interpolation(get_target_pos, callback_start, callback_end)
            return

        self.interp_get_target_pos = get_target_pos
        self.interp_durations = durations
        self.interp_callback_start = callback_start
        self.interp_callback_end = callback_end
        self.interp_pbar = ProgressBar("Interpolation", durations[1])

        self.interp_state = self.InterpState.START
        # Starting Tasks
        self.timer.add(self._interpolate_start, delay_steps=durations[0])

    def _interpolate_start(self):
        if self.interp_state != self.InterpState.START:
            return
        if self.interp_callback_start is not None:
            self.interp_callback_start()
            self.interp_callback_start = None

        self.interp_start_pos = self.env.dof_pos.copy()
        self.interp_target_pos = self.interp_get_target_pos()
        self.interp_timestep = 0
        self.interp_state = self.InterpState.IN_PROGRESS

        # logger.debug("Interpolation started.")

    def _interpolate_end(self):
        if self.interp_state != self.InterpState.END:
            return
        self.override_dof_pos = self.interp_target_pos.copy()
        if self.interp_pbar:
            self.interp_pbar.close()
            self.interp_pbar = None
        self.interp_state = self.InterpState.IDLE
        callback_end = self.interp_callback_end
        self.interp_callback_end = None
        if callback_end is not None:
            callback_end()

        # logger.debug("Interpolation ended.")

    def _interpolate_step(self):
        if self.interp_state != self.InterpState.IN_PROGRESS:
            return

        if self.interp_pbar:
            self.interp_pbar.set(self.interp_timestep)

        progress = 1.0 if self.interp_durations[1] <= 0 else self.interp_timestep / self.interp_durations[1]
        alpha = min(progress, 1.0)
        self.override_dof_pos = (1 - alpha) * self.interp_start_pos + alpha * self.interp_target_pos

        if self.interp_timestep < self.interp_durations[1]:
            self.interp_timestep += 1
        else:
            self.interp_state = self.InterpState.END
            end_delay = self.interp_durations[2]
            if end_delay <= 0:
                self._interpolate_end()
            else:
                self.timer.add(self._interpolate_end, delay_steps=end_delay)

    def toggle_mimic_policy(self, delta: int):
        # only switch mimic policy if current policy is locomotion
        if self.current_policy_id != self.policy_loco_id:
            logger.warning("Cannot switch mimic policy when policy is mimic.")
            return

        self.policy_mimic_idx = (self.policy_mimic_idx + delta) % self.policy_mimic_num
        policy_id = self.policy_mimic_ids[self.policy_mimic_idx]
        policy_name = self.policy_by_id(policy_id).name
        logger.info(f"Switch mimic policy to {self.policy_mimic_idx}: {policy_name}")

    def switch_to_loco(self):
        if self.current_policy_id == self.policy_loco_id and self.interp_state == self.InterpState.IDLE:
            logger.warning("Already in locomotion policy.")
            return
        if self.current_policy_id != self.policy_loco_id:
            self.policy_by_id(self.policy_loco_id).reset()
            self.warmup_policy_indices.add(self.policy_loco_id)
        self._interpolate_init(
            get_target_pos=lambda: self.loco_dof_pos,
            durations=self.durations_mimic_loco,
            callback_start=lambda: self.set_policy(self.policy_loco_id),
        )

    def switch_to_mimic(self, callback_start=None, callback_end=None):
        if self.current_policy_id != self.policy_loco_id:
            logger.warning("Already in mimic policy.")
            return
        policy_mimic_id = self.policy_mimic_ids[self.policy_mimic_idx]
        self.policy_by_id(policy_mimic_id).reset()
        self.warmup_policy_indices.add(policy_mimic_id)

        def _finish_switch_to_mimic():
            self.set_policy(policy_mimic_id)
            if hasattr(self.policy, "reset_alignment"):
                self.policy.reset_alignment()
            if callback_start is not None:
                callback_start()
            if callback_end is not None:
                callback_end()

        if self.loco_mimic_ready_dof_pos is not None:

            def _start_ready_to_mimic():
                self._interpolate_init(
                    get_target_pos=lambda: self.policy_by_id(policy_mimic_id).get_init_dof_pos(),
                    durations=self.durations_ready_mimic,
                    callback_end=_finish_switch_to_mimic,
                )

            self._interpolate_init(
                get_target_pos=lambda: self.loco_mimic_ready_dof_pos,
                durations=self.durations_loco_ready,
                callback_end=_start_ready_to_mimic,
            )
            return

        self._interpolate_init(
            get_target_pos=lambda: self.policy_by_id(policy_mimic_id).get_init_dof_pos(),
            durations=self.durations_loco_mimic,
            callback_end=_finish_switch_to_mimic,
        )

    def step(self, env_data, ctrl_data):
        super().step(env_data, ctrl_data)
        self._interpolate_step()


@pipeline_registry.register
class RlLocoMimicPipeline(RlMultiPolicyPipeline):
    cfg: RlLocoMimicPipelineCfg

    @property
    def policy(self) -> PolicyWrapper:
        return self.policy_manager.policy

    def __init__(self, cfg: RlLocoMimicPipelineCfg):
        # Skip RlMultiPolicyPipeline initialization
        Pipeline.__init__(self, cfg=cfg)

        env_class: type[Environment] = getattr(robojudo.environment, self.cfg.env.env_type)
        self.env: Environment = env_class(cfg_env=self.cfg.env, device=self.device)

        self.ctrl_manager = CtrlManager(cfg_ctrls=self.cfg.ctrl, env=self.env, device=self.device)

        # upper body override
        self.num_upper_body_dof = self.cfg.upper_dof_num
        upper_dof_pos_default = self.cfg.upper_dof_pos_default
        self.loco_dof_pos = None
        if override_dof_indices := self.cfg.upper_dof_override_indices:
            self.override_dof_indices = override_dof_indices
        else:
            self.override_dof_indices = list(range(-self.num_upper_body_dof, 0))
        self.loco_mimic_interpolate_all_dofs = self.cfg.loco_mimic_interpolate_all_dofs
        self.all_dof_indices = list(range(self.env.num_dofs))

        loco_mimic_ready_dof_pos = None
        if self.cfg.loco_mimic_ready_dof_pos is not None:
            ready_dof_pos = np.asarray(self.cfg.loco_mimic_ready_dof_pos, dtype=np.float32)
            if ready_dof_pos.shape[0] == self.env.num_dofs:
                loco_mimic_ready_dof_pos = ready_dof_pos
            else:
                if not self.cfg.mimic_policies:
                    raise ValueError("loco_mimic_ready_dof_pos requires a mimic policy for DoF adaptation")
                ready_adapter = DoFAdapter(self.cfg.mimic_policies[0].action_dof.joint_names, self.env.dof_cfg.joint_names)
                loco_mimic_ready_dof_pos = ready_adapter.fit(ready_dof_pos, template=self.env.dof_cfg.default_pos)

        self.policy_manager = PolicyInterpManager(
            cfg_policy_loco=self.cfg.loco_policy,
            cfg_policies=self.cfg.mimic_policies,
            env=self.env,
            loco_dof_pos=self.loco_dof_pos,
            durations_loco_mimic=self.cfg.durations_loco_mimic,
            durations_mimic_loco=self.cfg.durations_mimic_loco,
            loco_mimic_ready_dof_pos=loco_mimic_ready_dof_pos,
            durations_loco_ready=self.cfg.durations_loco_ready,
            durations_ready_mimic=self.cfg.durations_ready_mimic,
            device=self.device,
        )
        self.loco_dof_pos = self.policy_manager.loco_dof_pos
        if upper_dof_pos_default:
            self.loco_dof_pos = self.loco_dof_pos.copy()
            self.loco_dof_pos[-self.num_upper_body_dof :] = upper_dof_pos_default
            self.policy_manager.loco_dof_pos = self.loco_dof_pos.copy()
            self.policy_manager.override_dof_pos = self.loco_dof_pos.copy()
        self.env.update_dof_cfg(override_cfg=self.policy.cfg_action_dof)
        self.visualizer = self.env.visualizer

        self.freq = self.cfg.loco_policy.freq
        self.dt = 1.0 / self.freq

        self.policy_locomotion_mimic_flag = 0  # 0: locomotion, 1: mimic
        self._safety_damping_active = False
        self._manual_loco_recovery_active = False
        self._mimic_ready_active = False
        self._mimic_ready_step = 0
        self._mimic_ready_steps = max(int(round(self.cfg.mimic_ready_duration_s * self.freq)), 0)
        self._mimic_ready_indices, self._mimic_ready_target = self._build_mimic_ready_target()
        self._mimic_ready_start = None
        self._pending_mimic_uses_kungfubot = False

        self.self_check()
        self.reset()

    def reset(self):
        super().reset()
        self._cancel_mimic_ready()
        self._pause_kungfubot_motion()

    def _build_mimic_ready_target(self) -> tuple[np.ndarray, np.ndarray | None]:
        if self.cfg.mimic_ready_dof_pos is None:
            return np.asarray([], dtype=np.int64), None

        ready_pos = np.asarray(self.cfg.mimic_ready_dof_pos, dtype=np.float32)
        if self.cfg.mimic_ready_joint_names:
            name_to_idx = {name: idx for idx, name in enumerate(self.env.dof_cfg.joint_names)}
            missing_names = [name for name in self.cfg.mimic_ready_joint_names if name not in name_to_idx]
            if missing_names:
                raise ValueError(f"mimic_ready_joint_names contains unknown joints: {missing_names}")
            indices = np.asarray([name_to_idx[name] for name in self.cfg.mimic_ready_joint_names], dtype=np.int64)
            return indices, ready_pos

        if ready_pos.shape[0] != self.env.num_dofs:
            raise ValueError(
                "mimic_ready_dof_pos must either match mimic_ready_joint_names length "
                f"or contain all {self.env.num_dofs} DoFs"
            )
        return np.arange(self.env.num_dofs, dtype=np.int64), ready_pos

    def _mimic_ready_enabled(self) -> bool:
        return self._mimic_ready_steps > 0 and self._mimic_ready_target is not None and len(self._mimic_ready_indices) > 0

    def _mimic_policy_name(self, policy_id: int | None = None) -> str:
        policy_id = policy_id or self.policy_manager.policy_mimic_ids[self.policy_manager.policy_mimic_idx]
        cfg_policy = self.policy_manager.policy_by_id(policy_id).policy.cfg_policy
        return str(getattr(cfg_policy, "policy_name", self.policy_manager.policy_by_id(policy_id).name))

    @staticmethod
    def _name_matches_prefixes(name: str, prefixes: list[str]) -> bool:
        return any(name.startswith(prefix) for prefix in prefixes)

    def _active_mimic_matches_prefixes(self, prefixes: list[str]) -> bool:
        return self._name_matches_prefixes(self._mimic_policy_name(), prefixes)

    def _mimic_ready_enabled_for_active_policy(self) -> bool:
        if not self._mimic_ready_enabled():
            return False
        prefixes = self.cfg.mimic_ready_policy_prefixes
        return not prefixes or self._active_mimic_matches_prefixes(prefixes)

    def _use_short_motion_transition_for_active_policy(self) -> bool:
        prefixes = self.cfg.short_motion_policy_prefixes
        return bool(prefixes) and self._active_mimic_matches_prefixes(prefixes)

    def _override_transition_durations(self, durations_loco_mimic: list[int], durations_mimic_loco: list[int]):
        self.policy_manager.durations_loco_mimic = durations_loco_mimic
        self.policy_manager.durations_mimic_loco = durations_mimic_loco
        self.policy_manager.durations_loco_ready = durations_loco_mimic
        self.policy_manager.durations_ready_mimic = durations_loco_mimic

    def _set_transition_durations_for_active_mimic(self):
        if self._use_short_motion_transition_for_active_policy():
            self._override_transition_durations(
                self.cfg.short_motion_durations_loco_mimic,
                self.cfg.short_motion_durations_mimic_loco,
            )
        else:
            self._override_transition_durations(
                self.cfg.durations_loco_mimic,
                self.cfg.durations_mimic_loco,
            )

    def _cancel_mimic_ready(self):
        self._mimic_ready_active = False
        self._mimic_ready_step = 0
        self._mimic_ready_start = None
        self._pending_mimic_uses_kungfubot = False

    def _start_mimic_ready(self, uses_kungfubot: bool) -> bool:
        if not self._mimic_ready_enabled_for_active_policy():
            return False
        if self.policy_manager.current_policy_id != self.policy_manager.policy_loco_id:
            return False

        self._mimic_ready_active = True
        self._mimic_ready_step = -1
        self._mimic_ready_start = self.env.dof_pos[self._mimic_ready_indices].astype(np.float32)
        self._pending_mimic_uses_kungfubot = uses_kungfubot
        self.policy_locomotion_mimic_flag = 0
        if uses_kungfubot:
            self._restart_kungfubot_motion(play=False)
        logger.info(f"Entering mimic ready stance for {self._mimic_ready_steps} steps before policy switch.")
        return True

    def _finish_mimic_ready(self):
        uses_kungfubot = self._pending_mimic_uses_kungfubot
        self._cancel_mimic_ready()
        self.policy_manager.switch_to_mimic(
            callback_start=lambda: setattr(self, "policy_locomotion_mimic_flag", 1),
            callback_end=(lambda: self._restart_kungfubot_motion(play=True)) if uses_kungfubot else None,
        )

    def _mimic_ready_alpha(self) -> float:
        if self._mimic_ready_steps <= 1:
            return 1.0
        progress = np.clip(self._mimic_ready_step / (self._mimic_ready_steps - 1), 0.0, 1.0)
        return float(progress * progress * (3.0 - 2.0 * progress))

    def _apply_mimic_ready_target(self, pd_target: np.ndarray):
        if not self._mimic_ready_active or self._mimic_ready_start is None or self._mimic_ready_target is None:
            return
        alpha = self._mimic_ready_alpha()
        ready_target = (1.0 - alpha) * self._mimic_ready_start + alpha * self._mimic_ready_target
        pd_target[self._mimic_ready_indices] = ready_target

    def _advance_mimic_ready(self):
        if not self._mimic_ready_active:
            return
        self._mimic_ready_step += 1
        if self._mimic_ready_step >= self._mimic_ready_steps:
            self._finish_mimic_ready()

    def _kungfubot_motion_ctrl(self):
        ctrl = getattr(getattr(self.ctrl_manager, "controllers", {}), "MotionKungfuBotCtrl", None)
        return None if ctrl is None else ctrl.inst

    def _active_mimic_uses_kungfubot(self) -> bool:
        policy_mimic_id = self.policy_manager.policy_mimic_ids[self.policy_manager.policy_mimic_idx]
        policy_wrapper = self.policy_manager.policy_by_id(policy_mimic_id)
        cfg_policy = policy_wrapper.policy.cfg_policy
        return policy_wrapper.name.startswith("KungfuBotGeneralPolicy") or bool(
            getattr(cfg_policy, "uses_kungfubot_motion_ctrl", False)
        )

    def _restart_kungfubot_motion(self, play: bool = True):
        if ctrl := self._kungfubot_motion_ctrl():
            ctrl.restart(play=play)

    def _pause_kungfubot_motion(self):
        if ctrl := self._kungfubot_motion_ctrl():
            ctrl.restart(play=False)

    def _set_damping_gains(self):
        if hasattr(self.env, "set_gains"):
            self.env.set_gains(
                np.zeros(self.env.num_dofs, dtype=np.float32),
                np.ones(self.env.num_dofs, dtype=np.float32) * self.cfg.safety_damping_gain,
            )

    def _enter_safety_damping(self, angle: float):
        logger.error(
            f"Robot tilt angle {angle:.3f} rad exceeded {self.cfg.safety_angle_threshold:.3f} rad; "
            "entering damping mode. Press loco switch to start recovery policy."
        )
        self._cancel_mimic_ready()
        self._safety_damping_active = True
        self._manual_loco_recovery_active = False
        self.policy_locomotion_mimic_flag = 0
        self.policy_manager.interp_state = self.policy_manager.InterpState.IDLE
        if hasattr(self.env, "set_damping_mode"):
            try:
                self.env.set_damping_mode(self.cfg.safety_damping_gain)  # pyright: ignore[reportAttributeAccessIssue]
            except TypeError:
                self.env.set_damping_mode()  # pyright: ignore[reportAttributeAccessIssue]
                self._set_damping_gains()
        else:
            self._set_damping_gains()

    def _exit_safety_damping_to_loco(self):
        if not self._safety_damping_active:
            return
        self._cancel_mimic_ready()
        logger.warning("Leaving safety damping; manual loco recovery is now controlling.")
        self._safety_damping_active = False
        self._manual_loco_recovery_active = True
        self.policy_locomotion_mimic_flag = 0
        self.policy_manager.policy_by_id(self.policy_manager.policy_loco_id).reset()
        self.policy_manager.set_policy(self.policy_manager.policy_loco_id)
        self.policy_manager.interp_state = self.policy_manager.InterpState.IDLE

    def _restore_policy_gains(self):
        if hasattr(self.env, "set_gains"):
            self.env.set_gains(self.env.stiffness, self.env.damping)

    def _set_zero_torque_mode(self):
        if hasattr(self.env, "set_zero_torque_mode"):
            self.env.set_zero_torque_mode()  # pyright: ignore[reportAttributeAccessIssue]
            if hasattr(self.env, "enabled"):
                self.env.enabled = False
        else:
            self.env.shutdown()

    def post_step_callback(self, env_data, ctrl_data, extras, pd_target, active_policy=None):
        self.timestep += 1
        active_policy = active_policy or self.policy

        commands = ctrl_data.get("COMMANDS", [])

        # Handle policy CALLBACK
        for callback in extras.get("CALLBACK", []):
            match callback:
                case "[MOTION_DONE]":
                    if self.policy_locomotion_mimic_flag == 1 and not self._safety_damping_active:
                        commands.append("[POLICY_LOCO]")
                        logger.info("Mimic motion done, switch to locomotion policy.")

        for command in commands:
            match command:
                case "[SHUTDOWN]":
                    logger.warning("Emergency zero torque!")
                    self._cancel_mimic_ready()
                    self._set_zero_torque_mode()
                case "[SIM_REBORN]":
                    if hasattr(self.env, "reborn"):
                        logger.warning("Simulation Env reborn!")
                        self._cancel_mimic_ready()
                        self.env.reborn()  # pyright: ignore[reportAttributeAccessIssue]
                case "[SIM_RANDOM_FALL]":
                    if hasattr(self.env, "random_fall"):
                        logger.warning("Simulation Env random fall!")
                        self._cancel_mimic_ready()
                        self.env.random_fall()  # pyright: ignore[reportAttributeAccessIssue]
                    else:
                        logger.warning("Current environment does not support random fall reset.")
                case cmd if cmd.startswith("[POLICY_SWITCH]"):
                    if self._mimic_ready_active:
                        logger.warning("Ignoring mimic policy switch while ready stance is active.")
                        continue
                    switch_target = cmd.split(",")[1]
                    if switch_target == "NEXT":
                        self.policy_manager.toggle_mimic_policy(1)
                    elif switch_target == "LAST":
                        self.policy_manager.toggle_mimic_policy(-1)
                case "[POLICY_LOCO]":
                    self._cancel_mimic_ready()
                    self._exit_safety_damping_to_loco()
                    self.policy_locomotion_mimic_flag = 0
                    self._restore_policy_gains()
                    self._pause_kungfubot_motion()
                    if not self._manual_loco_recovery_active:
                        self._set_transition_durations_for_active_mimic()
                        self.policy_manager.switch_to_loco()
                case "[POLICY_MIMIC]":
                    if self._safety_damping_active or self._manual_loco_recovery_active:
                        logger.warning("Ignoring mimic switch while safety recovery is active.")
                        continue
                    if self._mimic_ready_active:
                        logger.warning("Mimic ready stance is already active.")
                        continue
                    uses_kungfubot = self._active_mimic_uses_kungfubot()
                    self._set_transition_durations_for_active_mimic()
                    if self._start_mimic_ready(uses_kungfubot):
                        continue
                    if uses_kungfubot:
                        self._restart_kungfubot_motion(play=False)
                    self.policy_manager.switch_to_mimic(
                        callback_start=lambda: setattr(self, "policy_locomotion_mimic_flag", 1),
                        callback_end=(lambda: self._restart_kungfubot_motion(play=True)) if uses_kungfubot else None
                    )

        self.ctrl_manager.post_step_callback(ctrl_data)

        active_policy.post_step_callback(commands)
        self._log_mimic_timestep()
        if self.visualizer is not None:
            if hasattr(active_policy.policy, "clear_reference_shadow"):
                active_policy.debug_viz(self.visualizer, env_data, ctrl_data, extras)
            else:
                for policy_wrapper in self.policy_manager.policies:
                    clear_reference_shadow = getattr(policy_wrapper.policy, "clear_reference_shadow", None)
                    if clear_reference_shadow is not None:
                        clear_reference_shadow(self.visualizer)
                active_policy.debug_viz(self.visualizer, env_data, ctrl_data, extras)

        # # Handle policy switch after step to avoid mid-step change
        self.policy_manager.step(env_data, ctrl_data)
        self._advance_mimic_ready()

        self.safety_check()
        if self.cfg.debug.log_obs:
            self.debug_logger.log(
                env_data=env_data,
                ctrl_data=ctrl_data,
                extras=extras,
                pd_target=pd_target,
                timestep=self.timestep,
            )

    def safety_check(self):
        if not self.do_safety_check:
            return
        if not self.cfg.recoverable_safety_check:
            return super().safety_check()

        gravity_ori = get_gravity_orientation(self.env.base_quat)
        angle = np.arccos(np.clip(-gravity_ori[2], -1.0, 1.0))
        threshold = self.cfg.safety_angle_threshold

        if abs(angle) < 0.8 * threshold:
            if self._manual_loco_recovery_active:
                logger.warning("Safety recovery cleared; mimic switching is available again.")
            self._manual_loco_recovery_active = False
            return

        if abs(angle) <= threshold or self._safety_damping_active or self._manual_loco_recovery_active:
            return

        self._enter_safety_damping(angle)

    def _log_mimic_timestep(self):
        interval = self.cfg.print_mimic_timestep_interval
        if not self.cfg.env.is_sim or interval <= 0:
            return
        if self.policy_manager.current_policy_id == self.policy_manager.policy_loco_id:
            return
        policy = self.policy.policy
        if not hasattr(policy, "timestep"):
            return

        timestep = int(policy.timestep)
        start_timestep = int(getattr(policy.cfg_policy, "start_timestep", 0))
        max_timestep = int(getattr(policy, "max_timestep", -1))
        elapsed = max(timestep - start_timestep, 0)
        if elapsed <= 1 or elapsed % interval == 0:
            policy_name = getattr(policy.cfg_policy, "policy_name", policy.__class__.__name__)
            logger.info(
                "[MIMIC_TIMESTEP] "
                f"{policy_name}: t={timestep}, elapsed={elapsed}, start={start_timestep}, end={max_timestep}"
            )

    def step(self, dry_run=False):
        self.env.update()
        env_data = self.env.get_data()
        ctrl_data = self.ctrl_manager.get_ctrl_data(env_data)

        commands = ctrl_data.get("COMMANDS", [])
        if len(commands) > 0:
            logger.info(f"{'=' * 10} COMMANDS {'=' * 10}\n{commands}")

        if self._mimic_ready_active and self.cfg.mimic_ready_zero_loco_command:
            ctrl_data["loco_command_override"] = np.zeros(3, dtype=np.float32)

        if self.policy_manager.current_policy_id == self.policy_manager.policy_loco_id:
            ctrl_data["ref_dof_pos"] = self.policy.obs_adapter.fit(self.policy_manager.override_dof_pos)

        active_policy = self.policy
        obs, extras = active_policy.get_observation(env_data, ctrl_data)

        pd_target = active_policy.get_pd_target(obs)

        if self.policy_manager.current_policy_id == self.policy_manager.policy_loco_id:
            interp_active = self.policy_manager.interp_state != self.policy_manager.InterpState.IDLE
            override_indices = (
                self.all_dof_indices
                if self.loco_mimic_interpolate_all_dofs and interp_active
                else self.override_dof_indices
            )
            if interp_active or self.cfg.hold_loco_override_dofs:
                pd_target[override_indices] = self.policy_manager.override_dof_pos[override_indices]
            self._apply_mimic_ready_target(pd_target)

        if self._safety_damping_active:
            pd_target = env_data.dof_pos.copy()

        if not dry_run:
            self.env.step(pd_target, extras.get("hand_pose", None))
            # logger.debug(pd_target)

        self.post_step_callback(env_data, ctrl_data, extras, pd_target, active_policy=active_policy)

    def prepare(self):
        init_motor_angle = self.loco_dof_pos.copy()
        super().prepare(init_motor_angle=init_motor_angle)


if __name__ == "__main__":
    pass
