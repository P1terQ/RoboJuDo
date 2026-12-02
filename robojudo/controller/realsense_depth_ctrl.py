import logging

import numpy as np

from robojudo.controller import Controller, ctrl_registry
from robojudo.controller.ctrl_cfgs import RealSenseDepthCtrlCfg

logger = logging.getLogger(__name__)


@ctrl_registry.register
class RealSenseDepthCtrl(Controller):
    cfg_ctrl: RealSenseDepthCtrlCfg

    def __init__(self, cfg_ctrl: RealSenseDepthCtrlCfg, env=None, device="cpu"):
        super().__init__(cfg_ctrl=cfg_ctrl, env=env, device=device)
        self.pipeline = None
        self.depth_scale = 1.0
        if self.cfg_ctrl.enabled:
            self._start_camera()
        else:
            logger.warning("RealSenseDepthCtrl is disabled; parkour policy will use its fallback depth input.")

    def _start_camera(self):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            if self.cfg_ctrl.required:
                raise ModuleNotFoundError("pyrealsense2 is required when RealSenseDepthCtrl.enabled=True") from exc
            logger.warning("pyrealsense2 unavailable; parkour policy will use fallback depth input.")
            return

        self.rs = rs
        self.pipeline = rs.pipeline()
        config = rs.config()
        if self.cfg_ctrl.serial:
            config.enable_device(self.cfg_ctrl.serial)
        config.enable_stream(
            rs.stream.depth,
            self.cfg_ctrl.width,
            self.cfg_ctrl.height,
            rs.format.z16,
            self.cfg_ctrl.fps,
        )
        profile = self.pipeline.start(config)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        try:
            self.pipeline.wait_for_frames(1000)
        except Exception:
            logger.warning("RealSense warmup did not return a frame within 1s; continuing.")

    def reset(self):
        return

    def get_data(self):
        if self.pipeline is None:
            return {}
        frames = self.pipeline.wait_for_frames(self.cfg_ctrl.timeout_ms)
        depth_frame = frames.get_depth_frame()
        if depth_frame is None:
            if self.cfg_ctrl.required:
                raise RuntimeError("RealSense depth frame is unavailable")
            return {}
        depth_image = np.asanyarray(depth_frame.get_data(), dtype=np.float32) * self.depth_scale
        return {"depth_image": depth_image}

    def post_step_callback(self, commands: list[str] | None = None):
        if commands and "[SHUTDOWN]" in commands:
            self.shutdown()

    def shutdown(self):
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None
