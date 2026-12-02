import logging
from collections import deque

import mujoco
import numpy as np

from robojudo.controller import Controller, ctrl_registry
from robojudo.controller.ctrl_cfgs import MujocoDepthCtrlCfg

logger = logging.getLogger(__name__)


@ctrl_registry.register
class MujocoDepthCtrl(Controller):
    cfg_ctrl: MujocoDepthCtrlCfg

    def __init__(self, cfg_ctrl: MujocoDepthCtrlCfg, env=None, device="cpu"):
        super().__init__(cfg_ctrl=cfg_ctrl, env=env, device=device)
        self._history = deque(maxlen=self.cfg_ctrl.history_length)
        self._camera_id = -1
        self._renderer = None
        self._cv2 = None
        self._depth_viz_enabled = False
        self._depth_viz_frame_count = 0
        self._base_camera_pos = np.asarray(self.cfg_ctrl.offset_pos, dtype=np.float64)
        kernel_1d = np.exp(-0.5 * np.square(np.arange(-1, 2, dtype=np.float32)))
        kernel_1d /= np.sum(kernel_1d)
        self._blur_kernel = np.outer(kernel_1d, kernel_1d).astype(np.float32)

        if self.cfg_ctrl.enabled:
            self._init_renderer()
        else:
            logger.warning("MujocoDepthCtrl is disabled; parkour policy will use fallback depth input.")

        if self.cfg_ctrl.visualize_depth:
            self._init_depth_visualizer()

    def _init_depth_visualizer(self) -> None:
        import os

        if self.env is not None and getattr(getattr(self.env, "cfg_env", None), "headless", False):
            logger.warning("Depth visualization disabled because MuJoCo env is headless.")
            return
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            logger.warning("Depth visualization disabled because no display is available.")
            return
        display = os.environ.get("DISPLAY", "")
        if display.startswith(":"):
            display_id = display.split(".", maxsplit=1)[0].lstrip(":")
            if display_id and not os.path.exists(f"/tmp/.X11-unix/X{display_id}"):
                logger.warning("Depth visualization disabled because DISPLAY=%s is not reachable.", display)
                return
        try:
            import cv2 as cv

            self._cv2 = cv
            self._depth_viz_enabled = True
            cv.namedWindow(self.cfg_ctrl.visualize_depth_window, cv.WINDOW_NORMAL)
            logger.info("OpenCV depth visualization started (window: %s).", self.cfg_ctrl.visualize_depth_window)
            return
        except Exception as exc:
            logger.warning("Depth visualization disabled because window init failed: %s", exc)

    def _init_renderer(self) -> None:
        if self.env is None or not hasattr(self.env, "model"):
            logger.warning("MujocoDepthCtrl requires a MuJoCo env; parkour policy will use fallback depth input.")
            return
        self._camera_id = mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_CAMERA, self.cfg_ctrl.camera_name)
        if self._camera_id < 0:
            logger.warning(
                "MujocoDepthCtrl could not find camera '%s'; parkour policy will use fallback depth input.",
                self.cfg_ctrl.camera_name,
            )
            return

        self.env.model.cam_pos[self._camera_id] = self._base_camera_pos
        try:
            self._renderer = mujoco.Renderer(
                self.env.model,
                height=int(self.cfg_ctrl.render_height),
                width=int(self.cfg_ctrl.render_width),
            )
            self._renderer.enable_depth_rendering()
            logger.info(
                "MuJoCo renderer depth started (camera=%s, render=%dx%d, processed=%dx%d).",
                self.cfg_ctrl.camera_name,
                self.cfg_ctrl.render_width,
                self.cfg_ctrl.render_height,
                self.cfg_ctrl.width,
                self.cfg_ctrl.height,
            )
        except Exception as exc:
            self._camera_id = -1
            self._renderer = None
            logger.warning("MujocoDepthCtrl renderer init failed; parkour policy will use fallback depth input: %s", exc)

    def reset(self):
        self._history.clear()
        self._apply_camera_randomization()

    def _apply_camera_randomization(self) -> None:
        if self._camera_id < 0:
            return
        pos = self._base_camera_pos.copy()
        if self.cfg_ctrl.randomize_camera:
            pos_range = np.asarray(self.cfg_ctrl.camera_pos_noise_range, dtype=np.float64)
            if np.any(pos_range > 0.0):
                pos += np.random.uniform(-pos_range, pos_range)
        self.env.model.cam_pos[self._camera_id] = pos

    def _render_frame(self) -> np.ndarray:
        self._apply_camera_randomization()
        self._renderer.update_scene(self.env.data, camera=self.cfg_ctrl.camera_name)
        depth = np.asarray(self._renderer.render(), dtype=np.float32)
        depth = np.nan_to_num(depth, nan=0.0, posinf=float(self.cfg_ctrl.max_distance), neginf=0.0)
        depth[depth < 0.0] = 0.0
        return depth

    def _postprocess(self, depth: np.ndarray) -> np.ndarray:
        if depth.shape != (self.cfg_ctrl.height, self.cfg_ctrl.width):
            depth = self._resize_depth_nearest(depth, self.cfg_ctrl.height, self.cfg_ctrl.width)

        top, bottom, left, right = self.cfg_ctrl.crop_region
        h, w = depth.shape
        depth = depth[top : h - bottom if bottom > 0 else h, left : w - right if right > 0 else w]

        if self.cfg_ctrl.randomize_depth:
            if self.cfg_ctrl.depth_noise_std > 0.0:
                noise = np.random.normal(0.0, self.cfg_ctrl.depth_noise_std, depth.shape).astype(np.float32)
                depth = depth.astype(np.float32) + noise
            if self.cfg_ctrl.depth_dropout_prob > 0.0:
                dropout = np.random.random(depth.shape) < self.cfg_ctrl.depth_dropout_prob
                depth = depth.copy()
                depth[dropout] = 0.0

        if self.cfg_ctrl.inpaint_invalid_depth:
            depth = self._inpaint_invalid_depth(depth)

        if self.cfg_ctrl.gaussian_blur:
            depth = self._gaussian_blur_3x3(depth)

        depth_min, depth_max = self.cfg_ctrl.depth_range
        out_min, out_max = self.cfg_ctrl.output_range
        depth = np.clip(depth, depth_min, depth_max)
        depth = (depth - depth_min) / max(depth_max - depth_min, 1e-6)
        depth = depth * (out_max - out_min) + out_min
        return depth.astype(np.float32)

    @staticmethod
    def _resize_depth_nearest(depth: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        src_h, src_w = depth.shape
        row_idx = np.floor((np.arange(target_h, dtype=np.float32) + 0.5) * src_h / target_h).astype(np.int64)
        col_idx = np.floor((np.arange(target_w, dtype=np.float32) + 0.5) * src_w / target_w).astype(np.int64)
        row_idx = np.clip(row_idx, 0, src_h - 1)
        col_idx = np.clip(col_idx, 0, src_w - 1)
        return depth[row_idx[:, None], col_idx[None, :]].astype(np.float32)

    def _inpaint_invalid_depth(self, depth: np.ndarray) -> np.ndarray:
        threshold = float(self.cfg_ctrl.invalid_depth_threshold)
        invalid_mask = (depth < threshold).astype(np.uint8)
        if not invalid_mask.any():
            return depth
        if self._cv2 is None:
            try:
                import cv2 as cv

                self._cv2 = cv
            except Exception:
                self._cv2 = None
        if self._cv2 is not None:
            return self._cv2.inpaint(depth.astype(np.float32), invalid_mask, inpaintRadius=3, flags=self._cv2.INPAINT_NS)

        valid = depth.copy()
        if np.any(invalid_mask == 0):
            valid[invalid_mask.astype(bool)] = float(np.mean(depth[invalid_mask == 0]))
        return valid

    def _gaussian_blur_3x3(self, depth: np.ndarray) -> np.ndarray:
        padded = np.pad(depth, ((1, 1), (1, 1)), mode="edge")
        blurred = np.zeros_like(depth, dtype=np.float32)
        for row in range(3):
            for col in range(3):
                blurred += self._blur_kernel[row, col] * padded[row : row + depth.shape[0], col : col + depth.shape[1]]
        return blurred

    def _selected_history(self) -> np.ndarray:
        while len(self._history) < self.cfg_ctrl.history_length:
            self._history.appendleft(self._history[0].copy())

        history = list(self._history)
        offsets = np.arange(
            0,
            self.cfg_ctrl.num_output_frames * self.cfg_ctrl.history_skip_frames,
            self.cfg_ctrl.history_skip_frames,
            dtype=np.int64,
        )[::-1]
        indices = [len(history) - int(offset) - 1 for offset in offsets]
        return np.stack([history[index] for index in indices], axis=0).astype(np.float32)

    def _visualize_depth(self, frame: np.ndarray, is_raw_depth: bool = False) -> None:
        if not self._depth_viz_enabled or self._cv2 is None:
            return

        try:
            pixel_values = self._depth_to_uint8(frame, is_raw_depth=is_raw_depth)
            scale = max(int(self.cfg_ctrl.visualize_depth_scale), 1)
            if scale > 1:
                pixel_values = self._cv2.resize(
                    pixel_values, None, fx=scale, fy=scale, interpolation=self._cv2.INTER_NEAREST
                )
            self._cv2.imshow(self.cfg_ctrl.visualize_depth_window, pixel_values)
            self._cv2.waitKey(max(int(self.cfg_ctrl.visualize_depth_wait_ms), 1))
        except Exception as exc:
            logger.warning("OpenCV display failed: %s", exc)
            self._shutdown_depth_visualizer()

    def _depth_to_uint8(self, frame: np.ndarray, is_raw_depth: bool = False) -> np.ndarray:
        depth = np.asarray(frame, dtype=np.float32)
        if is_raw_depth:
            depth = np.clip(depth / max(float(self.cfg_ctrl.max_distance), 1e-6), 0.0, 1.0)
        else:
            depth = np.clip(depth, 0.0, 1.0)
        return (depth * 255.0).astype(np.uint8)

    def get_data(self):
        if not self.cfg_ctrl.enabled or self._camera_id < 0 or self._renderer is None:
            return {}
        raw_frame = self._render_frame()
        frame = self._postprocess(raw_frame)
        self._depth_viz_frame_count += 1
        viz_frame = raw_frame if self.cfg_ctrl.visualize_depth_raw else frame
        self._visualize_depth(viz_frame, is_raw_depth=self.cfg_ctrl.visualize_depth_raw)
        self._history.append(frame)
        return {
            "depth_image": frame,
            "depth_history": self._selected_history(),
        }

    def post_step_callback(self, commands: list[str] | None = None):
        if commands and "[SHUTDOWN]" in commands:
            self._shutdown_depth_visualizer()

    def _shutdown_depth_visualizer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._cv2 is not None:
            try:
                self._cv2.destroyWindow(self.cfg_ctrl.visualize_depth_window)
            except Exception:
                pass
        self._depth_viz_enabled = False
