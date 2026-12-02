"""Export hybrid students or the shoe edge-curriculum MoE using the InstinctMJ environment."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml


class _BlindDepthEncoder(torch.nn.Module):
    """Keep the RoboJuDo depth interface while matching blind-mode inference."""

    def __init__(self, latent_size: int):
        super().__init__()
        self.latent_size = latent_size

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        return torch.zeros((depth.shape[0], self.latent_size), dtype=depth.dtype, device=depth.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    with (checkpoint.parent / "params/agent.yaml").open() as stream:
        agent = yaml.safe_load(stream)
    policy_cfg = dict(agent["policy"])
    class_name = policy_cfg.pop("class_name")
    moe_policy = class_name == "EncoderMoEActorCritic"
    if not moe_policy and class_name != "instinct_mj.rl.hybrid_student:HybridDepthStudent":
        raise ValueError(f"Unsupported policy class: {class_name}")
    blind_mode = bool(policy_cfg.get("blind_mode", False))
    teacher_depth_encoder = bool(policy_cfg.get("teacher_depth_encoder", False))
    native_amp_actor = bool(policy_cfg.get("native_amp_actor", False))
    if policy_cfg.get("recurrent_depth") or (not moe_policy and not blind_mode and not teacher_depth_encoder):
        raise ValueError("This exporter supports only blind_mode or nonrecurrent teacher CNN checkpoints.")

    # Import mjlab first to finish its task registration before loading the student.
    import mjlab  # noqa: F401
    from instinct_mj.rl.hybrid_student import HybridDepthStudent

    segments = {
        "base_ang_vel": (24,),
        "projected_gravity": (24,),
        "velocity_commands": (24,),
        "joint_pos": (232,),
        "joint_vel": (232,),
        "actions": (232,),
        "depth_image": (8, 18, 32),
    }
    critic_segments = {"base_lin_vel": (24,), **segments}
    if native_amp_actor:
        segments["amp_proprio"] = (384,)
    obs_format = {"policy": segments, "critic": critic_segments}
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if moe_policy:
        from instinct_rl.modules import build_actor_critic

        policy = build_actor_critic(class_name, policy_cfg, obs_format, 29, 1).eval()
        depth_latent_size = policy.encoder_configs["depth_encoder"]["output_size"]
    else:
        policy = HybridDepthStudent(obs_format=obs_format, num_actions=29, **policy_cfg).eval()
        depth_latent_size = policy.depth_latent_size
    policy.load_state_dict(state["model_state_dict"], strict=True)
    normalizer = state["policy_normalizer_state_dict"]
    full_obs_size = 5760 if native_amp_actor else 5376
    if normalizer["_mean"].shape != (1, full_obs_size) or normalizer["_std"].shape != (1, full_obs_size):
        raise ValueError(f"Expected {full_obs_size} training observation values.")
    # Native AMP actors consume only amp_proprio and depth; the legacy terms serve the critic/teachers.
    actor_proprio_slice = slice(5376, 5760) if native_amp_actor else slice(0, 768)
    runtime_indices = np.r_[5376:5760, 768:5376] if native_amp_actor else np.arange(5376)
    normalizer_cfg = agent["normalizers"]["policy"]
    if normalizer_cfg["class_name"] != "EmpiricalNormalization":
        raise ValueError("Only EmpiricalNormalization is supported.")
    eps = float(normalizer_cfg.get("eps", 0.01))
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    depth = torch.randn(1, 8, 18, 32)
    actor_input = torch.randn(1, (384 if native_amp_actor else 768) + depth_latent_size)
    if moe_policy:
        depth_module = policy.encoders._parallel_blocks["depth_encoder"]
    else:
        depth_module = _BlindDepthEncoder(depth_latent_size) if blind_mode else policy.depth_encoder
    actor_module = policy.actor
    if blind_mode:
        actor_input[:, -depth_latent_size:] = 0.0
    for module, sample, filename in (
        (depth_module, depth, "0-depth_encoder.onnx"),
        (actor_module, actor_input, "actor.onnx"),
    ):
        torch.onnx.export(
            module,
            sample,
            str(output / filename),
            opset_version=17,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
            dynamo=False,
        )
    np.savez(
        output / "policy_normalizer.npz",
        mean=normalizer["_mean"].numpy()[:, runtime_indices],
        std=normalizer["_std"].numpy()[:, runtime_indices],
        eps=np.asarray(eps),
        until=np.asarray(normalizer_cfg.get("until", -1)),
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    encoder = ort.InferenceSession(str(output / "0-depth_encoder.onnx"), options, providers=["CPUExecutionProvider"])
    actor = ort.InferenceSession(str(output / "actor.onnx"), options, providers=["CPUExecutionProvider"])
    max_error = 0.0
    for batch in (1, 4):
        # Exercise normalization and the complete inference path, including depth encoding.
        raw = torch.randn(batch, full_obs_size) * normalizer["_std"] + normalizer["_mean"]
        normalized = (raw - normalizer["_mean"]) / (normalizer["_std"] + eps)
        with torch.inference_mode():
            expected = policy.act_inference(normalized).numpy()
        obs = normalized.numpy()
        latent = encoder.run(None, {"input": obs[:, 768:5376].reshape(batch, 8, 18, 32)})[0]
        actual = actor.run(None, {"input": np.concatenate((obs[:, actor_proprio_slice], latent), axis=1)})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        max_error = max(max_error, float(np.max(np.abs(actual - expected))))
    metadata = {
        "task_id": (
            "Instinct-Parkour-Target-Amp-G1-Hybrid-Student-NativeAmp-NoShoe-v0"
            if native_amp_actor
            and any(marker in checkpoint.parent.name.lower() for marker in ("no_shoe", "noshoe"))
            else "Instinct-Parkour-Target-Amp-G1-Hybrid-Student-NativeAmp-Shoe-v0"
            if native_amp_actor
            else "Instinct-Parkour-Target-Amp-G1-Shoe-EdgeCurriculum-v0"
            if moe_policy
            and not any(marker in checkpoint.parent.name.lower() for marker in ("no_shoe", "noshoe"))
            and "shoe" in checkpoint.parent.name.lower()
            else "Instinct-Parkour-Target-Amp-G1-NoShoe-EdgeCurriculum-v0"
            if moe_policy
            else "Instinct-Parkour-Target-Amp-G1-Hybrid-Student-Blind-v0"
            if blind_mode
            else "Instinct-Parkour-Target-Amp-G1-Hybrid-Student-TeacherEncoder-v0"
        ),
        "source_run": checkpoint.parent.name,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_iter": int(state["iter"]),
        "obs_format": obs_format,
        "num_actions": 29,
        "use_policy_normalizer": True,
        "teacher_depth_encoder": teacher_depth_encoder,
        "native_amp_actor": native_amp_actor,
        "runtime_normalizer_source_ranges": (
            [[5376, 5760], [768, 5376]] if native_amp_actor else [[0, 5376]]
        ),
        "blind_mode": blind_mode,
        "policy_class": class_name,
        "onnx_max_abs_error": max_error,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {checkpoint.name} to {output}; ONNX max absolute error: {max_error:.8g}")


if __name__ == "__main__":
    main()
