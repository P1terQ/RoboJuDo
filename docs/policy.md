# Policies in the supported task set

RoboJuDo policy adapters are registered by name and selected from task configuration. The company repository currently documents the policies used by G1 LocoMimic, G1 AMP Parkour, and H2 LocoMimic.

## Unitree locomotion

`UnitreePolicy` and `UnitreeWoGaitPolicy` provide the G1 locomotion policies used by the basic `g1_locomimic` configuration.

- Implementation: [unitree_policy.py](../robojudo/policy/unitree_policy.py)
- Configuration: [g1_cfg.py](../robojudo/config/g1/g1_cfg.py)

`UnitreeWoGaitPolicy` does not include the gait phase in its observation, so a zero command can hold instead of continuing to tap in place.

## AMP locomotion

`AmpMjlabPolicy` is used as the locomotion policy for the G1 and H2 LocoMimic pipelines and for the H2 AMP locomotion task.

- Implementation: [amp_mjlab_policy.py](../robojudo/policy/amp_mjlab_policy.py)
- G1 configuration: [g1_amp_mjlab_policy_cfg.py](../robojudo/config/g1/policy/g1_amp_mjlab_policy_cfg.py)
- H2 configuration: [h2_amp_mjlab_policy_cfg.py](../robojudo/config/h2/policy/h2_amp_mjlab_policy_cfg.py)

The model path is resolved from `assets/models/<robot>/amp_mjlab` through `ASSETS_DIR`.

## BeyondMimic

`BeyondMimicPolicy` is used by the G1 BeyondMimic LocoMimic variant.

- Implementation: [beyondmimic_policy.py](../robojudo/policy/beyondmimic_policy.py)
- Configuration: [g1_beyondmimic_policy_cfg.py](../robojudo/config/g1/policy/g1_beyondmimic_policy_cfg.py)
- Task variants: [g1_loco_mimic_cfg.py](../robojudo/config/g1/g1_loco_mimic_cfg.py)

Bundled models are under `assets/models/g1/beyondmimic` and motion sources are under `assets/motions/g1/beyondmimic`.

## ASAP

`AsapPolicy` and `AsapLocoPolicy` are used by the G1 ASAP LocoMimic variants.

- Implementation: [asap_policy.py](../robojudo/policy/asap_policy.py)
- Configuration: [g1_asap_policy_cfg.py](../robojudo/config/g1/policy/g1_asap_policy_cfg.py)
- Task variants: [g1_loco_mimic_cfg.py](../robojudo/config/g1/g1_loco_mimic_cfg.py)

Models are stored under `assets/models/g1/asap`.

## Whole-body tracking and shadowing

The G1 and H2 whole-body tracking adapters are used as mimic policies inside the LocoMimic pipeline.

- G1 configuration: [g1_whole_body_tracking_policy_cfg.py](../robojudo/config/g1/policy/g1_whole_body_tracking_policy_cfg.py)
- G1 shadowing configuration: [g1_amp_whole_body_shadowing_policy_cfg.py](../robojudo/config/g1/policy/g1_amp_whole_body_shadowing_policy_cfg.py)
- H2 configuration: [h2_whole_body_tracking_policy_cfg.py](../robojudo/config/h2/policy/h2_whole_body_tracking_policy_cfg.py)
- Implementations: [beyondmimic_policy.py](../robojudo/policy/beyondmimic_policy.py) and [amp_whole_body_shadowing_policy.py](../robojudo/policy/amp_whole_body_shadowing_policy.py)

## Instinct Parkour

`InstinctParkourPolicy` combines the bundled actor, depth encoder, and MuJoCo Renderer or real depth input for G1 AMP Parkour.

- Implementation: [instinct_parkour_policy.py](../robojudo/policy/instinct_parkour_policy.py)
- Configuration: [g1_instinct_parkour_policy_cfg.py](../robojudo/config/g1/policy/g1_instinct_parkour_policy_cfg.py)
- Task configuration: [g1_custom_cfg.py](../robojudo/config/g1/g1_custom_cfg.py)

Parkour model directories are under `assets/models/g1/instinct_parkour`. The default bundled configuration does not use a path in an external training checkout.

## Human2Humanoid, HugWBC, and GMT

These integrations are outside the maintained company task set. They are not advertised as supported and are intentionally omitted from this document.
