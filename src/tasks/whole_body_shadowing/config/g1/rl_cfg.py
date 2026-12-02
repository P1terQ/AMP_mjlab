"""RL configuration for Unitree G1 whole-body shadowing."""

from dataclasses import dataclass

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


@dataclass
class RslRlMoEOnPolicyRunnerCfg(RslRlOnPolicyRunnerCfg):
  policy_class_name: str = "MoEActorCritic"
  num_moe_experts: int = 8
  moe_gate_hidden_dims: tuple[int, ...] = (128, 64)


def g1_wholebody_shadowing_ppo_runner_cfg() -> RslRlMoEOnPolicyRunnerCfg:
  """Create PPO config matching InstinctMJ WholeBody's MoE policy shape."""
  return RslRlMoEOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(256, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(256, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="g1_whole_body_shadowing",
    logger="tensorboard",
    save_interval=1000,
    num_steps_per_env=24,
    max_iterations=50_000,
  )
