from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from rsl_rl.utils import resolve_nn_activation


class MoeLayer(nn.Module):
    """Soft mixture-of-experts MLP layer used by Instinct-style policies."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: list[int],
        activation: str = "elu",
        num_experts: int = 8,
        gate_hidden_dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_experts = num_experts
        gate_hidden_dims = gate_hidden_dims or []

        self.gate = self._build_mlp(
            input_dim=input_dim,
            output_dim=num_experts,
            hidden_dims=gate_hidden_dims,
            activation=activation,
        )
        self.experts = nn.ModuleList(
            [
                self._build_mlp(
                    input_dim=input_dim,
                    output_dim=output_dim,
                    hidden_dims=hidden_dims,
                    activation=activation,
                )
                for _ in range(num_experts)
            ]
        )

    @staticmethod
    def _build_mlp(
        input_dim: int,
        output_dim: int,
        hidden_dims: list[int],
        activation: str,
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        last_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(last_dim, hidden_dim))
            layers.append(resolve_nn_activation(activation))
            last_dim = hidden_dim
        layers.append(nn.Linear(last_dim, output_dim))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_scores = F.softmax(self.gate(x), dim=-1)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
        return torch.einsum("be,beo->bo", gate_scores, expert_outputs)


class MoEActorCritic(nn.Module):
    """Actor-critic with soft MoE actor and critic, matching local RSL-RL API."""

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        num_moe_experts: int = 8,
        moe_gate_hidden_dims: list[int] | tuple[int, ...] = (),
        **kwargs,
    ):
        if kwargs:
            print(
                "MoEActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()

        self.num_actor_obs = int(num_actor_obs)
        self.num_critic_obs = int(num_critic_obs)
        self.num_actions = int(num_actions)
        self.num_moe_experts = int(num_moe_experts)
        self.moe_gate_hidden_dims = list(moe_gate_hidden_dims)

        self.actor = MoeLayer(
            input_dim=self.num_actor_obs,
            output_dim=self.num_actions,
            hidden_dims=list(actor_hidden_dims),
            activation=activation,
            num_experts=self.num_moe_experts,
            gate_hidden_dims=self.moe_gate_hidden_dims,
        )
        self.critic = MoeLayer(
            input_dim=self.num_critic_obs,
            output_dim=1,
            hidden_dims=list(critic_hidden_dims),
            activation=activation,
            num_experts=self.num_moe_experts,
            gate_hidden_dims=self.moe_gate_hidden_dims,
        )

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")

        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(self.num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(self.num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        self.distribution = None
        Normal.set_default_validate_args(False)

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations):
        mean = self.actor(observations)
        if self.noise_std_type == "scalar":
            std = torch.clamp_min(self.std, 1.0e-6).expand_as(mean)
        elif self.noise_std_type == "log":
            std = torch.clamp_min(torch.exp(self.log_std), 1.0e-6).expand_as(mean)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        self.distribution = Normal(mean, std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        return self.actor(observations)

    def evaluate(self, critic_observations, **kwargs):
        return self.critic(critic_observations)

    def load_state_dict(self, state_dict, strict=True):
        super().load_state_dict(state_dict, strict=strict)
        return True
