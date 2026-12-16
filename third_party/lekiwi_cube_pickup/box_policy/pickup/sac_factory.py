"""The installed official LeRobot SAC implementation; state features are pre-normalized."""
import torch
from lerobot.configs.types import FeatureType,PolicyFeature
from lerobot.policies.gaussian_actor.configuration_gaussian_actor import GaussianActorConfig,ActorNetworkConfig,CriticNetworkConfig,PolicyConfig
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy
from lerobot.rl.algorithms.sac.configuration_sac import SACAlgorithmConfig
from lerobot.rl.algorithms.sac.sac_algorithm import SACAlgorithm
from box_policy.pickup.cartesian_loop import STATE_DIM

def make():
 config=GaussianActorConfig(input_features={'observation.state':PolicyFeature(FeatureType.STATE,(STATE_DIM,))},output_features={'action':PolicyFeature(FeatureType.ACTION,(5,))},vision_encoder_name=None,shared_encoder=False,state_encoder_hidden_dim=64,latent_dim=64,actor_network_kwargs=ActorNetworkConfig(hidden_dims=[128,128]),policy_kwargs=PolicyConfig(std_min=.01,std_max=.1),device='cpu')
 policy=GaussianActorPolicy(config);algorithm=SACAlgorithm(policy,SACAlgorithmConfig(policy_config=config,critic_network_kwargs=CriticNetworkConfig(hidden_dims=[128,128]),actor_lr=1e-4,critic_lr=3e-4,temperature_lr=1e-4,temperature_init=.001,discount=.99**3));algorithm.make_optimizers_and_scheduler()
 torch.nn.init.zeros_(policy.actor.std_layer.weight);torch.nn.init.constant_(policy.actor.std_layer.bias,-3.5)
 return policy,algorithm
