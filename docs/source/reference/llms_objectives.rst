:orphan:

.. currentmodule:: torchrl.objectives.llm

LLM Objectives
==============

Specialized loss functions for LLM training.

GRPO
----

.. autosummary::
    :toctree: generated/
    :template: rl_template.rst

    GRPOLoss
    GRPOLossOutput
    MCAdvantage
    MCAdvantageSelector
    RayMCAdvantage

FIPO
----

:class:`FIPOLoss` weights each token's GRPO objective using the discounted
log-ratios of that token and later tokens. Supply one advantage per trajectory
with shape ``(*batch, 1, 1)`` or one per token with shape ``(*batch, L, 1)``.
The influence weights are detached, so later tokens affect the size of the
update without receiving gradients through earlier tokens' weights.

.. autosummary::
    :toctree: generated/
    :template: rl_template.rst

    FIPOLoss
    FIPOLossOutput
    compute_fipo_token_kl
    compute_discounted_future_kl
    compute_fipo_influence

SFT
---

.. autosummary::
    :toctree: generated/
    :template: rl_template.rst

    SFTLoss
    SFTLossOutput

Reward Model Training
---------------------

.. autosummary::
    :toctree: generated/
    :template: rl_template.rst

    reward_model_loss
    RewardModelLoss
    RewardModelLossOutput

Distillation
------------

.. autosummary::
    :toctree: generated/
    :template: rl_template.rst

    DistillationLoss
    DistillationLossOutput
    k3_kl_token_estimate
