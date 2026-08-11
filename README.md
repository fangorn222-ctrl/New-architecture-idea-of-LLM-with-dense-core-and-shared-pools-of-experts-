# Shared Expert Pools

An architectural framework for Mixture-of-Experts models where adjacent layers share expert pools instead of maintaining independent per-layer expert sets.

📄 **[Read the full paper →](shared_expert_pools_v2_2.md)**

---

## Core Idea

Standard MoE models assign each layer its own set of experts. This means 80–90% of model parameters are duplicated per layer and per replica, most of them idle for any given token.

This framework makes expert sharing viable through one structural insight: **a sufficiently large layer-specific micro dense-FFN handles all depth-dependent processing before experts are invoked, leaving only generic refinement work for the shared pool.** Experts don't need layer-specific adaptation because they are never asked to do layer-specific work.

## What the Framework Defines

**Architecture** — MoE layers process the residual stream sequentially: `Attention → Micro Dense-FFN → Router → Shared Experts`. A uniform active compute constraint (`inter_micro + k × inter_exp = inter_dense`) ensures consistent per-layer FFN budget across dense and MoE layers.

**Training** — Three sequential stages: dense-like warm-up (micro dense-FFN learns standalone processing) → MoE regime (experts learn to refine) → self-distillation (MoE quality compressed back into dense-like mode). Routers are trained with a force-then-relax schedule to maintain broad pool utilization (80–95%).

**Deployment** — Trunk/exp GPU disaggregation: lightweight logical replicas (model body + KV-cache) on trunk-GPUs, shared expert pools on exp-GPUs. A conveyor pipeline keeps multiple replicas in-flight. Three operating regimes (dense-like / effective / capacity) on the same hardware, switchable per request.

**Quality Metric** — C-factor estimates effective model quality from pool utilization and sharing-transfer efficiency, producing a testable prediction against per-layer baselines.

## Reference Model (132B on H100)

| | Value |
|---|---|
| Nominal size | ~132B |
| Active size (MoE effective) | ~18.85B |
| Active size (dense-like) | ~11.2B |
| d_model | 5,120 |
| Layers | 54 (6 dense + 48 MoE) |
| Shared pools | 24 (ratio 1:2, E=160) |
| Deployment | 8×H100 → 4 MoE replicas + 2 dense-like |
| GPU/replica | 1.5 (MoE) / 1.0 (dense-like) |

The model's hyperparameters (dim, depth, expert count) are characteristic of conventional MoE models in the 400–600B range — shared pools compress the expert storage, giving a 132B model the "body" of a much larger architecture.

## Status

⚠️ **This is an architectural hypothesis — no experimental validation has been performed.** All principles are presented as testable claims. All numerical parameters are starting points for empirical search. The reference model is one instantiation, not a final design.

## Author

**Aleksei Ketslakh** — with Claude (Anthropic) as primary co-author and ChatGPT (OpenAI) contributing to related work positioning, formula generalizations, and C-factor refinements.

## License

This work is published for open discussion and review. If you use these ideas in research or implementation, please cite this document.
