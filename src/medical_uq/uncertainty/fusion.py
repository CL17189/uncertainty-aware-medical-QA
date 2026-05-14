from __future__ import annotations

from dataclasses import dataclass

from scipy.stats import beta as beta_distribution


@dataclass
class BayesianFusionResult:
    posterior_alpha: float
    posterior_beta: float
    posterior_mean: float
    posterior_variance: float
    lower_credible_bound: float
    upper_credible_bound: float
    decision_confidence: float
    evidence: dict[str, float]


def bayesian_confidence_fusion(
    logprob_confidence: float,
    self_consistency_agreement: float | None,
    self_consistency_valid_fraction: float | None,
    *,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    logprob_weight: float = 2.0,
    self_consistency_weight: float = 3.0,
    credible_mass: float = 0.90,
    decision_mode: str = "posterior_mean",
) -> BayesianFusionResult:
    effective_sc_weight = 0.0
    if self_consistency_agreement is not None and self_consistency_valid_fraction is not None:
        effective_sc_weight = self_consistency_weight * max(0.0, min(1.0, self_consistency_valid_fraction))

    alpha = prior_alpha
    beta = prior_beta

    alpha += logprob_weight * logprob_confidence
    beta += logprob_weight * (1.0 - logprob_confidence)

    if effective_sc_weight > 0.0 and self_consistency_agreement is not None:
        alpha += effective_sc_weight * self_consistency_agreement
        beta += effective_sc_weight * (1.0 - self_consistency_agreement)

    total = alpha + beta
    posterior_mean = alpha / total
    posterior_variance = (alpha * beta) / ((total**2) * (total + 1.0))

    tail_probability = (1.0 - credible_mass) / 2.0
    lower = float(beta_distribution.ppf(tail_probability, alpha, beta))
    upper = float(beta_distribution.ppf(1.0 - tail_probability, alpha, beta))

    if decision_mode == "lower_bound":
        decision_confidence = lower
    else:
        decision_confidence = posterior_mean

    return BayesianFusionResult(
        posterior_alpha=alpha,
        posterior_beta=beta,
        posterior_mean=posterior_mean,
        posterior_variance=posterior_variance,
        lower_credible_bound=lower,
        upper_credible_bound=upper,
        decision_confidence=decision_confidence,
        evidence={
            "logprob_weight": logprob_weight,
            "self_consistency_weight": self_consistency_weight,
            "effective_self_consistency_weight": effective_sc_weight,
        },
    )
