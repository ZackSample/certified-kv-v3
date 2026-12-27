"""Online Conformal / Robbins-Monro Miss-Rate Auditor."""

from __future__ import annotations

import math
import numpy as np


class ConformalAuditor:
    def __init__(
        self,
        p_aud: float = 1.0 / 8.0,
        alpha_star: float = 0.1,
        gamma: float = 0.04,
        seed: int = 0,
    ) -> None:
        self.p_aud = float(p_aud)
        self.alpha_star = float(alpha_star)
        self.gamma = float(gamma)
        self.alpha = float(alpha_star)
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.audit_count = 0
        self.audited_misses = 0
        self.total_misses = 0
        self.alpha_history: list[float] = [self.alpha]

    def sample_audit_flag(self) -> int:
        return int(self.rng.random() < self.p_aud)

    def step(self, miss: bool, I_aud: int | None = None) -> tuple[int, float]:
        if I_aud is None:
            I_aud = self.sample_audit_flag()
        miss_int = int(bool(miss))
        self.t += 1
        self.total_misses += miss_int
        if I_aud:
            self.audit_count += 1
            self.audited_misses += miss_int
            self.alpha = self.alpha + self.gamma * (self.alpha_star - miss_int)
        self.alpha_history.append(self.alpha)
        return I_aud, self.alpha

    def deviation_bound(self, T: int | None = None, delta: float = 0.05) -> float:
        steps = self.t if T is None else int(T)
        if steps <= 0:
            return float("inf")
        return (1.0 / self.gamma + math.sqrt(steps * math.log(2.0 / delta) / 2.0)) / (self.p_aud * steps)

    @property
    def empirical_miss_rate(self) -> float:
        return self.total_misses / max(self.t, 1)
