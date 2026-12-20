import abc
from typing import Self

import torch

from swarmbots.learn.action_dists.action_dist import (
    ActionNetInitialization,
    ActionDist,
    ActionMetricInputs,
)
from swarmbots.learn.summary_statistics import HistogramConfig


class DiscreteActionDist(ActionDist, abc.ABC):

    def __init__(
            self,
            latent_dim: int,
            action_dim: int,
            action_net_initialization: ActionNetInitialization,
    ) -> None:
        super().__init__(
            latent_dim=latent_dim,
            action_dim=action_dim,
            action_net_initialization=action_net_initialization,
        )

    def update_latent_features(self, latent_pi: torch.Tensor) -> Self:
        action_logits = self.action_net(latent_pi)
        return self.update_distribution_params(action_logits)

    @abc.abstractmethod
    def update_distribution_params(self, action_logits: torch.Tensor) -> Self:
        raise NotImplementedError

    @torch.no_grad()
    def metric_inputs(self) -> ActionMetricInputs:
        return ActionMetricInputs(
            entropies={} if self.distribution is None else {"ent": self.distribution.entropy()},
            histogram=self._get_metrics_histogram(),
        )

    def _get_metrics_histogram(self) -> HistogramConfig | int:
        return 11
