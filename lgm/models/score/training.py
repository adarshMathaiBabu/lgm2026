"""This module implements a lightning module for training a score-based model."""
from typing import Literal, override

import torch

from lgm.models import TrainingModuleBase
from lgm.optimizers import OptimizationConfig
from lgm.types import DataBatchFloat, LabelBatch, ScalarFloat
from lgm.ops import batched_multiply
from .model import ScoreModel


class ScoreTrainingModule(TrainingModuleBase[ScoreModel]):
    """Lightning module for a Score-based model.
    
    Score models are trained to predict the *score* of the data distribution, or more precisely, a
    *noisy version* of the data. There is some further mathematical trickery to turn the objective
    into the *conditional score* around just one data point, rather than the score for the entire
    distribution. With Gaussian noise, this target function is trivial to compute. We train the
    model on multiple noise levels, so we can later apply Annealed Langevin Dynamics for sampling.
    """
    @override
    def __init__(self,
                 model: ScoreModel,
                 optimization_config: OptimizationConfig):
        """Configure the module.

        Parameters:
            model: `ScoreModel` instance.
            optimization_config: See `TrainingModuleBase`.
        """
        super().__init__(model=model,
                         optimization_config=optimization_config)

    @override
    def core_step(self,
                  tag: Literal["train", "val", "test"],
                  batch: tuple[DataBatchFloat, LabelBatch],
                  batch_index: int) -> ScalarFloat:
        """Compute epsilon prediction loss, aka sigma-weighted Fisher divergence.

        Note, our instructions below keep close to a more "basic" understanding of the loss. But in
        the notebook we include several derivations that re-write the formulas to simplify things
        somewhat. You can try to implement the re-written version instead, or stick to the

        We also ignore the constant `0.5` multiplier on the Fisher divergence, and average over data
        dimensions instead of summing (another constant factor).

        Parameters:
            See: `TrainingModuleBase`.

        Returns:
            Scalar loss for the batch.
        """
        input_batch, _ = batch
        sampled_noise_index = torch.randint(high=self.model.num_sigmas,
                                            size=(input_batch.shape[0],))
        sigma = self.model.sigma_sequence[sampled_noise_index]
        epsilon = torch.randn_like(input_batch)
        noisy_batch = input_batch + batched_multiply(epsilon, sigma)

        raise NotImplementedError("We need the score prediction from the 'noise conditional' score "
            "model, taking the noisy samples as input. Take note of the noise_conditional_score() "
            "function in the model!")
        score_prediction = None

        raise NotImplementedError("We need the target score, keeping in mind that the noisy samples "
            "follow a Gaussian distribution centered around the data batch. Section 4.2 in the "
            "original paper should be interesting for this.")
        target = None

        raise NotImplementedError("We need the loss weights, see also section 4.2 in the first "
            "paper. NOTE that you can also refer to equation (2) in the improved paper (top of "
            "page 3). This pulls the weights into the squared difference and arrives at a slightly "
            "different formula, but one that is mathematically equivalent. Note that that formula "
            "also changes the target!! Alternatively, if you carefully follow the loss derivation "
            "in the notebook, you may be able to cancel out even more terms in that equation.")
        loss_weights = None

        loss = batched_multiply((score_prediction - target)**2, loss_weights).mean()

        self.log_metrics(tag,
                         {"epsilon_error": loss})
        return loss
