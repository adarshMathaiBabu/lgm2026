"""Implementation of Score-based models."""
from typing import override

import numpy as np
import torch
from torch import nn

from lgm.layers import DiffusionUNet, UNetConfig
from lgm.ops import batched_multiply
from lgm.types import DataBatchFloat, ScalarFloat, VectorBatchFloat, VectorTimeFloat


class ScoreModel(DiffusionUNet):
    """Score-based model following Yang Song's papers.
    
    You should figure out good values for the various parameters before building the model. See the
    notebook we created for this purpose.
    """
    sigma_sequence: VectorTimeFloat
    epsilon: ScalarFloat

    @override
    def __init__(self,
                 unet_config: UNetConfig,
                 min_sigma: float,
                 max_sigma: float,
                 num_sigmas: int,
                 steps_per_sigma: int,
                 epsilon: float,
                 output_zero_init: bool = False):
        """Configure the model.
        
        Parameters:
            unet_config: Configures the U-Net...
            min_sigma: Smallest noise level; used for sampling and training!
            max_sigma: Largest noise level; used for sampling and training!
            num_sigmas: Create this many noise levels, including min/max.
            steps_per_sigma: Will take this many Langevin steps at each noise level when generating.
                Can be overridden in `generate()`.
            epsilon: Base step size for generation. Can be overriden in `generate()`.
            output_zero_init: If `True`, the U-Net output layer will be initialized with zero
                weights and biases. This results in the model outputting all zeros at
                initialization, which has been shown to lead to better learning in some cases.
        """
        super().__init__(config=unet_config)
        if output_zero_init:
            if unet_config.output_skips:
                for conv in self.decoder.to_rgb:
                    nn.init.zeros_(conv.weight)
                    nn.init.zeros_(conv.bias)
            else:
                nn.init.zeros_(self.decoder.head.weight)
                nn.init.zeros_(self.decoder.head.bias)

        self.register_buffer("epsilon", torch.tensor(epsilon, dtype=torch.float32))
        self.min_sigma = min_sigma
        self.max_sigma = max_sigma
        self.num_sigmas = num_sigmas
        self.steps_per_sigma = steps_per_sigma
        self.make_sigma_sequence()
        
    def make_sigma_sequence(self):
        """Create a geometric sequence from largest to smallest noise level."""
        sigmas = np.geomspace(self.max_sigma, self.min_sigma, self.num_sigmas)
        self.register_buffer("sigma_sequence", torch.tensor(sigmas, dtype=torch.float32))

    def noise_conditional_score(self,
                                inputs: DataBatchFloat,
                                sigma: VectorBatchFloat):
        # TODO typing, sigma may be scalar? right?
        """Compute noise-conditional score prediction.
        
        This is just the unconditional model output divided by `sigma`.

        Parameters:
            inputs: Batch of noisy data.
            sigma: Vector with noise level for each batch element.

        Returns:
            Model output divided by `sigma`.
        """
        raw = self(inputs)
        return batched_multiply(raw, 1/sigma)

    @torch.inference_mode
    def generate(self,
                 n_samples: int,
                 denoise: bool = True,
                 steps_per_sigma: int | None = None,
                 epsilon: ScalarFloat | None = None) -> DataBatchFloat:
        """Generate a batch of data.
        
        Parameters:
            n_samples: How many independent samples to generate.
            denoise: If `True`, apply a final denoising step (Tweedie's formula) at the end.
            steps_per_sigma: Optionally override the model default.
            epsilon: Optionally override the model default.

        Returns:
            Batch of generated samples.
        """
        if steps_per_sigma is None:
            steps_per_sigma = self.steps_per_sigma
        if epsilon is None:
            epsilon = self.epsilon
        device = next(self.parameters()).device
        raise NotImplementedError("How should we initialize the sample? It should follow a normal "
            "distribution with whatever standard deviation we chose for the largest noise scale. "
            "Recall that self.max_sigma exists, and we should start with the highest noise level."
            "Also make use of the input n_samples and the attribute self.input_shape. And be sure "
            "to put it on the correct device!")
        sample = None
        final_sigma = self.sigma_sequence[-1]

        for sigma in self.sigma_sequence:
            for _ in range(steps_per_sigma):
                sample = self.langevin_step(sample, epsilon, sigma, final_sigma)
        if denoise:
            # technically sigma**2 * conditional model output:
            # sample = sample + final_sigma**2 * self.noise_conditional_score(sample, final_sigma)
            # but if we condition the model to divide output by sigma, this partially cancels out
            sample = sample + final_sigma * self(sample)
        return sample

    def langevin_step(self,
                      sample: DataBatchFloat,
                      epsilon: ScalarFloat,
                      sigma: ScalarFloat,
                      final_sigma: ScalarFloat) -> DataBatchFloat:
        """Take a single step for Langevin dynamics."""
        raise NotImplementedError("What should the step size alpha be? Check algorithm 1 in the "
            "improved paper: https://arxiv.org/pdf/2006.09011.")
        alpha = None
        raise NotImplementedError("We are missing the part where the model is called. Note that "
            "this has to be a 'noise conditional' model that technically gets the noise level "
            "sigma as input. But the improved paper proposes that the conditioning can be "
            "implemented by simply dividing model outputs by sigma. Maybe you can find a useful "
            "function close-by...")

        sample = (sample 
                  + alpha * None
                  + torch.sqrt(2 * alpha) * torch.randn_like(sample))
        return sample
