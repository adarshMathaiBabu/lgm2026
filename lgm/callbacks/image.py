"""Callbacks related to visually judging generative model training progress.

See parent module docs (`lgm.callbacks`) for usage recommendations.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, override

import torch
from lightning import Callback, LightningModule, Trainer
from lightning.pytorch.utilities import rank_zero_warn
from matplotlib import pyplot as plt

from lgm.data import AudioDataModule, CodeDataModule, ImageDataModule
from lgm.models.autoencoder import AETrainingModule
from lgm.models.flow import GlowFlow
from lgm.ops import interleave
from lgm.types import Number
from lgm.visualization import AudioPlotter, ImagePlotter


class ImageGrid(Callback, ABC):
    """Base class for callbacks regularly saving plots of image grids.
    
    NOTE despite the name, this also handles audio data. This is a quick hack that gives audio
    support without having to rewrite everything. A cleaner structure would use separate image/audio
    callbacks with a common base class. TODO implement that!
    """
    name: ClassVar[str] = ""

    @override
    def __init__(self,
                 config: GridConfig,
                 audio_config: AudioConfig | None = None):
        """Configure the callback.

        Note that the plotter object is not configured here, as this needs access to the `Trainer`
        object, which is not available here. The object is configured `on_fit_start`.

        Parameters:
            config: `GridConfig` instance.
            audio_config: Optional `AudioConfig` instance. MUST be given if using audio datasets,
                since we need to know these parameters for plotting and audio playback.
        """
        super().__init__()
        self.every_n_epochs = config.every_n_epochs
        self.n_rows = config.n_rows
        self.image_size = config.image_size
        self.colormap = config.colormap
        self.plotter = None
        self.audio_config = audio_config

    def save_figure(self,
                    figure: plt.Figure,
                    trainer: Trainer,
                    epoch: int):
        """Save the given figure to the path.
        
        Parameters:
            figure: The figure to save.
            trainer: Lightning `Trainer` object to get the log directory from.
            epoch: Index to include in the file name.
        """
        save_dir = os.path.join(trainer.log_dir, self.name)
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"epoch_{epoch:04d}.png")
        figure.savefig(save_path)
        plt.close(figure)

    @override
    def on_fit_start(self,
                     trainer: Trainer,
                     pl_module: LightningModule):
        try:
            writer = trainer.logger.experiment
        except AttributeError:
            writer = None
            rank_zero_warn("Logger does not seem to be TensorboardLogger. {} will not write "
                "figures to Tensorboard! They will still be written to disk.")

        if isinstance(trainer.datamodule, AudioDataModule):
            if self.audio_config is None:
                raise ValueError("AudioDataModule detected, but audio_config is None!")
            self.plotter = AudioPlotter(sampling_rate=self.audio_config.sampling_rate,
                                        n_fft=self.audio_config.n_fft,
                                        image_size=self.image_size,
                                        transform=trainer.datamodule.normalizer.invert,
                                        colormap=self.colormap,
                                        tight_layout=True,
                                        writer=writer)
        elif isinstance(trainer.datamodule, (ImageDataModule, CodeDataModule)):
            self.plotter = ImagePlotter(image_size=self.image_size,
                                        transform=trainer.datamodule.normalizer.invert,
                                        colormap=self.colormap,
                                        tight_layout=True,
                                        writer=writer)
        else:
            raise ValueError("Whoops! DataModule is neither Image nor Audio!")

        if not isinstance(pl_module.model, GlowFlow) and trainer.is_global_zero:
            # HACK
            self.core(trainer, pl_module)

    def on_validation_epoch_end(self,
                                trainer: Trainer,
                                pl_module: LightningModule):
        epoch = trainer.current_epoch
        if (trainer.sanity_checking
            or (epoch + 1) % self.every_n_epochs != 0
            or not trainer.is_global_zero):
            return
        self.core(trainer, pl_module)
        
    def plot(self,
             inputs,
             title: str,
             subtitles,
             epoch_ind,
             trainer):
        if isinstance(trainer.datamodule, AudioDataModule):
            wave_figure, spectro_figure = self.plotter.audio_grid(inputs,
                                                                  title=title,
                                                                  subtitles=subtitles,
                                                                  n_rows=self.n_rows,
                                                                  n_audios=self.n_rows,
                                                                  epoch_ind=epoch_ind,
                                                                  suppress_plots=True)
            self.save_figure(wave_figure, trainer, epoch_ind)
            self.save_figure(spectro_figure, trainer, epoch_ind)
            # TODO save audio on disk?
        elif isinstance(trainer.datamodule, (ImageDataModule, CodeDataModule)):
            figure = self.plotter.image_grid(inputs,
                                             title=title,
                                             subtitles=subtitles,
                                             n_rows=self.n_rows,
                                             epoch_ind=epoch_ind,
                                             suppress_plots=True)
            self.save_figure(figure, trainer, epoch_ind)
        else:
            raise ValueError("Whoops! DataModule is neither Image nor Audio!")

    @abstractmethod
    def core(self):
        ...


class ReconstructionLogging(ImageGrid):
    """Regularly creates plots showing reconstructed image examples.
    
    Intended for autoencoders only!  
    Figures are stored in Tensorboard as well as saved directly to disk (log directory) for
    convenience.
    """
    name: ClassVar[str] = "reconstructions"

    @override
    def __init__(self,
                 config: GridConfig,
                 audio_config: AudioConfig | None = None,
                 conditional: bool = False):
        """Configure the callback.

        Parameters:
            config: `GridConfig` instance. Note that `n_rows` must be even!
            audio_config: Optional `AudioConfig` instance. MUST be given if using audio datasets,
                since we need to know these parameters for plotting and audio playback.
            conditional: If `True`, assumes conditional model, meaning that labels will be handed
                to the model call!

        Raises:
            ValueError: If `grid_config.n_rows` is not even.
        """
        if config.n_rows % 2:
            raise ValueError(f"n_rows must be even, but got {config.n_rows}.")
        super().__init__(config, audio_config)
        self.conditional = conditional
        self.examples = None

    @override
    def core(self,
             trainer: Trainer,
             pl_module: AETrainingModule):
        """Compute reconstructions and store them.

        We grab the first batch of the validation dataloader to have some inputs to reconstruct. The
        same batch is used throughout.
        """
        if trainer.is_global_zero and self.examples is None:
            batch, labels  = next(iter(trainer.datamodule.val_dataloader()))
            self.examples = batch[:self.n_rows**2 // 2].to(pl_module.device)
            self.labels = labels[:self.n_rows**2 // 2].to(pl_module.device)

        # must make sure to go into eval mode and then back to training if we were in there
        was_training = pl_module.training
        pl_module.eval()
        with torch.inference_mode():
            if self.conditional:
                reconstructions = pl_module(self.examples, self.labels, map_to_expected=True)
            else:
                reconstructions = pl_module(self.examples, map_to_expected=True)
        if was_training:
            pl_module.train()

        alternating = interleave(self.examples, reconstructions)
        subtitles = ["Original", "Reconstruction"] * (self.n_rows // 2)
        subtitles = subtitles + [""] * (self.n_rows**2 - self.n_rows)
        self.plot(alternating,
                  title="Reconstruction Examples",
                  subtitles=subtitles,
                  epoch_ind=trainer.current_epoch,
                  trainer=trainer)


class GenerationLogging(ImageGrid):
    """Regularly creates plots showing generated image examples.
    
    The `LightningModule` MUST have a `generate()` function that takes an argument for number of
    samples in first position, and no further mandatory arguments. We currently do not support
    passing additional arguments for optional settings, so make sure the model has reasonable
    default settings.  
    Figures are stored in Tensorboard as well as saved directly to disk (log directory) for
    convenience. 
    """
    name: ClassVar[str] = "generations"

    @override
    def __init__(self,
                 config: GridConfig,
                 audio_config: AudioConfig | None = None,
                 conditional: bool = False,
                 seed: int | None = None):
        """Configure the callback.

        Parameters:
            config: `GridConfig` instance.
            audio_config: Optional `AudioConfig` instance. MUST be given if using audio datasets,
                since we need to know these parameters for plotting and audio playback.
            conditional: If `True`, assumes conditional model, meaning that labels will be handed
                to the model call!
            seed: If given, always use this seed for generations. This allows to see how generations
                for the same seed proceed over time.
        """
        super().__init__(config, audio_config)
        self.seed = seed
        self.conditional = conditional

    @override
    def core(self,
             trainer: Trainer,
             pl_module: LightningModule):
        """Create generations and store them."""
        # must make sure to go into eval mode and then back to training if we were in there
        # also stores seed to restore later
        was_training = pl_module.training
        pl_module.eval()
        n_samples = self.n_rows**2

        device = pl_module.device
        devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            if self.seed is not None:
                torch.default_generator.manual_seed(self.seed)
                if devices:
                    torch.cuda.manual_seed(self.seed)

            with torch.inference_mode():
                if self.conditional:
                    conditioning = pl_module.model.conditioning_net.balanced_conditions(n_samples)
                    generated = pl_module.generate(conditioning=conditioning)
                else:
                    generated = pl_module.generate(n_samples=n_samples)

        if was_training:
            pl_module.train()

        self.plot(generated,
                  title="Generation Examples",
                  subtitles=None,
                  epoch_ind=trainer.current_epoch,
                  trainer=trainer)


class ClassificationLogging(ImageGrid):
    """Regularly creates plots for classification results.
    
    Intended for classifiers trained for evaluation with FID etc. Since you'll probably want to use
    the checkpoints we provide, you most likely won't need this.  
    Figures are stored in Tensorboard as well as saved directly to disk (log directory) for
    convenience. 
    """
    name: ClassVar[str] = "classifications"
    
    @override
    def __init__(self,
                 config: GridConfig,
                 audio_config: AudioConfig | None = None):
        super().__init__(config, audio_config)
        self.examples = None
        self.example_labels = None

    @override
    def core(self,
             trainer: Trainer,
             pl_module: LightningModule):
        """Compute classifications and store them.

        We grab the first batch of the validation dataloader to have some inputs to classify. The
        same batch is used throughout.
        """
        if trainer.is_global_zero and self.examples is None:
            batch, labels  = next(iter(trainer.datamodule.val_dataloader()))
            self.examples = batch[:self.n_rows**2].to(pl_module.device)
            self.example_labels = labels[:self.n_rows**2]
            self.denormalize = trainer.datamodule.normalizer.invert

        # must make sure to go into eval mode and then back to training if we were in there
        was_training = pl_module.training
        pl_module.eval()
        with torch.inference_mode():
            probabilities = torch.softmax(pl_module(self.examples), dim=1).cpu()
        if was_training:
            pl_module.train()

        predictions = probabilities.argmax(axis=1)
        classes = trainer.datamodule.class_names

        subtitles = []
        for ind in range(self.examples.shape[0]):
            pred_here = predictions[ind]
            prob_here = probabilities[ind, pred_here].item()
            true_here = self.example_labels[ind]
            subtitles.append(f"true: {classes[true_here]} pred: {classes[pred_here]}\n"
                             f"prob: {prob_here:.3f}")

        self.plot(self.examples,
                  title="Classification Examples",
                  subtitles=subtitles,
                  epoch_ind=trainer.current_epoch,
                  trainer=trainer)


@dataclass(frozen=True)
class GridConfig:
    """Bundles parameters for `ImageGrid` callbacks.
    
    Mainly to avoid argument duplication in `__init__`.
    
    Parameters:
        every_n_epochs: Plots are created every this many epochs.
        n_rows: Will create a square grid with this many rows and columns.
        image_size: Figure will alot this size (inches) per image.
        colormap: Which colormap to use; only relevant for greyscale images.
    """
    every_n_epochs: int
    image_size: tuple[Number, Number] | Number = 1.5
    n_rows: int = 10
    colormap: str = "Greys"


@dataclass(frozen=True)
class AudioConfig:
    """Bundles parameters for plotting audio.
    
    Parameters:
        sampling_rate: Samples per second for the audio.
        n_fft: Window size for STFT.
    """
    sampling_rate: int
    n_fft: int
