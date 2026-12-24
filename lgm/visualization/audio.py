"""Right now, this module only contains plot_audio_grid, which plots and sonifies audio."""
from collections.abc import Iterable

import numpy as np
import torch
from IPython.display import Audio, display
from matplotlib import pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from torchaudio.transforms import MelSpectrogram

from lgm.types import AudioTransform, Number, SequenceBatchFloat


class AudioPlotter:
    def __init__(self,
                 sampling_rate: int,
                 n_fft: int,
                 image_size: tuple[Number, Number] | Number = (3., 1.5),
                 transform: AudioTransform | None = None,
                 colormap: str = "magma",
                 tight_layout: bool = True,
                 writer: SummaryWriter | None = None):
        """Configure the plotter.
        
        Parameters:
            sampling_rate: Sampling rate of audio signals. Required for mel spectrograms and for
                playing the audio.
            n_fft: FFT window size for mel spectrograms.
            image_size: The size of one image as `(width, height)`. The total size of the figure
                will be `(width * n_cols, height * n_rows)` given `n_cols, n_rows` for a specific
                plot. If passed a single number, will use this as width and height.  
                Used for both waveforms and spectrograms.
            transform: If you have supplied additional transforms that change the scale of the data,
                you likely want to undo that (scale back to `[-1, 1]`) before plotting. This
                function should do that. Often the `invert` method of a `data_module.normalizer`.
            colormap: Which colormap to use to display spectrograms.
            tight_layout: If `True`, use `plt.tight_layout()`.
            writer: Optional Tensorboard writer. If given, `audio_grid()` writes to Tensorboard
                using the title as tag.
        """
        self.sampling_rate = sampling_rate
        self.n_fft = n_fft

        # TODO type check may be brittle
        self.image_size = image_size if isinstance(image_size, Iterable) else (image_size, image_size)
        self.transform = transform
        self.colormap = colormap
        self.tight_layout = tight_layout
        self.writer = writer

    def audio_grid(self,
                   audios: SequenceBatchFloat,
                   title: str,
                   n_rows: int,
                   n_cols: int | None = None,
                   n_audios: int | None = None,
                   subtitles: Iterable[str] | None = None,
                   epoch_ind: int | None = None,
                   suppress_plots: bool = False):
        """Display audio waveforms, spectrograms, and playable audio.

        Optionally also writes to Tensorboard if a writer is supplied.

        NOTE Due to the larger amount of plots, we recommend turning down `n_rows`/`n_cols` compared
        to usual image plots.

        Parameters:
            audios: Batch of audio waves we want to plot. We assume that this has `n_rows * n_cols`
                many entries. Fewer are okay, but will result in parts of the grid being empty.
                More will crash.
            title: Will be used as figure title as well as for naming Tensorboard summaries.
            n_rows: Will plot this many rows, and `n_rows**2` many examples in total if `n_cols` is
                not given.
            n_cols: Will plot this many columns of examples. Defaults to `n_rows`.
            n_audios: If given, will only prepare this number of playable audio sequences. Since
                these take a lot of space to save, we recommend setting this to a fairly small (e.g.
                single-digit) number.
            subtitles: If given, should be an iterable of strings of the same length as `audios`.
                Each string will be used as title for the respective image's subplot.
            epoch_ind: Should be given if the instance has a `writer`. Used to supply the time step
                to save the figure to. If not given, nothing will be written.
            suppress_plots: If `True`, the plot is not shown and also NOT closed, unless the object
                has a `writer`. Presumably, you want to do something else with the plot, instead. So
                make sure you are closing the plot later!

        Returns:
            The waveform and spectrogram figure objects.

        Raises:
            ValueError: If there are more audios than grid cells, or if `subtitles` was given, but
                not enough were provided for the given number of audios.
        """
        if n_cols is None:
                n_cols = n_rows

        if audios.shape[0] > n_rows * n_cols:
            raise ValueError(f"Got {audios.shape[0]} sequences, but only {n_rows * n_cols} cells in "
                             "the grid.")
        if subtitles is not None and len(subtitles) < audios.shape[0]:
            raise ValueError(f"Got {audios.shape[0]} sequences, but only {len(subtitles)} subtitles.")

        device = audios.device
        audios = self.to_display(audios)
        figure_size = (self.image_size[0] * n_cols, self.image_size[1] * n_rows)

        # TODO axis labels
        if True:
            wave_figure = plt.figure(figsize=figure_size)
            for ind, wave in enumerate(audios):
                plt.subplot(n_rows, n_cols, ind+1)
                plt.plot(wave)
                plt.axis("off")
                if subtitles is not None:
                    plt.title(subtitles[ind], fontsize=8)
            plt.suptitle(f"Waveform {title}")
            if self.tight_layout:
                plt.tight_layout()
            plt.show()

            if self.writer is not None and epoch_ind is not None:
                self.writer.add_figure(tag=f"Waveform {title}",
                                       figure=wave_figure,
                                       global_step=epoch_ind,
                                       close=suppress_plots)

            if not suppress_plots:
                plt.show()
                plt.close()

        # TODO axis labels
        if True:
            to_spectro = MelSpectrogram(sample_rate=self.sampling_rate,
                                        n_fft=self.n_fft,
                                        normalized=True).to(device)
            spectrograms = to_spectro(torch.tensor(audios, device=device))
            spectro_figure = plt.figure(figsize=figure_size)
            for ind, spectro in enumerate(spectrograms.cpu().numpy()):
                plt.subplot(n_rows, n_cols, ind+1)
                plt.pcolormesh(np.log(spectro + 1), cmap=self.colormap)
                plt.axis("off")
                if subtitles is not None:
                    plt.title(subtitles[ind], fontsize=8)
            plt.suptitle(f"Mel Spectrogram {title}")
            if self.tight_layout:
                plt.tight_layout()
            plt.show()

            if self.writer is not None and epoch_ind is not None:
                self.writer.add_figure(tag=f"Mel Spectrogram {title}",
                                       figure=spectro_figure,
                                       global_step=epoch_ind,
                                       close=suppress_plots)

            if not suppress_plots:
                plt.show()
                plt.close()

        if True:
            if n_audios is None:
                n_audios = n_rows
            for ind, wave in enumerate(audios[:n_audios]):
                if in_notebook():
                    if subtitles is not None:
                        print(subtitles[ind])
                    display(Audio(wave, rate=self.sampling_rate))

                if self.writer is not None and epoch_ind is not None:
                    self.writer.add_audio(tag=f"Audio {title} #{ind}",
                                        snd_tensor=wave,
                                        global_step=epoch_ind,
                                        sample_rate=self.sampling_rate)
        
        return wave_figure, spectro_figure

    def to_display(self,
                   audios: SequenceBatchFloat) -> np.ndarray:
        """Makes audio sequences 'ready to be displayed'.
        
        Specifically:
        - Convert to [-1, 1] scaling.
        - Clip to [-1, 1], since many generative models do not respect borders.
        - Convert to numpy array.
        - Remove channel axis (assumes mono audio!).
        """
        with torch.inference_mode():
            if self.transform is not None:
                audios = self.transform(audios)
            return np.clip(audios.cpu().numpy(), -1, 1)[:, 0]


def in_notebook():
    """Helper to figure out if we are in a notebook.
    
    This is used for limiting Audio object displays when running scripts in a shell.
    """
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and ip.__class__.__name__ != "TerminalInteractiveShell"
    except ImportError:
        return False
