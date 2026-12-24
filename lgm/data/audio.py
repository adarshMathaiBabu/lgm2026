"""Data module for audio datasets."""
from typing import Literal, override

import torch
from lightning.pytorch.utilities import rank_zero_info
from torch.utils.data import DataLoader, Dataset, default_collate
from torchaudio import datasets
from torchvision.transforms.v2 import Compose, CutMix, Lambda, MixUp, RandomChoice, Transform

from lgm.types import SequenceBatchFloat, SequenceFloat, LabelBatch, ScalarIndex
from .image import ImageDataModule
from .transforms import Identity, Normalize, PhaseFlip, Tanhit, ToFixedLength
from .utils import STATISTICS_NORMALIZERS, DatasetStatistics


class AudioDataModule(ImageDataModule):
    """Lightning data module for audio datasets.
    
    This is barebones and subject to change/break.
    TODO inheriting from ImageDataModule reduces code duplication, but causes problems with type
    checking. Should refactor to common base data module, or swallow our pride and duplicate code...
    """
    @override
    def __init__(self,
                 dataset: str,
                 batch_size: int,
                 num_workers: int = 0,
                 persistent_workers: bool = True,
                 root: str = "data",
                 normalize: Literal["mean_std_global",
                                    "mean_std_channel",
                                    "mean_std_dim"]
                                    | float
                                    | None = None,
                 augment_transforms: list[Transform] | None = None,
                 additional_transforms: list[Transform] | None = None,
                 no_flip: bool = False,
                 cutmixup: tuple[float | None, float | None] |  None = None):
        """Configure the data module.

        Parameters:
            dataset: Name of the dataset. Currently allowed are `"speechcommands"`... and nothing
                else!
                - speechcommands: Short recordings of people saying single words. Recording are
                  around one second long at 16 kHz sampling rate; we force pad/truncate to 16384
                  (2**14) samples for convenience. Note that recordings are done by people at home,
                  with various setups, and usually rather low quality. This is not really intended
                  as a dataset for generative modeling. Garbage in, garbage out. But at least it's
                  simple!
            batch_size: Guess what!
            num_workers: Used by `DataLoader`.
            persistent_workers: If `True`, use `persistent_workers` for dataloaders. This can
                sometimes cause issues, so we include the option to turn it off.
            root: Base path where datasets should be stored/looked for.
            normalize: If given, one of `"mean_std_{mode}"`, where `{mode}` can be one
                of the modes seen in the `lgm.data.utils.dataset_mean_std` docs (`"global"`,
                `"channel"`, or `"dim"`), or a float in the open interval (0, 1).  
                `"mean_std_{mode}"` will result in data scaled to mean 0, standard deviation 1.
                See the `dataset_mean_std` docs for the difference between the three modes.  
                These statistics will need to be computed first if they can't be found on disk,
                which can take some time. Future runs will load from disk if possible. NOTE that
                these values are computed on the original data, not taking into account other
                transforms like resizing or padding. Thus, the statistics may be very slightly
                inaccurate for whatever transformed version of the data you are using.  
                A float value `alpha` will first scale data to `[-(1-alpha), 1-alpha]`, then apply
                the atanh transform. Note that this is a non-linear transformation. It has the
                effect of "stretching out" the value range near the borders -1/1. This area can be
                problematic for likelihood-based models, which would have to learn a sudden drop of
                likelihood to 0 beyond those borders. By stretching out the borders, the drop
                becomes less sudden, which should be easier to model. `alpha` should generally be
                chosen slightly above 0, e.g. 0.05 or below. We got good results using 0.001. This
                transfrorm should only be necessary for specific kinds of models which we will warn
                you about in class, but feel free to experiment with it.
            augment_transforms: Transforms you want to be applied only to the training data, i.e.
                data augmentation. NOTE that most augmentations negatively affect data quality, and
                would make your generative model learn to generate such data (e.g. rotated or
                transposed images). As such, this is only really useful for training classifiers for
                evaluation.
            additional_transforms: Any transforms you want on BOTH training and testing data besides
                standard `ToTensor()` and possibly padding/flipping, or transforms added through
                `resize` or `normalize` arguments.  
                NOTE: These are applied *after* `augment_transforms`.
            no_flip: If `True`, *don't* apply PhaseFlip random transform to training data.
            cutmixup: If given, apply cutmix and/or mixup. DO NOT USE for generative models. Only
                used for training classifiers. It's another augmentation, but goes into the
                dataloader, so unfortunately it's a separate argument.  
                Needs to be a tuple of two floats, where the first is the `alpha` for mixup, and
                the second the `alpha` for cutmix. If either entry is `None`, that augmentation
                won't be applied. For each batch, there is a uniform probability that mixup will be
                applied, or cutmix, or neither.
                TODO no idea if this works for audio/1D data.
        """
        super().__init__(dataset=dataset,
                         batch_size=batch_size,
                         num_workers=num_workers,
                         persistent_workers=persistent_workers,
                         root=root,
                         normalize=normalize,
                         augment_transforms=augment_transforms,
                         additional_transforms=additional_transforms,
                         no_flip=no_flip, cutmixup=cutmixup)

    def _make_datasets(self,
                       train_transform: Transform | None = None,
                       test_transform: Transform | None = None,
                       download: bool = False) -> tuple[Dataset, Dataset]:
        """Create and return train and test datasets, downloading data if requested.

        NOTE that, since many of the datasets we provide do not come with separate valid/test
        splits, we go the lazy route and just provide train/test splits.  
        NOTE also that not all datasets support downloading. Those datasets will have to be
        downloaded manually beforehand.

        Parameters:
            train_transform: `Transform` to be applied to training data.
            test_transform: `Transform` to be applied to test data.
            download: If `True`, download data if it can't be found in the root folder. If this is
                `False` and the data isn't found, the process will crash. Not all datasets support
                downloading; for those, this argument does nothing.

        Raises:
            ValueError: If an unknown dataset was requested.
        """
        if self.dataset == "speechcommands":
            train_data = datasets.SPEECHCOMMANDS(root=self.root,
                                                 subset="training",
                                                 download=download)
            test_data = datasets.SPEECHCOMMANDS(root=self.root,
                                                subset="testing",
                                                download=download)
        else:
            raise ValueError(f"Unknown dataset {self.dataset}!")
        train_data = AudioDataset(train_data, transform=train_transform, labels=self.class_names)
        test_data = AudioDataset(test_data, transform=test_transform, labels=self.class_names)

        return train_data, test_data

    def _make_transforms(self) -> tuple[Transform, Transform]:
        """Create all train/test transforms.
        
        There is a number of "always-on" transforms that depend on the dataset. Other than that,
        `augment_transforms` are added to training, `additional_transforms `to both, as is
        normalization. Note that dataset statistics must have already been computed at this point if
        normalization is requested.

        Returns:
            Tuple of train and test transform (bundled via Compose).

        Raises:
            ValueError: If normalization is requested, but parameters have not been computed for
                this dataset, or if an invalid `normalizer` was requested.
        """
        train_transforms = self.necessary_transforms()
        test_transforms = self.necessary_transforms()
    
        if self.augment_transforms is not None:
            train_transforms += self.augment_transforms
        if self.additional_transforms is not None:
            train_transforms += self.additional_transforms
            test_transforms += self.additional_transforms

        if self.do_normalize is not None:
            if self.do_normalize in STATISTICS_NORMALIZERS:
                if not self.prepared:
                    raise ValueError("Cannot create normalization transforms before prepare_data "
                                     "has been called!")
                normalizer = Normalize(self.statistics.mean, self.statistics.stddev)
            elif isinstance(self.do_normalize, float):
                normalizer = Tanhit(alpha=self.do_normalize)
            else:
                raise ValueError(f"Invalid normalization {self.do_normalize}. Honestly you should "
                                 "never have gotten this far!")
            train_transforms.append(normalizer)
            test_transforms.append(normalizer)
        else:
            normalizer = Identity()
        self.normalizer = normalizer  # saved so plotting methods can access the invert() method
        
        if self.do_flip:
            train_transforms.append(PhaseFlip())
            
        return Compose(train_transforms), Compose(test_transforms)

    def necessary_transforms(self) -> list[Transform]:
        """Bundle a bunch of "must-have" transforms for different datasets.
        
        Returns:
            List of transforms (NOT `Compose()`!).
        """
        transforms = []
        if self.dataset == "speechcommands":
            transforms.append(ToFixedLength(16384))
        return transforms

    def train_data_simple(self,
                          download: bool = False) -> Dataset:
        """Create and return a basic version of the training data.
        
        This applies only necessary transforms. Can be used as a dummy to guarantee data is
        downloaded, or to compute statistics, where you don't want to tranform the original data, or
        if you want un-augmented training data for whatever reason.

        Parameters:
            download: If `True`, download data if supported. Will crash if this is `False` and data
                has not been downloaded previously. Not all datasets support download; those must be
                manually downloaded in any case.
        """
        transform = Compose(self.necessary_transforms())
        train_data, _ = self._make_datasets(transform,
                                            transform,
                                            download=download)
        return train_data

    @override
    def prepare_data(self):
        train_data = self.train_data_simple(download=True)

        if self.do_normalize is not None:
            if isinstance(self.do_normalize, float):
                if not 0 < self.do_normalize < 1:
                    raise ValueError("Logit transform requires alpha to be in the range (0, 1), "
                                     f"but got {self.do_normalize}")
            elif isinstance(self.do_normalize, str):
                if self.do_normalize.startswith("mean_std"):
                    rank_zero_info("\nMean-Std normalization requested.")
                    mean, stddev = self.get_statistics(train_data)
                else:
                    raise ValueError(f"Invalid normalization {self.do_normalize}. Allowed are "
                                     "'mean_std_<mode>', or a float value for logit.")
                self.statistics = DatasetStatistics(mean=mean, stddev=stddev)
            else:
                raise ValueError(f"Invalid normalization {self.do_normalize}. Allowed are "
                                 "'mean_std_<mode>', or a float value for logit.")

        self.prepared = True

    @override
    def train_dataloader(self) -> DataLoader[tuple[SequenceBatchFloat, LabelBatch]]:
        if self.cutmixup is not None:
            rank_zero_info("\nWARNING! You have enabled cutmix/mixup. This only makes sense for "
                           "training classifier networks. Hope you know what you are doing!\n")
            transforms = [Lambda(lambda x: x)]
            mixup, cutmix = self.cutmixup
            if mixup is not None:
                transforms.append(MixUp(num_classes=self.n_classes, alpha=mixup))
            if cutmix is not None:
                transforms.append(CutMix(num_classes=self.n_classes, alpha=cutmix))
            cutmixup = RandomChoice(transforms)
    
            def collate_fn(batch: list[tuple[SequenceFloat, ScalarIndex]]) -> tuple[SequenceBatchFloat,
                                                                                    LabelBatch]:
                return cutmixup(*default_collate(batch))
        else:
            collate_fn = None
            
        # NOTE drop_last=True for training drops the last "leftover" batch if it's smaller than the
        # batch size -> guarantees consistent batch size always
        return DataLoader(self.train_data,
                          batch_size=self.batch_size,
                          pin_memory=True,
                          num_workers=self.num_workers,
                          persistent_workers=self.persistent_workers,
                          drop_last=True,
                          shuffle=True,
                          collate_fn=collate_fn)

    def basic_dataloader(self,
                         dataset: Dataset) -> DataLoader[tuple[SequenceBatchFloat, LabelBatch]]:
        """Returns a simple no-frills dataloader for the input dataset.

        This dataloader is not shuffled, does not drop the last batch if it's smaller, and uses the
        default collate function.
        
        Parameters:
            dataset: The dataset to get a dataloader for.

        Returns:
            A dataloader for the dataset.
        """
        return DataLoader(dataset,
                          batch_size=self.batch_size,
                          pin_memory=True,
                          num_workers=self.num_workers,
                          persistent_workers=self.persistent_workers)


class AudioDataset(Dataset):
    """Wrapper that adds transform interface.
    
    `torchaudio` datasets don't have this for some reason. We also optionally support mapping string
    labels to indices.
    """
    def __init__(self,
                 dataset: Dataset,
                 transform: Transform | None = None,
                 labels: list[int] | None = None):
        """Configure the dataset.
        
        Parameters:
            dataset: Base torchaudio dataset to wrap. This has only been tested for
                `SPEECHCOMMANDS`.
            transform: `Transform` to apply to the inputs.
            labels: Optional list of string labels, as in the `CLASS_NAMES` in the `utils` module.
                Necessary for datasets that output string labels so they can be translated to ints.
        """
        self.dataset = dataset
        self.transform = transform
        self.str_to_ind = dict(zip(labels, range(len(labels)))) if labels is not None else None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        # NOTE could also use sample rate, might be needed for some transforms
        waveform, _, label, *_ = self.dataset[idx]

        if self.transform is not None:
            waveform = self.transform(waveform)
        if self.str_to_ind is not None:
            label = torch.tensor(self.str_to_ind[label], dtype=torch.int64)

        return waveform, label
