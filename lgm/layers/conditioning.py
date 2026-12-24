from abc import ABC, abstractmethod
from typing import override

import torch
from torch import nn

from lgm.types import TabularBatchFloat, VectorBatchFloat, VectorBatchIndex


class ConditioningNet(nn.Module, ABC):
    @override
    def __init__(self,
                 embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim

    @abstractmethod
    def forward(self,
                inputs: torch.Tensor) -> TabularBatchFloat:
        ...

    @abstractmethod
    def random_conditions(self,
                          batch_size: int) -> VectorBatchIndex:
        ...

    @abstractmethod
    def dummy_conditions(self,
                         batch_size: int) -> VectorBatchIndex:
        ...

    @abstractmethod
    def balanced_conditions(self,
                            batch_size: int) -> VectorBatchIndex:
        ...

    @abstractmethod
    def prepare_for_dummy(self,
                          conditioning):
        ...
    

class ClassEmbedding(ConditioningNet):
    """Simple class embedding layer.
    
    Takes class indices and embeds them into vectors. Since further processing offers no additional
    flexibility over direct embedding of indices, we leave it at that.
    """
    @override
    def __init__(self,
                 n_classes: int,
                 embed_dim: int,
                 add_dummy: bool = False):
        """Configure and build the network.

        Parameters:
            n_classes: Number of classes to embed.
            embed_dim: Dimension to embed into.
            add_dummy: If `True`, we add one more class index into the embedding. This is intended
                for guided diffusion, where we can use a dummy class to denote the unconditional
                model.
        """
        super().__init__(embed_dim)
        self.network = nn.Embedding(n_classes + int(add_dummy), embed_dim)
        self.n_classes = n_classes
        self.has_dummy = add_dummy

    @override
    def forward(self,
                inputs: VectorBatchFloat) -> TabularBatchFloat:
        return self.network(inputs)

    @override
    def random_conditions(self,
                          batch_size: int) -> VectorBatchIndex:
        return torch.randint(0, self.n_classes, size=(batch_size,))

    @override
    def dummy_conditions(self,
                         batch_size: int) -> VectorBatchIndex:
        if not self.has_dummy:
            raise ValueError("dummy conditions requested for ClassEmbedding that does not have a "
                "dummy class")
        device = next(self.parameters()).device
        return torch.full((batch_size,), self.n_classes, device=device)

    @override
    def balanced_conditions(self,
                            batch_size: int) -> VectorBatchIndex:
        n_per_class = batch_size // self.n_classes
        if n_per_class == 0:
            n_per_class = 1
            too_many_classes = True
        else:
            too_many_classes = False

        labels = torch.repeat_interleave(torch.arange(0, self.n_classes), repeats=n_per_class)
        if too_many_classes:
            labels = labels[:batch_size]
        else:
            labels = torch.nn.functional.pad(labels,
                                            pad=(0, batch_size - self.n_classes * n_per_class),
                                            mode="constant",
                                            value=self.n_classes - 1)
        return labels

    @override
    def prepare_for_dummy(self,
                          conditioning):
        return conditioning


class AttributeEmbedding(ConditioningNet):
    """Embedding network for attributes like given for CelebA.
    
    Since any input may have multiple attributes `True`, we cannot just do an embedding. We
    implement the conditioning net as a simple MLP taking in the binary attribute vectors.
    """
    @override
    def __init__(self,
                 n_attributes: int,
                 n_hidden_layers: int,
                 embed_dim: int,
                 activation_fn: type[nn.Module] = nn.Mish,
                 add_dummy: bool = False,
                 random_prob: float = 0.1):
        """Configure and build the network.

        Parameters:
            n_classes: Number of classes to embed.
            embed_dim: Dimension to embed into.
            add_dummy: If `True`, we add one more class index into the embedding. This is intended
                for guided diffusion, where we can use a dummy class to denote the unconditional
                model.
        """
        super().__init__(embed_dim)
        self.network = nn.Sequential(nn.Linear(n_attributes + int(add_dummy), embed_dim),
                                     activation_fn())
        for _ in range(n_hidden_layers - 1):
            self.network.append(nn.Linear(embed_dim, embed_dim))
            self.network.append(activation_fn())
        self.network.append(nn.Linear(embed_dim, embed_dim))

        self.n_attributes = n_attributes
        self.has_dummy = add_dummy

        self.draw = torch.distributions.Bernoulli(probs=random_prob)

    @override
    def forward(self,
                inputs: TabularBatchFloat) -> TabularBatchFloat:
        inputs = inputs.to(torch.float)
        inputs = self.prepare_for_dummy(inputs)
        return self.network(inputs)

    @override
    def random_conditions(self,
                          batch_size: int) -> VectorBatchIndex:
        return self.dummy_conditions(batch_size)  # TODO ...?
        #return self.draw.sample((batch_size, self.n_attributes))

    @override
    def dummy_conditions(self,
                         batch_size: int) -> VectorBatchIndex:
        if not self.has_dummy:
            raise ValueError("dummy conditions requested for AttributeEmbedding that does not have a "
                "dummy class")
        device = next(self.parameters()).device
        dummy_column = torch.ones(batch_size, 1, device=device)
        others = -1*torch.ones(batch_size, self.n_attributes, device=device)
        return torch.cat((others, dummy_column), dim=1)

    @override
    def balanced_conditions(self,
                            batch_size: int) -> VectorBatchIndex:
        return self.random_conditions(batch_size)  # TODO ...?

    @override
    def prepare_for_dummy(self,
                          conditioning):
        if not self.has_dummy or conditioning.shape[1] == self.n_attributes + 1:
            return conditioning

        dummy_column = torch.zeros(conditioning.shape[0], 1, device=conditioning.device)
        return torch.cat((conditioning, dummy_column), dim=1)
