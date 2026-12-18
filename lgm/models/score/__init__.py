"""Score-based models as introduced by Yang Song et al.

The architecture for these models is flexible in principle, but we use a CNN U-Net. This is the
classic default choice, and works pretty well.

REFERENCES
Original paper: https://arxiv.org/abs/1907.05600
Improved version: https://arxiv.org/abs/2006.09011
"""
from .fun import generate_omega
from .model import ScoreModel
from .training import ScoreTrainingModule
