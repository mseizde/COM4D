from dataclasses import dataclass
from typing import Optional, Dict

import torch

@dataclass
class Transformer1DModelOutput:
    sample: torch.FloatTensor
    representation_features: Optional[Dict[int, torch.FloatTensor]] = None
