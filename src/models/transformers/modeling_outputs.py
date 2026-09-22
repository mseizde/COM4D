from dataclasses import dataclass
from typing import Optional, Dict

import torch

from ..object_memory import ObjectMemoryState, ObjectPose


@dataclass
class Transformer1DModelOutput:
    sample: torch.FloatTensor
    object_memory: Optional[ObjectMemoryState] = None
    object_pose: Optional[ObjectPose] = None
    representation_features: Optional[Dict[int, torch.FloatTensor]] = None
