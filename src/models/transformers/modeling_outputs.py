from dataclasses import dataclass
from typing import Optional, Dict

import torch

from ..object_memory import ObjectKinematics, ObjectMemoryState, ObjectPose


@dataclass
class Transformer1DModelOutput:
    sample: torch.FloatTensor
    object_memory: Optional[ObjectMemoryState] = None
    object_pose: Optional[ObjectPose] = None
    object_kinematics: Optional[ObjectKinematics] = None
    pose_features: Optional[torch.FloatTensor] = None
    representation_features: Optional[Dict[int, torch.FloatTensor]] = None
