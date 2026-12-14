from __future__ import annotations
from dataclasses import field

import pandas as pd

from .interval import Interval


class Well:

    def __init__(self, well_id : str, cluster_id : str, frame : pd.DataFrame):
        self.well_id = well_id 
        self.cluster_id = cluster_id
        self.frame = frame
        self.labels: list[Interval] = field(default_factory=list)


    def __len__(self):
        return len(self.frame)