from __future__ import annotations
from dataclasses import field

import pandas as pd

from .interval import Interval


class Well:

    cluster_id : str
    well_id : str 
    frame: pd.DataFrame
    labels: list[Interval] = field(default_factory=list)


    def __len__(self):
        return len(self.frame)