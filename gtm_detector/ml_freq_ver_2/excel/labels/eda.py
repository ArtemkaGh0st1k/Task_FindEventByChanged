"""
Для размеченных данных проанализировать следующее:

1. Медиану текущ/нов знач; мин знач; макс знач; разброс
2. В среднем по времени длится мероприятие
    2.1 Возможно отфильтровать по причине окончания

"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


DIR_SAVE = Path(__file__).parent

class LabelEDA:
    def __init__(self):
        pass


    def visualize(self, df : pd.DataFrame):

        df["delta_t_days"] = (df["end_date"] - df["start_date"]).dt.days
        df["delta_f"] = df["after_f"] - df["before_f"]

        fig, axes = plt.subplots(1, 2)

        df[["delta_t_days"]].boxplot(ax=axes[0], medianprops=dict(color="red", linewidth=2))
        df[["delta_f"]].boxplot(ax=axes[1], medianprops=dict(color="red", linewidth=2))

        axes[0].set_xlabel("Временной признак")
        axes[0].set_ylabel("Дней")
        axes[1].set_xlabel("Частотный признак")
        axes[1].set_ylabel("Изменение частоты")

        plt.savefig(DIR_SAVE / "eda_delta_td_f.png")
        plt.show(block=True)
