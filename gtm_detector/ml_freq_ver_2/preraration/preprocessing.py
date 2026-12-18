import pandas as pd
import numpy as np

from ..excel.labels.reader import LabelExcelReader
from ..excel.stats.reader import StatsExcelReader
from ..data.well import Well, Interval


DELTA_DAYS = 365


def get_only_year_label(delta_days = DELTA_DAYS):
    """Очищает строки, где эффект продолжался больше года"""

    label_reader = LabelExcelReader()
    df = label_reader.read()

    print("ДО: ", len(df))

    delta_d = pd.Timedelta(days=delta_days)
    df_copy = df.query('(end_date - start_date) <= @delta_d').copy()

    print("ПОСЛЕ", len(df_copy))

    return df_copy


def get_well_by_period(df : pd.DataFrame):

    df_copy = df.copy()
    df_sorted_by_date = df_copy.sort_values(by='start_date')

    stats_reader = StatsExcelReader()
    half_year_wells = stats_reader.read()
    half_year_wells = stats_reader.convert_to_well_half_year(half_year_wells.copy())

    for row in df_sorted_by_date.itertuples(index=False):

        start_date : pd.Timestamp = row.start_date
        end_date : pd.Timestamp = row.end_date

        # находим диапазон дат откуда будут браться статистика
        # может быть диапазон больше полугода и уходит в следующие диапазноы

        req_well : Well = None
        index : pd.TimedeltaIndex = None
        res_df : pd.DataFrame = None
        for d, p in stats_reader.half_year_stats.items():

            # продумать млгоритм склеивания start_date и end_date
            if start_date >= p.min() and start_date <= p.max():
                wells_by_half_year = half_year_wells.get(d)

                req_well = [w for w in wells_by_half_year if w.well_id == row.well_id][0]
                if not res_df:
                    res_df = req_well.frame.copy()
                    index = res_df.index.copy()
                else:
                    index = stats_reader._merge_half_year(index.copy(), p.copy())
                    res_df.join(req_well.frame, how='outer')
                    res_df.reindex(index)   

        well = Well(row.well_id, row.cluster_id, res_df)
        well.labels = Interval(start_date, end_date)
                

        var = 3



def make_pipeline():
    pass