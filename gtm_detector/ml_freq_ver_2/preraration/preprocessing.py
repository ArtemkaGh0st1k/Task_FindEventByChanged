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

    half_year_str_list = list(stats_reader.half_year_stats.keys())

    label_wells : list[Well] = []
    for row in df_sorted_by_date.itertuples(index=False):

        start_date : pd.Timestamp = row.start_date
        end_date : pd.Timestamp = row.end_date

        if start_date > end_date:
            raise

        start_date_str = get_half(start_date)
        end_date_str = get_half(end_date)

        start_date_idx = half_year_str_list.index(start_date_str)
        end_date_idx = half_year_str_list.index(end_date_str) + 1

        req_half_year_wells = dict(list(half_year_wells.items())[start_date_idx:end_date_idx])

        merged_index : pd.TimedeltaIndex = None
        frames : list[pd.DataFrame] = []

        catch_exc = False
        for period, req_wells in req_half_year_wells.items():

            try:
                req_well = [rqw for rqw in req_wells if rqw.well_id == row.well_id][0]
            except IndexError:
                catch_exc = True
                break

            frame = req_well.frame.copy()
            frames.append(frame)

            merged_index = (frame.index.copy()
                            if merged_index is None
                            else stats_reader._merge_half_year(merged_index, stats_reader.half_year_stats[period]))

        if catch_exc: 
            continue

        result_frame = pd.concat(frames, axis=0)
        result_frame = result_frame.reindex(merged_index)
        result_frame.sort_index()

        label_well = Well(row.well_id, row.cluster_id, result_frame)
        label_well.labels = Interval(start_date, end_date)
        
        label_wells.append(label_well)


    return label_wells


def check_empty_values(label_wells : list[Well]) -> list[str]:

    id_empty_wells : list[str] = []
    count = 0
    for well in label_wells:
        has_nan = well.frame.isna().any().any()

        if has_nan:
            id_empty_wells.append(well.well_id)
            count += 1
            print(f"{well.well_id}={has_nan}")

    print(f"Общее число скважин, если есть хотя бы один пропуск = {count}")
    return id_empty_wells


def get_half(date : pd.Timestamp):
    match date.year:
        case 2020:
            if date.month < 6: return "start_20"
            else: return "end_20"

        case 2021:
            if date.month < 6: return "start_21"
            else: return"end_21"

        case 2022:
            if date.month < 6: return "start_22"
            else: return "end_22"

        case 2023:
            if date.month < 6: return "start_23"
            else: return "end_23"

        case 2024:
            if date.month < 6: return "start_24"
            else: return "end_24"

        case 2025:
            if date.month < 6: return "start_25"
            else: return "end_26"

        case 2026:
            if date.month < 6: return "start_26"
            else: return "end_26"

        case _:
            raise



def make_pipeline():
    pass