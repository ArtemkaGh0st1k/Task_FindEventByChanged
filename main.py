from gtm_detector.ml_freq_ver_2.excel.labels.reader import LabelExcelReader
from gtm_detector.ml_freq_ver_2.excel.labels.eda import LabelEDA

if __name__ == "__main__":

    l_reader = LabelExcelReader()
    df = l_reader.read()

    l_eda = LabelEDA()
    l_eda.visualize(df)