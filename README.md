# DLC Assignment 2 - Operation Night Shift

Character-level CNN for phishing URLs and LSTM for HDFS log anomalies. Labels: 1 = phishing / anomaly.

## Install
    pip install -r requirements.txt

## Datasets (not included)
    data/PhiUSIIL_Phishing_URL_Dataset.csv          UCI, id 967
    data/HDFS_v1/preprocessed/Event_traces.csv      Loghub HDFS_v1.zip (doi.org/10.5281/zenodo.8196385)
    data/HDFS_v1/preprocessed/anomaly_label.csv
    data/HDFS_v1/preprocessed/HDFS.log_templates.csv

## Run order (from this folder)
1. `01_urls_baseline.ipynb` - class comparison, domain split, TF-IDF baseline, format check
2. `02_char_cnn.ipynb` - CNN training and URL test results
3. `03_redteam.ipynb` - red-team URLs and format edits
4. `04_hdfs_rnn.ipynb` - count baseline, LSTM, order test, examples
5. `05_handover.ipynb` - predict.py runs and forecast

The notebooks write intermediate files to `work/`. Each takes about 1-4 minutes on 4 CPU cores.

## Scoring new data (needs only `models/`, no datasets)
    python predict.py input.csv output.csv
The input has a column `url`, or a column `events` such as `E5 E22 E5 E11`.
Output: the same rows plus `score` (0-1) and `alert` (0/1). URLs are never opened.
