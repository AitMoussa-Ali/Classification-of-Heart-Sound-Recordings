import re
from pathlib import Path

import numpy as np
import pandas as pd

from Data_pre_processing.data_cleaning import data_cleaning, split_train_test
from Data_pre_processing.Signal_treatement import split_signals_and_build


RECORDING_KEY = ["folder name", "file"]
APPENDIX = Path(__file__).resolve().parents[1] / "Dataset" / "annotations" / "Online_Appendix_training_set.csv"


# Cette fonction permet de construire les bags et les labels à partir des enregistrements et des segments.
# chaque bag est retrouvé explicitement par dossier et fichier. La fonction signale notamment une annotation dupliquée, un enregistrement sans fenêtres ou une classe incohérente.
def build_recording_bags(records, segments):
    """Return bags and labels in annotation order using the composite recording key."""
    groups = segments.groupby(RECORDING_KEY, sort=False)
    if records.duplicated(RECORDING_KEY).any() or len(groups) != len(records):
        raise ValueError("Expected exactly one bag per annotated recording.")
    if not records["class"].isin([-1, 1]).all():
        raise ValueError("Expected normal (-1) and abnormal (1) annotation classes.")

    bags = []
    for folder, name, label in records[[*RECORDING_KEY, "class"]].itertuples(index=False, name=None):
        key = (folder, name)
        if key not in groups.indices:
            raise ValueError(f"No windows for {folder}/{name}.")
        group = groups.get_group(key)
        if not group["class"].eq(label).all():
            raise ValueError(f"Window labels disagree with the annotation for {folder}/{name}.")
        bags.append(np.stack(group.sort_values("start_sample")["signal"]).astype(np.float32))
    return bags, records["class"].eq(1).to_numpy(dtype=np.int64)


def recording_subject_groups(records):
    """Group explicit subject IDs and the inferred C/S identifiers in training-a."""
    columns = ["Database", "Challenge record name", "Subject ID", "Original record name"]
    appendix = pd.read_csv(APPENDIX, usecols=columns, dtype=str, keep_default_na=False)
    appendix = appendix.apply(lambda column: column.str.strip())
    lookup = appendix.set_index(columns[:2], verify_integrity=True)[columns[2:]]
    groups = []
    sources = []
    for folder, name in records[RECORDING_KEY].itertuples(index=False, name=None):
        subject, original = lookup.loc[(folder, name)] if (folder, name) in lookup.index else ("", "")
        inferred = re.fullmatch(r"(C\d+)S\d+", original) if folder == "training-a" else None
        if subject:
            groups.append(f"{folder}:subject:{subject}")
            sources.append("explicit")
        elif inferred:
            groups.append(f"{folder}:subject:{inferred[1]}")
            sources.append("inferred")
        else:
            groups.append(f"{folder}:recording:{name}") 
            sources.append("recording")
    return np.asarray(groups), np.asarray(sources)


def upload_data(
    segment_duration: int, overlap: float = 2.5, *, include_groups=False,
    normalisation: str = "z-score", target_sample_rate: int | None = None,
):
    _, records = data_cleaning()
    development, held_out = split_train_test(records)
    partitions = []
    for partition in (development, held_out):
        segments = split_signals_and_build(
            partition, segment_duration=segment_duration, overlap=overlap,
            normalisation=normalisation, target_sample_rate=target_sample_rate,
        )
        partitions.append(build_recording_bags(partition, segments))
    if include_groups:
        groups, _ = recording_subject_groups(development)
        return (*partitions, groups)
    return tuple(partitions)
