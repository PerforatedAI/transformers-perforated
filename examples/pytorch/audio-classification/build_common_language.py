#!/usr/bin/env python
# coding=utf-8
# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Rebuild the CommonLanguage dataset locally, so the language identification example runs.

`common_language`, `anton-l/common_language` and `speechbrain/common_language` are all
script-based datasets. `datasets` dropped support for those, so `load_dataset` on any of
them fails with:

    RuntimeError: Dataset scripts are no longer supported, but found common_language.py

The Hub's auto-converted parquet branch (`revision="refs/convert/parquet"`) loads, but it
holds metadata only: it has no `audio` column, and its `path` column points at absolute
paths on the machine that did the conversion, so it cannot be used for training either.

This script downloads the dataset's own archive, extracts it, and writes parquet files that
`load_dataset` picks up by split name, with the `audio` and `language` columns the example
expects:

    python build_common_language.py --output_dir ~/data/common_language

    python run_audio_classification.py \
        --dataset_name ~/data/common_language \
        --audio_column_name audio \
        --label_column_name language \
        ...

The parquet files reference the extracted .wav files rather than embedding them, so keep
the work directory. Pass --work_dir to put it somewhere other than next to --output_dir.
"""

import argparse
import glob
import os
import tarfile

from datasets import Audio, ClassLabel, Dataset, Features, Value

from huggingface_hub import hf_hub_download


REPO_ID = "anton-l/common_language"
ARCHIVE = "CommonLanguage.tar.gz"
# The archive's own directory name, and the split names it uses on disk.
ARCHIVE_ROOT = "common_voice_kpd"
SPLIT_NAMES = {"train": "train", "dev": "validation", "test": "test"}


def download_and_extract(work_dir):
    """Download the dataset archive and extract it, skipping either step if already done."""
    archive_dir = os.path.join(work_dir, "archive")
    extract_dir = os.path.join(work_dir, "extracted")
    root = os.path.join(extract_dir, ARCHIVE_ROOT)
    if os.path.isdir(root):
        print(f"already extracted at {root}")
        return root

    os.makedirs(archive_dir, exist_ok=True)
    print(f"downloading {ARCHIVE} (3.8 GB) from {REPO_ID}")
    archive_path = hf_hub_download(
        REPO_ID, ARCHIVE, repo_type="dataset", local_dir=archive_dir
    )

    os.makedirs(extract_dir, exist_ok=True)
    print(f"extracting to {extract_dir}")
    with tarfile.open(archive_path) as tar:
        # filter="data" refuses absolute paths and paths outside the destination.
        try:
            tar.extractall(extract_dir, filter="data")
        except TypeError:  # python < 3.12
            tar.extractall(extract_dir)
    if not os.path.isdir(root):
        raise RuntimeError(f"expected {root} in the archive, found {os.listdir(extract_dir)}")
    return root


def read_split(root, archive_split):
    """Read one split's rows from the per-language CSVs.

    The CSVs are UTF-16 and tab separated, with the columns after the leading index being
    client_id, wav_name, sentence, age and gender. A row's language is the name of the
    directory holding its CSV, and its audio sits next to the CSV under
    <split>/<client_id>/<wav_name>.
    """
    rows = []
    missing = 0
    for csv_path in sorted(glob.glob(os.path.join(root, "**", f"{archive_split}.csv"))):
        language = os.path.basename(os.path.dirname(csv_path))
        with open(csv_path, encoding="utf-16") as handle:
            next(handle)  # header
            for line in handle:
                fields = line.strip().split("\t")
                if len(fields) < 6:
                    continue
                client_id, wav_name, sentence, age, gender = fields[1:6]
                audio_path = os.path.join(
                    os.path.splitext(csv_path)[0], client_id, wav_name
                )
                if not os.path.exists(audio_path):
                    missing += 1
                    continue
                rows.append(
                    {
                        "client_id": client_id,
                        "path": audio_path,
                        "audio": audio_path,
                        "sentence": sentence,
                        "age": age,
                        "gender": gender,
                        "language": language,
                    }
                )
    if missing:
        print(f"  skipped {missing} rows whose audio file was not in the archive")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Where to write the parquet files. Pass this as --dataset_name to the example.",
    )
    parser.add_argument(
        "--work_dir",
        default=None,
        help="Where to download and extract the archive. Defaults to <output_dir>_work. "
        "The parquet files reference the extracted audio, so this has to be kept.",
    )
    args = parser.parse_args()

    work_dir = args.work_dir or f"{args.output_dir.rstrip(os.sep)}_work"
    root = download_and_extract(work_dir)

    languages = sorted(
        name for name in os.listdir(root) if os.path.isdir(os.path.join(root, name))
    )
    print(f"{len(languages)} languages")

    features = Features(
        {
            "client_id": Value("string"),
            "path": Value("string"),
            "audio": Audio(sampling_rate=16000),
            "sentence": Value("string"),
            "age": Value("string"),
            "gender": Value("string"),
            "language": ClassLabel(names=languages),
        }
    )

    os.makedirs(args.output_dir, exist_ok=True)
    for archive_split, split in SPLIT_NAMES.items():
        rows = read_split(root, archive_split)
        print(f"{split}: {len(rows)} rows", flush=True)
        dataset = Dataset.from_dict(
            {column: [row[column] for row in rows] for column in features}, features=features
        )
        out = os.path.join(args.output_dir, f"{split}-00000-of-00001.parquet")
        dataset.to_parquet(out)
    print(f"\ndone, pass --dataset_name {args.output_dir} to the example")


if __name__ == "__main__":
    main()
