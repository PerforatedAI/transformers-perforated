<!---
Copyright 2021 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Audio classification examples

The following examples showcase how to fine-tune `Wav2Vec2` for audio classification using PyTorch.

Speech recognition models that have been pretrained in unsupervised fashion on audio data alone,
*e.g.* [Wav2Vec2](https://huggingface.co/transformers/main/model_doc/wav2vec2.html),
[HuBERT](https://huggingface.co/transformers/main/model_doc/hubert.html),
[XLSR-Wav2Vec2](https://huggingface.co/transformers/main/model_doc/xlsr_wav2vec2.html), have shown to require only
very little annotated data to yield good performance on speech classification datasets.

## Single-GPU

The following command shows how to fine-tune [wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base) on the 🗣️ [Keyword Spotting subset](https://huggingface.co/datasets/superb#ks) of the SUPERB dataset.

```bash
python run_audio_classification.py \
    --model_name_or_path facebook/wav2vec2-base \
    --dataset_name superb \
    --dataset_config_name ks \
    --output_dir wav2vec2-base-ft-keyword-spotting \
    --remove_unused_columns False \
    --do_train \
    --do_eval \
    --fp16 \
    --learning_rate 3e-5 \
    --max_length_seconds 1 \
    --attention_mask False \
    --warmup_steps 0.1 \
    --num_train_epochs 5 \
    --per_device_train_batch_size 32 \
    --gradient_accumulation_steps 4 \
    --per_device_eval_batch_size 32 \
    --dataloader_num_workers 4 \
    --logging_strategy steps \
    --logging_steps 10 \
    --eval_strategy epoch \
    --save_strategy epoch \
    --load_best_model_at_end True \
    --metric_for_best_model accuracy \
    --save_total_limit 3 \
    --seed 0 \
    --push_to_hub
```

On a single V100 GPU (16GB), this script should run in ~14 minutes and yield accuracy of **98.26%**.

👀 See the results here: [anton-l/wav2vec2-base-ft-keyword-spotting](https://huggingface.co/anton-l/wav2vec2-base-ft-keyword-spotting)

> If your model classification head dimensions do not fit the number of labels in the dataset, you can specify `--ignore_mismatched_sizes` to adapt it.

## Multi-GPU

The following command shows how to fine-tune [wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base) for 🌎 **Language Identification** on the [CommonLanguage dataset](https://huggingface.co/datasets/anton-l/common_language).

```bash
python run_audio_classification.py \
    --model_name_or_path facebook/wav2vec2-base \
    --dataset_name common_language \
    --audio_column_name audio \
    --label_column_name language \
    --output_dir wav2vec2-base-lang-id \
    --remove_unused_columns False \
    --do_train \
    --do_eval \
    --fp16 \
    --learning_rate 3e-4 \
    --max_length_seconds 16 \
    --attention_mask False \
    --warmup_steps 0.1 \
    --num_train_epochs 10 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 4 \
    --per_device_eval_batch_size 1 \
    --dataloader_num_workers 8 \
    --logging_strategy steps \
    --logging_steps 10 \
    --eval_strategy epoch \
    --save_strategy epoch \
    --load_best_model_at_end True \
    --metric_for_best_model accuracy \
    --save_total_limit 3 \
    --seed 0 \
    --push_to_hub
```

On 4 V100 GPUs (16GB), this script should run in ~1 hour and yield accuracy of **79.45%**.

👀 See the results here: [anton-l/wav2vec2-base-lang-id](https://huggingface.co/anton-l/wav2vec2-base-lang-id)

> [!NOTE]
> `--dataset_name common_language` no longer works. CommonLanguage is a script-based dataset,
> which `datasets` has dropped, so every copy of it (`common_language`, `anton-l/common_language`
> and `speechbrain/common_language`) fails to load with
> `RuntimeError: Dataset scripts are no longer supported, but found common_language.py`. The Hub's
> auto-converted parquet branch loads but contains metadata only: it has no `audio` column, and its
> `path` column points at absolute paths on the machine that ran the conversion.
>
> `build_common_language.py` rebuilds the dataset locally from the archive in that same repo, as
> parquet with the `audio` and `language` columns this example expects:
>
> ```bash
> python build_common_language.py --output_dir ~/data/common_language
> ```
>
> Then pass `--dataset_name ~/data/common_language` in place of `--dataset_name common_language`,
> keeping `--audio_column_name audio --label_column_name language`. The download is 3.8 GB and the
> parquet files reference the extracted `.wav` files, so the work directory has to be kept.

## Sharing your model on 🤗 Hub

0. If you haven't already, [sign up](https://huggingface.co/join) for a 🤗 account

1. Make sure you have `git-lfs` installed and git set up.

```bash
$ apt install git-lfs
```

2. Log in with your HuggingFace account credentials using `hf`

```bash
$ hf auth login
# ...follow the prompts
```

3. When running the script, pass the following arguments:

```bash
python run_audio_classification.py \
    --push_to_hub \
    --hub_model_id <username/model_id> \
    ...
```

### Examples

The following table shows a couple of demonstration fine-tuning runs.
It has been verified that the script works for the following datasets:

- [SUPERB Keyword Spotting](https://huggingface.co/datasets/superb#ks)
- [Common Language](https://huggingface.co/datasets/common_language)

| Dataset | Pretrained Model | # transformer layers | Accuracy on eval | GPU setup | Training time | Fine-tuned Model & Logs |
|---------|------------------|----------------------|------------------|-----------|---------------|--------------------------|
| Keyword Spotting | [ntu-spml/distilhubert](https://huggingface.co/ntu-spml/distilhubert) | 2 | 0.9706 | 1 V100 GPU | 11min  | [here](https://huggingface.co/anton-l/distilhubert-ft-keyword-spotting) |
| Keyword Spotting | [facebook/wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base) | 12 | 0.9826 | 1 V100 GPU | 14min  | [here](https://huggingface.co/anton-l/wav2vec2-base-ft-keyword-spotting) |
| Keyword Spotting | [facebook/hubert-base-ls960](https://huggingface.co/facebook/hubert-base-ls960) | 12 | 0.9819 | 1 V100 GPU | 14min  | [here](https://huggingface.co/anton-l/hubert-base-ft-keyword-spotting) |
| Keyword Spotting | [asapp/sew-mid-100k](https://huggingface.co/asapp/sew-mid-100k) | 24 | 0.9757 | 1 V100 GPU | 15min  | [here](https://huggingface.co/anton-l/sew-mid-100k-ft-keyword-spotting) |
| Common Language | [facebook/wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base) | 12 | 0.7945 | 4 V100 GPUs | 1h10m  | [here](https://huggingface.co/anton-l/wav2vec2-base-lang-id) |

## PerforatedAI dendrites

In this fork, `run_audio_classification.py` adds [PerforatedAI](https://github.com/PerforatedAI/PerforatedAI)
dendrites to `facebook/wav2vec2-base`, because `perforatedai_configs/wav2vec2-base.json` sits next to the script. Every
PerforatedAI setting lives in that JSON, and any key left out of it keeps its library default. Pass
`--perforate_model False` to train without dendrites, or `--perforated_config_file` to use another JSON.

Install the library with `pip install perforatedai`. Dendrites are then trained by gradient descent. The separate
`perforatedbp` package enables Perforated Backpropagation instead; it needs a license, and the example works without
it.

The results below come from the Keyword Spotting command from [Single-GPU](#single-gpu) above, with checkpoint saving
off (`--save_strategy no`, without `--load_best_model_at_end`, `--save_total_limit` and `--push_to_hub`) and the
dataset's full id, which a recent `huggingface_hub` needs:

```bash
python run_audio_classification.py \
    --model_name_or_path facebook/wav2vec2-base \
    --dataset_name s3prl/superb \
    --dataset_config_name ks \
    --output_dir wav2vec2-base-ft-keyword-spotting-perforatedai \
    --remove_unused_columns False \
    --do_train \
    --do_eval \
    --fp16 \
    --learning_rate 3e-5 \
    --max_length_seconds 1 \
    --attention_mask False \
    --warmup_steps 0.1 \
    --num_train_epochs 5 \
    --per_device_train_batch_size 32 \
    --gradient_accumulation_steps 4 \
    --per_device_eval_batch_size 32 \
    --dataloader_num_workers 4 \
    --logging_strategy steps \
    --logging_steps 10 \
    --eval_strategy epoch \
    --save_strategy no \
    --metric_for_best_model accuracy \
    --seed 0
```

PerforatedAI repeats the 5-epoch schedule once per cycle, adding one dendrite per cycle, and stops on its own when a
cycle improves the best accuracy by less than `pai_improvement_threshold` (0.1%). A run therefore takes several times
longer than the plain example.

### Expected results

Keyword Spotting, `facebook/wav2vec2-base`, one RTX PRO 6000, `--fp16`, gradient-descent dendrites.
Accuracy is `eval_accuracy` on the 6,798-example validation split, mean ± sample standard deviation.

| Run | Seeds | Accuracy | Added parameters |
|-----|-------|----------|------------------|
| The command above with `--perforate_model False`, 5 epochs | 5 | 0.9824 ± 0.0010 | — |
| The command above, 1–2 dendrites | 4 | 0.9842 ± 0.0008 | +0.21% to +0.42% |
| The command above with `--perforate_model False`, 15 epochs | 5 | 0.9842 ± 0.0005 | — |

Per-seed perforated results were 0.9851 (2 dendrites), 0.9844, 0.9838 and 0.9832 (1 dendrite each). The best seed,
0.9851, is higher than any unperforated run at any length.

Read the third row before drawing conclusions. Dendrites cut the error of the published 5-epoch recipe by about 10%
relative for under half a percent more parameters, but each PerforatedAI cycle re-runs the whole schedule, so a
2-dendrite run spends 15 epochs training the main network plus 11 more training candidates. Simply running the
unperforated example for those same 15 epochs reaches the same accuracy more cheaply. On this task the dendrites are
therefore worth roughly what the extra epochs are worth, not more. Keyword Spotting is also close to saturated — at
98.2% over 6,798 examples the entire table spans about 12 validation samples — so it is a good smoke test for the
integration and a poor one for measuring how much dendrites help.

### Lower the learning rate after each restructure

PerforatedAI restarts the learning rate schedule every time it adds a dendrite, so by default each
cycle retrains from the full `--learning_rate`. On a model that has already converged that undoes
the convergence rather than building on it, and the cycle ends below where it started. On the
Language Identification recipe above, whose `3e-4` is meant for fine-tuning from the pretrained
checkpoint, a cycle that began at 0.8125 accuracy came back at 0.7500, with the training loss rising
from 0.03 to 1.7 as the schedule warmed back up to `3e-4`.

`--perforated_restructure_lr_n_multiplier` scales the learning rate of the cycles after a
restructure, leaving the first cycle alone so that it still matches an unperforated baseline. The
same recipe with `--perforated_restructure_lr_n_multiplier 0.1` improved every cycle instead:
0.8011, 0.8111, 0.8212. `0.01` also improved but by less (0.8004 to 0.8091), so the multiplier can be
set too low as well as too high. `--perforated_restructure_lr_p_multiplier` does the same for p mode,
which only exists with perforated backpropagation. Dendrite parameters are scaled by whichever
multiplier applies and then by `dendrite_lr_multiplier` on top, both relative to `--learning_rate`.

Use these whenever a cycle ends below the one before it. That is the symptom of the restarted
schedule being too hot for the model, not of the dendrites themselves: a new dendrite's output
weights start at 0, so the network is unchanged at the moment it is added.

### Notes on the config

Two settings in `perforatedai_configs/wav2vec2-base.json` are specific to this model:

- `module_ids_to_track` lists the seven `wav2vec2.feature_extractor.conv_layers.*.conv` modules. The script calls
  `model.freeze_feature_encoder()`, so those convolutions never receive a backward pass. Perforating them (they match
  `Conv1d` in `module_names_to_perforate`) makes PerforatedAI fail at the first switch with a missing
  `dendrite_storage_shape`. Tracking them instead is the documented fix.
- `module_settings` gives `.classifier` an `output_dimensions` of `[-1, 0]`, matching the 2-D `(batch, labels)` output
  of the classification head rather than the 3-D default.

`perforated_backpropagation` and `no_extra_n_modes` are deliberately absent. `perforatedai` sets both when it is
imported, which marks them as manually set, and manually set keys are never overwritten by a config file — so a value
for either in the JSON is silently ignored. Setting `perforated_backpropagation` to `true` without the `perforatedbp`
package also raises `ValueError`. Leaving both out lets the same file work with or without that package.
