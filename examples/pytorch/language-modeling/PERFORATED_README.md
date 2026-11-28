# PerforatedAI dendrites for BERT masked language modeling

`run_mlm.py --perforate_model` adds [PerforatedAI](https://github.com/PerforatedAI/PerforatedAI) dendrites to a BERT model. Training then runs in cycles of `--num_train_epochs` epochs, adding one dendrite per cycle, and keeps lowering the eval loss of models that have stopped improving with standard training.

## Results

Eval perplexity on FineWeb-Edu (lower is better). The baseline is a standard `run_mlm.py` fine-tuning run of the pretrained checkpoint, at the example's default settings. The perforated result is what the perforated workflow produces with the model's default config, which adds dendrites to the MLM head over a series of training cycles.

| Model | Parameters | Baseline | Perforated | Perplexity change | Added parameters |
|---|---|---|---|---|---|
| bert-mini | 11.2M | 18.17 | **15.95** | **−12.2%** | +3.6% |
| bert-small | 28.8M | 11.12 | **10.09** | **−9.3%** | +5.5% |
| bert-base | 109.5M | 6.79 | **6.17** | **−9.1%** | +2.7% |
| bert-large | 335.2M | 5.60 | **5.25** | **−6.3%** | +1.6% |

Every model we tried improved, for 1.6–5.5% more parameters. If you want a better result out of the gate without working through hyperparameters yourself, turning dendrites on is worth it.

### Per added parameter

| Model | Parameters | Baseline Model | Baseline with additional epochs | Perforated Model | Perplexity change | Added parameters | Moving up to this model: perplexity gained per 1M added parameters | Perforating the previous model: perplexity gained per 1M added parameters |
|---|---|---|---|---|---|---|---|---|
| bert-mini | 11.2M | 18.17 | 16.30 | **15.95** | **−2.2%** | +3.6% | | |
| bert-small | 28.8M (+157%) | 11.12 | 10.24 | **10.09** | **−1.5%** | +5.5% | 0.344 | **0.869** |
| bert-base | 109.5M (+280%) | 6.79 | 6.22 | **6.17** | **−0.8%** | +2.7% | 0.050 | **0.096** |
| bert-large | 335.2M (+206%) | 5.60 | 5.25 | 5.25 | no gain | +1.6% | 0.0043 | **0.017** |

Perforating a model improved it 1.9–3.9× more per added parameter than moving up to the next BERT size: perforated bert-base gained 0.017 perplexity per 1M added parameters, moving up to bert-large 0.0043.

- **Baseline Model**: one standard 3-epoch fine-tuning run of the pretrained checkpoint with `run_mlm.py` (command below).
- **Baseline with additional epochs**: the same model trained further until another 3 epochs lowered the eval loss by less than 0.1%. This is the best result we could get without dendrites.
- **Perforated Model**: `--perforate_model` with the model's default config, starting from the baseline with additional epochs: 6 dendrites on bert-mini and bert-small, and 5 on bert-base and bert-large, where training ended because the first try at a 5th dendrite did not lower the eval loss. The perplexity change is relative to the baseline with additional epochs, and the added parameters are relative to the model's size. The percentage next to each model's size is its increase over the previous row's model.
- **Moving up to this model** compares this model's baseline with additional epochs against the previous row's, per million extra parameters. **Perforating the previous model** shows the same for the previous row's Perforated Model.
- On bert-large, restarting the learning rate schedule raised the fully trained model's perplexity to 5.29 before the first dendrite, and the dendrites brought it back to 5.25 but not below.
- The runs use 500,000 training and 5,000 eval sequences of 128 tokens. Results vary by about ±0.005 eval loss between seeds. The bert-base and bert-large Baseline Model numbers were measured with eval masks redrawn at every evaluation, which adds about ±0.01.

With a bigger parameter budget, the `_top_layer` configs also add dendrites to every Linear layer of the top encoder layer. They give the biggest absolute gains, at a much higher parameter cost:

| Model | Perforated Model | Perplexity change | Added parameters |
|---|---|---|---|
| bert-mini | 15.41 | −5.5% | +46.7% |
| bert-small | 9.98 | −2.6% | +71.8% |

What we found along the way:

- **The gain is larger on other data.** On CNN/DailyMail, the top-layer config lowered bert-mini's perplexity by 10.3% (from 11.22 to 10.07).
- **The gain comes from the dendrites, not just from the added parameters.** Adding the same number of ordinary neurons gave less, often much less; see below.
- **Put dendrites close to the output.** Dendrites on the MLM head give the most gain per added parameter, dendrites in the top encoder layer the most absolute gain, and both beat dendrites in every layer: on bert-mini, 12 dendrites in the top layer beat 6 dendrites in every layer with half the added parameters.
- **More dendrites keep helping.** With 12 head dendrites (+7.4% parameters), bert-mini reached 15.64 (−4.0%).
- **Give each dendrite plenty of data.** On bert-mini, 4× more training samples per epoch doubled the gain per added parameter.

## Dendrites vs. adding ordinary neurons

The cheapest way to add dendrites is on the MLM head's transform dense only: each dendrite adds 0.3–0.6% parameters. To check that dendrites are a better use of a small parameter budget than ordinary fully connected neurons, we added the same number of parameters to the same fully trained models as extra width (a parallel hidden layer in the head transform, or more FFN neurons in the top encoder layer) or extra depth (residual hidden × hidden layers in the head), and trained them for the same number of 3-epoch cycles.

Eval perplexity on FineWeb-Edu after the extra training, with the perplexity gained per 1M added parameters (relative to the same training without additions) in brackets:

| Model | Added parameters | Same training, nothing added | Head dendrites | Extra head width | Extra head depth | Extra FFN width, top layer |
|---|---|---|---|---|---|---|
| bert-mini | +3.6%, 6 cycles | 16.10 | **15.95** (0.37) | 16.04 (0.16) | 16.05 (0.13) | 16.09 (0.04) |
| bert-mini, second seed | +3.6%, 6 cycles | 15.95 | **15.81** (0.34) | 15.89 (0.15) | | |
| bert-small | +5.5%, 6 cycles | 10.18 | **10.09** (0.057) | 10.14 (0.030) | 10.14 (0.029) | |
| bert-base | +2.7% (dendrites), +3.2–3.3% (others) | 6.23 | **6.17** (0.023) | 6.23 (0.000) | 6.23 (0.001) | |
| bert-mini | +7.4%, 12 cycles | 15.99 | 15.64 (0.41) | 15.65 (0.41) | | |

- With a few percent of added parameters, dendrites improved bert-mini 2.2–2.3× more per added parameter than the best extra width and 2.9× more than the best extra depth, and bert-small about 1.9× more than either. On bert-base, extra width or depth did not improve the fully trained model at all, while 5 dendrites lowered perplexity from 6.23 to 6.17.
- With a larger budget and longer training (+7.4% over 12 cycles on bert-mini), extra head width caught up with the dendrites.
- Every option got its best learning rate: dendrites at 30×, width at 1× (3× was worse), depth at 10× on bert-mini and bert-base and 3× on bert-small. The extra neurons start at zero output like dendrites and are present from the first cycle, while dendrites are added one per cycle. Runs whose cycles stop improving get one retry, like a dendrite that does not improve.

## Turning on PerforatedAI

Add two flags to a standard `run_mlm.py` command:

```bash
python examples/pytorch/language-modeling/run_mlm.py \
    --model_name_or_path bert-base-uncased \
    --dataset_name HuggingFaceFW/fineweb-edu \
    --dataset_config_name sample-10BT \
    --per_device_train_batch_size 32 \
    --per_device_eval_batch_size 32 \
    --learning_rate 2e-5 \
    --num_train_epochs 3 \
    --eval_strategy epoch \
    --max_seq_length 128 \
    --max_train_samples 500000 \
    --max_eval_samples 5000 \
    --do_train \
    --do_eval \
    --perforated_config_file examples/pytorch/language-modeling/perforatedai_configs/bert_base.json \
    --output_dir ./output/bert-base-fineweb-edu-dendrites
```

`perforatedai_configs/` has two configs per BERT size (`tiny`, `mini`, `small`, `medium`, `base` and `large`):

- `bert_<size>.json`, the default, adds dendrites to the MLM head's transform dense. It gives the most improvement per added parameter.
- `bert_<size>_top_layer.json` also adds dendrites to every Linear layer of the top encoder layer, for a bigger improvement at a much higher parameter cost.

The base and large configs also fit the cased checkpoints. PAI saves its best model and its training graphs in a folder named after `--output_dir` in the working directory.

Training stops after the config's 6 dendrites, or earlier at the first cycle that improves the eval loss by less than `--perforated_improvement_threshold` (default 0.1%). What the settings do:

- The configs set PAI's `dendrite_lr_multiplier` to 30, which trains the dendrites at 30× `--learning_rate`. A dendrite's output weights start at 0, so at a fine-tuning learning rate they barely move and the dendrites add nothing. Pass `--perforated_dendrite_lr_multiplier` to override it.
- `--perforated_switch_on_schedule_end` (on by default) adds the next dendrite as soon as the LR schedule ends instead of continuing at learning rate 0.
- `--fixed_eval_masks` (on by default with `--perforate_model`) masks the eval set once. Redrawing the masks at every evaluation moves the eval loss of unchanged weights by about as much as a dendrite improves it, and PAI compares eval losses to decide which model to keep.

## Reproducing the results

Arguments shared by all FineWeb-Edu runs:

```bash
FINEWEB="--dataset_name HuggingFaceFW/fineweb-edu --dataset_config_name sample-10BT \
    --max_train_samples 500000 --max_eval_samples 5000 --max_seq_length 128 \
    --per_device_train_batch_size 32 --per_device_eval_batch_size 32 --learning_rate 2e-5 \
    --num_train_epochs 3 --eval_strategy epoch --do_train --do_eval"
```

For CNN/DailyMail, use `--dataset_name abisee/cnn_dailymail --dataset_config_name 3.0.0` instead of the dataset and sample arguments.

1. **Baseline Model**, from the pretrained checkpoint. Pass `--fixed_eval_masks` to score with the same eval masks as the Perforated Model:

   ```bash
   python examples/pytorch/language-modeling/run_mlm.py $FINEWEB --fixed_eval_masks \
       --model_name_or_path google/bert_uncased_L-4_H-256_A-4 \
       --output_dir ./output/bert-mini-fineweb-edu
   ```

2. **Baseline with additional epochs**: keep training that model until another 3 epochs improve the eval loss by less than 0.1%, and save it.

3. **Perforated Model**, starting from the baseline with additional epochs:

   ```bash
   python examples/pytorch/language-modeling/run_mlm.py $FINEWEB \
       --model_name_or_path ./output/bert-mini-fineweb-edu-trained \
       --tokenizer_name google/bert_uncased_L-4_H-256_A-4 \
          --perforated_config_file examples/pytorch/language-modeling/perforatedai_configs/bert_mini.json \
       --perforated_improvement_threshold 0 \
       --output_dir ./output/bert-mini-fineweb-edu-dendrites
   ```

   `--perforated_improvement_threshold 0` keeps adding dendrites as long as each cycle improves at all. Use `bert_mini_top_layer.json` for the top-layer results. Pass the original tokenizer with `--tokenizer_name` when loading a saved checkpoint: the saved copy is identical but gets a different `datasets` cache fingerprint, so the whole dataset would be tokenized again.

| Model | `--model_name_or_path` | Configs |
|---|---|---|
| bert-mini | `google/bert_uncased_L-4_H-256_A-4` | `bert_mini.json`, `bert_mini_top_layer.json` |
| bert-small | `google/bert_uncased_L-4_H-512_A-8` | `bert_small.json`, `bert_small_top_layer.json` |
| bert-base | `bert-base-uncased` | `bert_base.json`, `bert_base_top_layer.json` |
| bert-large | `bert-large-uncased` | `bert_large.json`, `bert_large_top_layer.json` |
