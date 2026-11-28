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

