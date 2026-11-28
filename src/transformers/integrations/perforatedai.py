# Copyright 2026 The HuggingFace Team. All rights reserved.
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
"""
PerforatedAI dendrites for [`Trainer`], enabled with `TrainingArguments.perforate_model`.

https://github.com/PerforatedAI/PerforatedAI
"""

import datetime
import math
import os
import sys

from ..trainer_callback import TrainerCallback
from ..trainer_utils import IntervalStrategy
from ..utils import logging


logger = logging.get_logger(__name__)


def default_config_file(model) -> str | None:
    """`perforatedai_configs/<model name>.json` in the folder of the running script, if that file exists."""
    script = sys.argv[0] if sys.argv else ""
    name = getattr(model, "name_or_path", None) or getattr(getattr(model, "config", None), "_name_or_path", None)
    if not script or not name or not os.path.isfile(script):
        return None
    config = os.path.join(
        os.path.dirname(os.path.abspath(script)),
        "perforatedai_configs",
        f"{os.path.basename(os.path.normpath(name))}.json",
    )
    return config if os.path.isfile(config) else None


def resolve_perforation(model, args, eval_dataset, pai_available) -> bool:
    """
    Decides whether the Trainer perforates `model` and fills in the settings that follow from it.

    `args.perforate_model=None` perforates when a config file is set or found by [`default_config_file`] and the
    Trainer has an eval dataset to score the cycles with. An `eval_strategy` the user left unset becomes `"epoch"`;
    one set to anything else is an error, because PAI scores the model after every epoch.
    """
    if args.perforate_model is False:
        return False
    config = args.perforated_config_file or default_config_file(model)
    if args.perforate_model is None:
        if config is None or not pai_available:
            args.perforate_model = False
            return False
        if eval_dataset is None:
            logger.warning(f"Not perforating the model with {config}: PerforatedAI needs an eval dataset.")
            args.perforate_model = False
            return False
        logger.info(f"Perforating the model with {config}. Pass `--perforate_model False` to train it without.")
        args.perforate_model = True
    args.perforated_config_file = config
    if getattr(args, "_eval_strategy_unset", False):
        args.eval_strategy = IntervalStrategy.EPOCH
        args.do_eval = True
    if args.perforated_switch_on_schedule_end and (
        args.eval_strategy != IntervalStrategy.EPOCH
        or (args.max_steps <= 0 and not float(args.num_train_epochs).is_integer())
    ):
        raise ValueError(
            "`perforated_switch_on_schedule_end` requires `eval_strategy='epoch'` and, without `max_steps`, an integer"
            " `num_train_epochs`"
        )
    return True


def set_cycle_length_from_max_steps(args, num_update_steps_per_epoch):
    """
    With `max_steps`, makes each PAI cycle last the `max_steps` steps of one LR schedule: PAI counts evaluations, one
    per epoch, so the cycle ends at the first evaluation at or after `max_steps` steps.
    """
    if not (args.perforated_switch_on_schedule_end and args.max_steps > 0):
        return
    from perforatedai import globals_perforatedai as GPA

    evaluations = math.ceil(args.max_steps / num_update_steps_per_epoch)
    GPA.pc.set_n_fixed_switch_num(evaluations)
    if GPA.pc.get_perforated_backpropagation():
        GPA.pc.set_p_fixed_switch_num(evaluations)


def is_perforated(model) -> bool:
    from perforatedai import modules_perforatedai as MPA

    return any(isinstance(module, (MPA.PAINeuronModule, MPA.TrackedNeuronModule)) for module in model.modules())


def setup_perforatedai(model, args):
    """
    Configures PAI from `args` and adds dendrites to `model`, unless the caller already perforated it itself.

    Values from `args.perforated_config_file` win over the defaults derived here from `args`, and values set in code
    through `GPA.pc` win over both.
    """
    from perforatedai import globals_perforatedai as GPA
    from perforatedai import utils_perforatedai as UPA

    if args.perforated_config_file is not None:
        GPA.pc.set_config_file(args.perforated_config_file)
        GPA.pc.sync_config_sources()
    if args.perforated_dendrite_lr_multiplier is not None:
        GPA.pc.set_dendrite_lr_multiplier(args.perforated_dendrite_lr_multiplier)
    if not GPA.pc.get_library_validation_score():
        metric = args.metric_for_best_model or "loss"
        GPA.pc.set_library_validation_score(metric if metric.startswith("eval_") else f"eval_{metric}")
    if args.perforated_switch_on_schedule_end:
        # The trainer builds every LR schedule to last num_train_epochs, so switch as soon as it reaches the end.
        GPA.pc.set_switch_mode(GPA.pc.DOING_FIXED_SWITCH)
        GPA.pc.set_n_fixed_switch_num(int(args.num_train_epochs))
        if GPA.pc.get_perforated_backpropagation():
            # Dendrite training with perforated backpropagation also runs for one whole schedule.
            GPA.pc.set_p_fixed_switch_num(int(args.num_train_epochs))
        # PAI applies its threshold between the epochs of a cycle too, so keep every improvement and let
        # PerforatedAICycleCallback apply `perforated_improvement_threshold` to whole cycles.
        GPA.pc.set_improvement_threshold([0.0])
    if is_perforated(model):
        return model

    score_name = GPA.pc.get_library_validation_score()
    maximizing = args.greater_is_better if args.greater_is_better is not None else not score_name.endswith("loss")
    # PAI saves into a folder named after the run in the working directory. The process id keeps runs launched in
    # the same second apart.
    run_name = os.path.basename(os.path.normpath(args.output_dir))
    save_name = f"{run_name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    return UPA.perforate_model(
        model,
        save_name=save_name,
        maximizing_score=maximizing,
        making_graphs=True,
        config_file=args.perforated_config_file,
    )


class PerforatedAICycleCallback(TrainerCallback):
    """
    Ends PAI training at the first cycle whose best validation score beats the best of all previous cycles by less
    than `min_improvement` (relative), by capping `max_dendrites` right before PAI handles the end of that cycle.
    Used with `perforated_switch_on_schedule_end`, which sets PAI to `DOING_FIXED_SWITCH`.
    """

    def __init__(self, min_improvement):
        self.min_improvement = min_improvement
        self.best_before_cycle = None
        self.cycle_best = None
        self.training_ended = False

    def on_train_end(self, args, state, control, **kwargs):
        # Evaluations after training are not part of any cycle.
        self.training_ended = True

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        from perforatedai import globals_perforatedai as GPA

        score_name = GPA.pc.get_library_validation_score()
        if self.training_ended or metrics is None or score_name not in metrics:
            return
        sign = 1 if GPA.pc.get_maximizing_score() else -1
        score = metrics[score_name]
        if self.cycle_best is None or sign * (score - self.cycle_best) > 0:
            self.cycle_best = score
        # Same check PAI's switch_time() does for DOING_FIXED_SWITCH when this score is added right after this callback.
        tracker_vars = GPA.pai_tracker.member_vars
        last_switch = tracker_vars["switch_epochs"][-1] if tracker_vars["switch_epochs"] else 0
        if tracker_vars["num_epochs_run"] - last_switch < GPA.pc.get_n_fixed_switch_num():
            return
        cycle = tracker_vars["num_dendrites_added"]
        if self.best_before_cycle is None:
            logger.info(f"PAI cycle {cycle} ended with best {score_name} {self.cycle_best:.6f}")
        else:
            improvement = sign * (self.cycle_best - self.best_before_cycle) / abs(self.best_before_cycle)
            logger.info(
                f"PAI cycle {cycle} ended with best {score_name} {self.cycle_best:.6f}, {improvement:.4%} better than "
                f"the previous best {self.best_before_cycle:.6f}"
            )
            if improvement < self.min_improvement:
                logger.info(f"Improvement is below {self.min_improvement:.4%}, ending PAI training after this cycle")
                # PAI finishes and reloads its best model instead of restarting once this many dendrites are added.
                GPA.pc.set_max_dendrites(cycle)
        if self.best_before_cycle is None or sign * (self.cycle_best - self.best_before_cycle) > 0:
            self.best_before_cycle = self.cycle_best
        self.cycle_best = None
