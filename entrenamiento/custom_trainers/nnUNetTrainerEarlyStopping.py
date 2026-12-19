"""Early-stopping trainer for the MSLesSeg nnU-Net experiments.

The monitored value is nnU-Net's exponentially smoothed foreground Dice
(`ema_fg_dice`), not the noisier Dice measured in a single validation epoch.
"""

import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainerEarlyStopping(nnUNetTrainer):
    """Stop a run after a sustained lack of meaningful validation improvement."""

    min_epochs_before_stopping = 50
    early_stopping_patience = 50
    early_stopping_min_delta = 0.001

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._early_stopping_best_ema = None
        self._early_stopping_best_epoch = None
        self._early_stopping_epochs_without_improvement = 0
        self._should_stop_early = False

    def _restore_early_stopping_state(self):
        """Reconstruct state from nnU-Net's checkpointed EMA history on resume."""
        self._early_stopping_best_ema = None
        self._early_stopping_best_epoch = None
        self._early_stopping_epochs_without_improvement = 0
        ema_values = self.logger.get_value('ema_fg_dice', step=None)
        for epoch, value in enumerate(ema_values[:self.current_epoch]):
            if epoch < self.min_epochs_before_stopping:
                continue
            if (self._early_stopping_best_ema is None or
                    value > self._early_stopping_best_ema + self.early_stopping_min_delta):
                self._early_stopping_best_ema = float(value)
                self._early_stopping_best_epoch = epoch
                self._early_stopping_epochs_without_improvement = 0
            else:
                self._early_stopping_epochs_without_improvement += 1

    def on_train_start(self):
        super().on_train_start()
        self._restore_early_stopping_state()
        self.print_to_log_file(
            'Early stopping policy: monitor=ema_fg_dice, '
            f'min_epochs={self.min_epochs_before_stopping}, '
            f'patience={self.early_stopping_patience}, '
            f'min_delta={self.early_stopping_min_delta:.4f}')

    def on_epoch_end(self):
        super().on_epoch_end()
        completed_epoch = self.current_epoch - 1
        current_ema = float(self.logger.get_value('ema_fg_dice', step=-1))

        if completed_epoch < self.min_epochs_before_stopping:
            return

        if (self._early_stopping_best_ema is None or
                current_ema > self._early_stopping_best_ema + self.early_stopping_min_delta):
            self._early_stopping_best_ema = current_ema
            self._early_stopping_best_epoch = completed_epoch
            self._early_stopping_epochs_without_improvement = 0
            self.print_to_log_file(
                f'Early stopping: meaningful EMA improvement to {current_ema:.4f} '
                f'at epoch {completed_epoch}.')
            return

        self._early_stopping_epochs_without_improvement += 1
        self.print_to_log_file(
            'Early stopping: no meaningful EMA improvement '
            f'({self._early_stopping_epochs_without_improvement}/'
            f'{self.early_stopping_patience}; best {self._early_stopping_best_ema:.4f} '
            f'at epoch {self._early_stopping_best_epoch}).')
        if self._early_stopping_epochs_without_improvement >= self.early_stopping_patience:
            self._should_stop_early = True
            self.print_to_log_file(
                'EARLY STOPPING TRIGGERED: EMA validation Dice has not improved by '
                f'at least {self.early_stopping_min_delta:.4f} for '
                f'{self.early_stopping_patience} epochs. The best checkpoint is retained.')

    def run_training(self):
        """nnU-Net v2.8.1 training loop with a checked early-stop exit."""
        self.on_train_start()

        for epoch in range(self.current_epoch, self.num_epochs):
            self.on_epoch_start()
            self.on_train_epoch_start()
            train_outputs = []
            for batch_id in range(self.num_iterations_per_epoch):
                train_outputs.append(self.train_step(next(self.dataloader_train)))
            self.on_train_epoch_end(train_outputs)
            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = []
                for batch_id in range(self.num_val_iterations_per_epoch):
                    val_outputs.append(self.validation_step(next(self.dataloader_val)))
                self.on_validation_epoch_end(val_outputs)

            self.on_epoch_end()
            if self._should_stop_early:
                break

        self.on_train_end()
