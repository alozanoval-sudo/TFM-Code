"""Run the existing nnU-Net trainer with a shorter checkpoint interval.

This changes only the interval for saving checkpoint_latest.pth; the trainer,
network, data, optimizer, validation and early-stopping policy are unchanged.
"""
from nnunetv2.training.nnUNetTrainer.variants.nnUNetTrainerEarlyStopping import nnUNetTrainerEarlyStopping

_original_on_train_start = nnUNetTrainerEarlyStopping.on_train_start


def _on_train_start_with_frequent_checkpoints(self):
    self.save_every = 5
    print('Periodic checkpoint interval: 5 epochs', flush=True)
    return _original_on_train_start(self)


nnUNetTrainerEarlyStopping.on_train_start = _on_train_start_with_frequent_checkpoints

if __name__ == '__main__':
    from nnunetv2.run.run_training import run_training_entry
    run_training_entry()
