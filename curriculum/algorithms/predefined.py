import torch
import pandas as pd
from torch.utils.data import Subset, DataLoader
from .base import BaseTrainer, BaseCL


class PredefinedCurriculum(BaseCL):
    def __init__(
        self,
        schedule_type='linear',
        num_steps=10,
        epochs_per_step=3,
        train_csv_path=None,
        num_workers=4,
    ):
        """
        schedule_type: 'step', 'linear', 'root'
        num_steps: (fraction = i / num_steps)
        epochs_per_step: for step
        train_csv_path: pre-split training CSV containing 'difficulty'
        num_workers: DataLoader workers used during curriculum training
        """
        super(PredefinedCurriculum, self).__init__()
        self.schedule_type = schedule_type
        self.num_steps = num_steps
        self.epochs_per_step = epochs_per_step
        self.train_csv_path = train_csv_path
        self.num_workers = num_workers
        self.epoch = 0

    def model_prepare(self, net, device, epochs, criterion, optimizer, lr_scheduler):
        self.net = net
        self.device = device
        self.criterion = criterion
        self.total_epochs = epochs

    def data_prepare(self, loader):
        self.dataloader = loader
        self.dataset = loader.dataset
        self.data_size = len(self.dataset)
        self.batch_size = loader.batch_size

        # Fast path for pre-split CSVs:
        # read only the difficulty column instead of calling Dataset.__getitem__()
        # for every sample.
        if self.train_csv_path is not None:
            df = pd.read_csv(self.train_csv_path, usecols=['difficulty'])

            if len(df) != self.data_size:
                raise ValueError(
                    f"train CSV rows ({len(df)}) != training dataset size "
                    f"({self.data_size})"
                )

            difficulties = df['difficulty'].to_numpy()
            self.sorted_indices = difficulties.argsort(kind='stable').tolist()

            print(
                f"Fast difficulty sort from CSV: "
                f"{len(self.sorted_indices)} samples"
            )
        else:
            # Original fallback behavior.
            self.sorted_indices = sorted(
                range(len(self.dataset)),
                key=lambda idx: self.dataset[idx][2]
            )

    def data_curriculum(self, loader):
        self.epoch += 1
        fraction = self._get_fraction(self.epoch)
        num_selected = max(
            1,
            int(fraction * len(self.sorted_indices))
        )

        selected_indices = self.sorted_indices[:num_selected]
        subset = Subset(self.dataset, selected_indices)

        return DataLoader(
            subset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def loss_curriculum(self, criterion, outputs, labels, indices):
        loss = criterion(outputs, labels)
        if loss.dim() > 0:
            loss = loss.mean()
        return loss

    def _get_fraction(self, epoch):
        min_fraction = 0.5

        if self.schedule_type == 'step':
            step_index = min(
                epoch // self.epochs_per_step,
                self.num_steps - 1
            )
            progress = (step_index + 1) / self.num_steps
        elif self.schedule_type == 'linear':
            progress = min(epoch / self.total_epochs, 1.0)
        elif self.schedule_type == 'root':
            progress = min(
                (epoch / self.total_epochs) ** 0.5,
                1.0
            )
        else:
            raise NotImplementedError(
                f"Unknown schedule_type: {self.schedule_type}"
            )

        scaled_progress = (
            min_fraction
            + (1.0 - min_fraction) * progress
        )
        return scaled_progress


class PredefinedTrainer(BaseTrainer):
    def __init__(
        self,
        data_name,
        net_name,
        device_name,
        num_epochs,
        random_seed,
        batch_size,
        learning_rate,
        use_huggingface,
        schedule_type='linear',
        num_steps=50,
        epochs_per_step=3,
        data_csv=None,
        train_frac=1.0,
        sample_seed=None,
        subset_indices_path=None,
        train_csv_path=None,
        val_csv_path=None,
        test_csv_path=None,
    ):

        cl = PredefinedCurriculum(
            schedule_type=schedule_type,
            num_steps=num_steps,
            epochs_per_step=epochs_per_step,
            train_csv_path=train_csv_path,
            num_workers=4,
        )

        super(PredefinedTrainer, self).__init__(
            data_name=data_name,
            net_name=net_name,
            device_name=device_name,
            num_epochs=num_epochs,
            random_seed=random_seed,
            batch_size=batch_size,
            learning_rate=learning_rate,
            use_huggingface=use_huggingface,
            cl=cl,
            data_csv=data_csv,
            train_frac=train_frac,
            sample_seed=sample_seed,
            subset_indices_path=subset_indices_path,
            train_csv_path=train_csv_path,
            val_csv_path=val_csv_path,
            test_csv_path=test_csv_path,
        )
