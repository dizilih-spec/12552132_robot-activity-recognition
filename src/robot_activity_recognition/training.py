"""Training loop with early stopping on validation macro-F1."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from robot_activity_recognition.config import ExperimentConfig
from robot_activity_recognition.constants import NUMBER_OF_CHANNELS, NUMBER_OF_CLASSES
from robot_activity_recognition.data.augmentation import NO_AUGMENTATION
from robot_activity_recognition.data.dataset import SegmentDataset, fit_standardizer
from robot_activity_recognition.data.segments import DatasetSplits, SegmentCollection
from robot_activity_recognition.evaluation import (
    classification_metrics,
    logits_to_class_ids,
    softmax,
)
from robot_activity_recognition.models import build_model, count_parameters


@dataclass
class ExperimentResult:
    config: dict
    best_epoch: int
    validation_metrics: dict
    test_metrics: dict
    history: list[dict] = field(default_factory=list)
    number_of_parameters: int = 0
    training_seconds: float = 0.0

    def summary_row(self) -> dict:
        return {
            "name": self.config["name"],
            "architecture": self.config["architecture"],
            "parameters": self.number_of_parameters,
            "best_epoch": self.best_epoch,
            "validation_macro_f1": round(self.validation_metrics["macro_f1"], 2),
            "validation_accuracy": round(self.validation_metrics["accuracy"], 2),
            "test_macro_f1": round(self.test_metrics["macro_f1"], 2),
            "test_accuracy": round(self.test_metrics["accuracy"], 2),
            "training_seconds": round(self.training_seconds, 1),
        }


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def inverse_square_root_class_weights(labels: np.ndarray) -> torch.Tensor:
    """Full inverse frequency over-corrects tiny classes; the square root is a gentler middle."""
    counts = np.bincount(labels, minlength=NUMBER_OF_CLASSES).astype(np.float64)
    weights = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.0)
    weights *= (counts > 0).sum() / weights.sum()  # mean weight over present classes = 1
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def predict_logits(model: nn.Module, data_loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    return np.concatenate(
        [model(inputs.to(device)).cpu().numpy() for inputs, _ in data_loader], axis=0
    )


def evaluate(
    model: nn.Module, data_loader: DataLoader, labels: np.ndarray, device: torch.device
) -> dict:
    predictions = logits_to_class_ids(predict_logits(model, data_loader, device))
    return classification_metrics(labels, predictions)


def _make_loader(dataset: SegmentDataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    # num_workers=0 on purpose: the data fits in memory, and worker processes would each copy
    # the dataset's random generator and repeat identical augmentations.
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def _train_single_model(
    config: ExperimentConfig,
    splits: DatasetSplits,
    dataset_for,
    model_seed: int,
    torch_device: torch.device,
    verbose: bool,
) -> tuple[nn.Module, list[dict], int]:
    """Train one network with early stopping; return it with its best weights loaded."""
    set_all_seeds(model_seed)
    optimization = config.optimization
    train_loader = _make_loader(
        dataset_for(splits.train, True, model_seed),
        optimization.training_batch_size,
        True,
        model_seed,
    )
    train_evaluation_loader = _make_loader(dataset_for(splits.train, False, 0), 256, False, 0)
    validation_loader = _make_loader(dataset_for(splits.validation, False, 0), 256, False, 0)

    input_channels = config.preprocessing.number_of_input_channels(NUMBER_OF_CHANNELS)
    model = build_model(
        config.architecture, input_channels, NUMBER_OF_CLASSES, **config.model_hyperparameters
    ).to(torch_device)
    class_weights = (
        inverse_square_root_class_weights(splits.train.labels).to(torch_device)
        if optimization.use_class_weights
        else None
    )
    loss_function = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=optimization.label_smoothing
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=optimization.learning_rate, weight_decay=optimization.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=optimization.number_of_epochs
    )

    best_validation_f1, best_epoch, best_state = -1.0, 0, None
    history = []
    for epoch in range(1, optimization.number_of_epochs + 1):
        model.train()
        loss_sum, sample_count = 0.0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(torch_device), labels.to(torch_device)
            optimizer.zero_grad()
            loss = loss_function(model(inputs), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            sample_count += len(labels)
        scheduler.step()

        # Training metrics are measured without augmentation/dropout so that the gap to the
        # validation score is a fair over-/underfitting signal.
        train_metrics = evaluate(model, train_evaluation_loader, splits.train.labels, torch_device)
        validation_metrics = evaluate(
            model, validation_loader, splits.validation.labels, torch_device
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / sample_count,
                "train_macro_f1": train_metrics["macro_f1"],
                "validation_macro_f1": validation_metrics["macro_f1"],
                "validation_accuracy": validation_metrics["accuracy"],
            }
        )
        if validation_metrics["macro_f1"] > best_validation_f1:
            best_validation_f1, best_epoch = validation_metrics["macro_f1"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(
                f"[{config.name} seed {model_seed}] epoch {epoch:3d} "
                f"loss {history[-1]['train_loss']:.3f} "
                f"train F1 {train_metrics['macro_f1']:.1f} "
                f"val F1 {validation_metrics['macro_f1']:.1f}",
                flush=True,
            )
        if epoch - best_epoch >= optimization.early_stopping_patience:
            break
    model.load_state_dict(best_state)
    return model, history, best_epoch


def ensemble_metrics(
    models: list[nn.Module], data_loader: DataLoader, labels: np.ndarray, device: torch.device
) -> dict:
    """Average the class probabilities of all members (soft voting), then evaluate."""
    probabilities = np.mean(
        [softmax(predict_logits(model, data_loader, device)) for model in models], axis=0
    )
    return classification_metrics(labels, logits_to_class_ids(np.log(probabilities + 1e-12)))


def train_experiment(
    config: ExperimentConfig,
    splits: DatasetSplits,
    output_directory: str | None = None,
    device: str | None = None,
    verbose: bool = True,
) -> ExperimentResult:
    """Train ``config.ensemble_size`` networks (different initialisation and augmentation
    seeds) and evaluate their soft-voting ensemble. With ensemble_size = 1 this is a plain
    single-model run. Members only differ in randomness, so the ensemble reduces the
    variance that dominates with ~500 training clips."""
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    standardizer = fit_standardizer(splits.train)

    def dataset_for(collection: SegmentCollection, augment: bool, seed: int) -> SegmentDataset:
        augmentation = config.augmentation if augment else NO_AUGMENTATION
        return SegmentDataset(
            collection, standardizer, config.preprocessing, augmentation, seed=seed
        )

    start_time = time.time()
    members, histories, best_epochs = [], [], []
    for member_index in range(config.ensemble_size):
        model, history, best_epoch = _train_single_model(
            config,
            splits,
            dataset_for,
            model_seed=config.seed * 1000 + member_index,
            torch_device=torch_device,
            verbose=verbose,
        )
        members.append(model)
        histories.append(history)
        best_epochs.append(best_epoch)
    training_seconds = time.time() - start_time

    validation_loader = _make_loader(dataset_for(splits.validation, False, 0), 256, False, 0)
    test_loader = _make_loader(dataset_for(splits.test, False, 0), 256, False, 0)
    result = ExperimentResult(
        config=config.to_dict(),
        best_epoch=int(round(float(np.mean(best_epochs)))),
        validation_metrics=ensemble_metrics(
            members, validation_loader, splits.validation.labels, torch_device
        ),
        test_metrics=ensemble_metrics(members, test_loader, splits.test.labels, torch_device),
        history=histories[0],
        number_of_parameters=sum(count_parameters(model) for model in members),
        training_seconds=training_seconds,
    )
    if output_directory is not None:
        save_experiment(output_directory, members, standardizer.to_dict(), result)
    return result


def save_experiment(
    output_directory: str, members: list[nn.Module], standardizer: dict, result: ExperimentResult
) -> None:
    os.makedirs(output_directory, exist_ok=True)
    torch.save(
        {
            "model_states": [model.state_dict() for model in members],
            "standardizer": standardizer,
            "config": result.config,
        },
        os.path.join(output_directory, "model.pt"),
    )
    with open(os.path.join(output_directory, "result.json"), "w") as file:
        json.dump(result.__dict__, file, indent=2)
