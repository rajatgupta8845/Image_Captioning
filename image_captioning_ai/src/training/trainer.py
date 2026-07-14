"""Model-family-aware training step + `Trainer` loop.

Every architecture in `src/models` needs a slightly different forward/loss
recipe (teacher-forced LSTM cross-entropy vs. HF causal-LM loss vs. BLIP's
three-way multitask loss), so `compute_loss` is the single place that
dispatches on `config.model.name` and returns a uniform
`{"total": Tensor, ...component losses...}` dict. `Trainer` itself only
knows about that uniform dict, mixed precision, gradient clipping, the
scheduler, checkpointing, and early stopping -- it does not know what a
Q-Former is.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from src.embeddings.vocab import PAD_IDX
from src.losses.attention_regularization import AttentionRegularizationLoss
from src.losses.caption_loss import CaptionCrossEntropyLoss
from src.losses.contrastive_loss import ImageTextContrastiveLoss
from src.losses.image_text_matching_loss import ImageTextMatchingLoss
from src.training.checkpointing import BestMetricTracker, save_checkpoint
from src.training.scheduler import build_scheduler, step_scheduler
from src.utils.common import AverageMeter, EarlyStopping, count_parameters, get_device
from src.utils.logger import ExperimentLogger


def build_criteria(config) -> Dict[str, nn.Module]:
    """Instantiate every loss module a given model family might need. Unused
    entries are simply never called in `compute_loss`."""
    label_smoothing = config.loss.get("label_smoothing", 0.0)
    return {
        "caption_ce": CaptionCrossEntropyLoss(pad_idx=PAD_IDX, label_smoothing=label_smoothing),
        "attention_reg": AttentionRegularizationLoss(lambda_weight=config.loss.get("attention_lambda", 1.0)),
        "contrastive": ImageTextContrastiveLoss(temperature=config.loss.get("contrastive_temperature", 0.07)),
        "itm": ImageTextMatchingLoss(),
    }


def compute_loss(model, batch: dict, config, criteria: Dict[str, nn.Module], device: torch.device) -> Dict[str, torch.Tensor]:
    name = config.model.name
    images = batch["image"].to(device)

    if name == "cnn_lstm":
        caption_ids = batch["caption_ids"].to(device)
        logits = model(images, caption_ids)
        loss = criteria["caption_ce"](logits, caption_ids[:, 1:])
        return {"total": loss, "caption_ce": loss.detach()}

    if name == "attention_lstm":
        caption_ids = batch["caption_ids"].to(device)
        logits, alphas = model(images, caption_ids)
        ce_loss = criteria["caption_ce"](logits, caption_ids[:, 1:])
        total = ce_loss
        components = {"caption_ce": ce_loss.detach()}
        if config.loss.get("attention_regularization", False):
            att_loss = criteria["attention_reg"](alphas)
            total = total + att_loss
            components["attention_reg"] = att_loss.detach()
        components["total"] = total
        return components

    if name == "transformer_captioner":
        caption_ids = batch["caption_ids"].to(device)
        logits = model(images, caption_ids)
        loss = criteria["caption_ce"](logits, caption_ids[:, 1:])
        return {"total": loss, "caption_ce": loss.detach()}

    if name == "vit_gpt2":
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = input_ids.masked_fill(attention_mask == 0, -100)
        loss, _ = model(pixel_values=images, labels=labels, attention_mask=attention_mask)
        return {"total": loss, "lm": loss.detach()}

    if name == "clip_gpt2":
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        lm_loss, _, image_embeds = model(pixel_values=images, input_ids=input_ids, attention_mask=attention_mask)
        total = lm_loss
        components = {"lm": lm_loss.detach()}
        if config.loss.get("use_contrastive_alignment", False):
            text_embeds = model.encode_text_clip(batch["caption_text"])
            contrastive_loss = criteria["contrastive"](image_embeds, text_embeds)
            weight = config.loss.get("contrastive_weight", 0.5)
            total = total + weight * contrastive_loss
            components["contrastive"] = contrastive_loss.detach()
        components["total"] = total
        return components

    if name in ("blip", "blip2"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        if name == "blip":
            lm_loss, _ = model.forward_lm(images, input_ids, attention_mask)
        else:
            lm_loss, _, _ = model(images, input_ids, attention_mask)

        image_embeds, text_embeds, itm_logits, itm_labels = model.compute_itc_itm(images, input_ids, attention_mask)
        itc_loss = criteria["contrastive"](image_embeds, text_embeds)
        itm_loss = criteria["itm"](itm_logits, itm_labels)

        lm_weight = config.loss.get("lm_weight", 1.0)
        itc_weight = config.loss.get("itc_weight", 1.0)
        itm_weight = config.loss.get("itm_weight", 1.0)
        total = lm_weight * lm_loss + itc_weight * itc_loss + itm_weight * itm_loss
        return {
            "total": total,
            "lm": lm_loss.detach(),
            "itc": itc_loss.detach(),
            "itm": itm_loss.detach(),
        }

    raise ValueError(f"No loss recipe registered for model '{name}'")


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        config,
        train_loader,
        val_loss_loader,
        val_eval_loader=None,
        vocab=None,
        tokenizer=None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.config = config
        self.device = device or get_device()
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loss_loader = val_loss_loader
        self.val_eval_loader = val_eval_loader
        self.vocab = vocab
        self.tokenizer = tokenizer

        self.criteria = build_criteria(config)
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=config.training.learning_rate,
            weight_decay=config.training.get("weight_decay", 0.0),
        )
        self.scheduler, self.scheduler_interval = build_scheduler(
            self.optimizer, config.training.get("scheduler"), steps_per_epoch=len(train_loader), num_epochs=config.training.num_epochs
        )

        self.mixed_precision = config.training.get("mixed_precision", False) and self.device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.mixed_precision)
        self.grad_clip_norm = config.training.get("grad_clip_norm", None)

        self.logger = ExperimentLogger(config.logging.log_dir, config.experiment_name)
        self.best_tracker = BestMetricTracker(config.checkpoint.save_best_metric)
        self.early_stopping = EarlyStopping(
            patience=config.training.get("early_stopping_patience", 10),
            mode="max" if self.best_tracker.higher_is_better else "min",
        )

        self.logger.console.info(
            f"Model '{config.model.name}' | trainable params: {count_parameters(self.model):,} | device: {self.device}"
        )

    def train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        loss_meter = AverageMeter("train_loss")

        for step, batch in enumerate(self.train_loader):
            self.optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=self.mixed_precision):
                losses = compute_loss(self.model, batch, self.config, self.criteria, self.device)
                total_loss = losses["total"]

            self.scaler.scale(total_loss).backward()

            if self.grad_clip_norm:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.scheduler_interval == "step":
                step_scheduler(self.scheduler, self.scheduler_interval)

            loss_meter.update(total_loss.item(), n=batch["image"].size(0))

        return loss_meter.avg

    def fit(self) -> None:
        from src.training.validate import run_validation

        num_epochs = self.config.training.num_epochs
        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_one_epoch(epoch)

            val_results = run_validation(
                self.model, self.config, self.val_loss_loader, self.val_eval_loader,
                self.criteria, vocab=self.vocab, tokenizer=self.tokenizer, device=self.device,
            )

            metrics = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_results["val_loss"]}
            metrics.update({k: v for k, v in val_results.items() if k not in ("val_loss", "samples") and v is not None})
            self.logger.log_metrics(metrics, step=epoch)

            if val_results.get("samples"):
                self.logger.log_samples(val_results["samples"], epoch)

            monitored_value = metrics.get(self.config.checkpoint.save_best_metric, val_results["val_loss"])
            is_best = self.best_tracker.update(monitored_value)

            if self.scheduler_interval == "epoch":
                step_scheduler(self.scheduler, self.scheduler_interval)
            elif self.scheduler_interval == "epoch_metric":
                step_scheduler(self.scheduler, self.scheduler_interval, metric_value=val_results["val_loss"])

            save_checkpoint(
                checkpoint_dir=self.config.checkpoint.dir,
                epoch=epoch,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                metric_value=monitored_value,
                metric_name=self.config.checkpoint.save_best_metric,
                config=self.config,
                is_best=is_best,
                extra={"vocab_size": len(self.vocab) if self.vocab is not None else None},
            )

            should_stop = self.early_stopping.step(monitored_value)
            if self.early_stopping.should_stop:
                self.logger.console.info(f"Early stopping triggered at epoch {epoch}")
                break

        self.logger.close()
