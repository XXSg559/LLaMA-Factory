# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer_seq2seq.py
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

import json
import os
from types import MethodType
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import torch
from transformers import Seq2SeqTrainer
from typing_extensions import override

from ...extras import logging
from ...extras.constants import IGNORE_INDEX
from ...extras.packages import is_transformers_version_greater_than
from ..callbacks import SaveProcessorCallback
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler

import torch
import torch.nn.functional as F
from transformers.trainer import _is_peft_model


if TYPE_CHECKING:
    from torch.utils.data import Dataset
    from transformers import PreTrainedTokenizer, ProcessorMixin
    from transformers.trainer import PredictionOutput

    from ...hparams import FinetuningArguments


logger = logging.get_logger(__name__)


class CustomSeq2SeqTrainer(Seq2SeqTrainer):
    r"""Inherits Seq2SeqTrainer to compute generative metrics such as BLEU and ROUGE."""

    def __init__(
        self,
        finetuning_args: "FinetuningArguments",
        processor: Optional["ProcessorMixin"],
        ref_model=None,
        gen_kwargs: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        if is_transformers_version_greater_than("4.46"):
            kwargs["processing_class"] = kwargs.pop("tokenizer")
        else:
            self.processing_class: PreTrainedTokenizer = kwargs.get("tokenizer")

        super().__init__(**kwargs)
        if processor is not None:
            # avoid wrong loss under gradient accumulation
            # https://github.com/huggingface/transformers/pull/36044#issuecomment-2746657112
            self.model_accepts_loss_kwargs = False

        self.finetuning_args = finetuning_args
        if gen_kwargs is not None:
            # https://github.com/huggingface/transformers/blob/v4.45.0/src/transformers/trainer_seq2seq.py#L287
            self._gen_kwargs = gen_kwargs

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

        # Token-level weighting: prepare ref_model (online mode)
        # sum_over_time=True: sample-level weight (avg ρ over tokens, then exp) — iw_sft default
        # sum_over_time=False: token-level weight (exp(ρ) per token) — per-token reweighting
        self.sum_over_time = False
        self.ref_model = ref_model
        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                if not (
                    getattr(ref_model, "is_loaded_in_8bit", False)
                    or getattr(ref_model, "is_loaded_in_4bit", False)
                ):
                    self.ref_model = self._prepare_deepspeed(self.ref_model)
            else:
                self.ref_model = self.accelerator.prepare_model(
                    self.ref_model, evaluation_mode=True
                )
                self.ref_model.eval()

    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self, *args, **kwargs) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)

        return super()._get_train_sampler(*args, **kwargs)
    
    
    def _prepare_deepspeed(self, model):
        import deepspeed
        from copy import deepcopy

        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        config_kwargs = deepcopy(deepspeed_plugin.deepspeed_config)
        if model is not None and hasattr(model, "config"):
            hidden_size = (
                max(model.config.hidden_sizes)
                if getattr(model.config, "hidden_sizes", None)
                else getattr(model.config, "hidden_size", None)
            )
            if hidden_size is not None and config_kwargs["zero_optimization"]["stage"] == 3:
                config_kwargs.update(
                    {
                        "zero_optimization.reduce_bucket_size": hidden_size * hidden_size,
                        "zero_optimization.stage3_param_persistence_threshold": 10 * hidden_size,
                        "zero_optimization.stage3_prefetch_bucket_size": 0.9 * hidden_size * hidden_size,
                    }
                )
        if config_kwargs["zero_optimization"]["stage"] != 3:
            config_kwargs["zero_optimization"]["stage"] = 0
        model, *_ = deepspeed.initialize(model=model, config=config_kwargs)
        model.eval()
        return model

    @torch.no_grad()
    def _compute_token_weight(self, inputs, outputs, labels, ref_log_probs_cached=None):
        """
        Compute importance weights from ref model.
        Supports online (self.ref_model) and offline (ref_log_probs_cached) modes.

        sum_over_time=True  (sample-level): avg rho over tokens -> exp -> clamp  → [bsz]
        sum_over_time=False (token-level):  exp(rho) per token  -> clamp          → [bsz, seq_len-1]
        """
        shift_labels = labels[:, 1:].clone()
        padding_mask = shift_labels.eq(-100)
        shift_labels[padding_mask] = 0

        # ---- ref_log_probs ----
        if ref_log_probs_cached is not None:
            ref_lp = ref_log_probs_cached[:, 1:]  # [bsz, seq_len-1]
        elif self.ref_model is not None:
            ref_outputs = self.ref_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
            )
            ref_logits = ref_outputs.logits if hasattr(ref_outputs, "logits") else ref_outputs[0]
            ref_logits = ref_logits[:, :-1, :].float()
            ref_log_probs_full = F.log_softmax(ref_logits, dim=-1)
            ref_lp = ref_log_probs_full.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
            del ref_logits, ref_log_probs_full, ref_outputs
        else:
            return None

        # ---- student log probs (from existing forward, no extra compute) ----
        student_logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        student_logits = student_logits[:, :-1, :].float()
        student_log_probs = F.log_softmax(student_logits, dim=-1)
        student_lp = student_log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)

        # ---- rho = log pi_theta - log pi_ref ----
        rho = student_lp - ref_lp  # [bsz, seq_len-1]

        if self.sum_over_time:
            # Sample-level: average ρ over valid tokens, then exp → one weight per sample
            rho[padding_mask] = 0.0
            num_valid = (~padding_mask).sum(dim=-1).clamp(min=1)
            avg_rho = rho.sum(dim=-1) / num_valid       # [bsz]
            w = torch.exp(avg_rho)
            w = torch.clamp(w, 0.2, 1.8)                # [bsz]
        else:
            # Token-level: exp(ρ) per token → one weight per token
            w = torch.exp(rho)
            w = torch.clamp(w, 0.2, 1.8)                # [bsz, seq_len-1]
            w[padding_mask] = 1.0                        # neutral weight for padding

        return w

    @override
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, *args, **kwargs):

        # inputs_for_first_call = inputs.copy()
        # original_labels = inputs.get("labels")
        # res_1 = super().compute_loss(model, inputs_for_first_call,return_outputs,num_items_in_batch, *args, **kwargs)
        # inputs["labels"] = original_labels

        def custom_weighted_loss(
            outputs,
            labels,
            num_items_in_batch: Optional[torch.Tensor] = None,
            ignore_index: int = -100,
            shift_labels: Optional[torch.Tensor] = None,
            **kwargs,
        ):
            weight = kwargs.get("weight", None)
            # mask = kwargs.get("attention_mask", None)
            # logger.info_rank0(f"Weight: {weight}, Mask: {mask}, Labels: {labels}")
            # logger.info_rank0(f"Weight_shape: {weight.shape}, Mask_shape: {mask.shape}, Labels_shape: {labels.shape}")
            logits = outputs["logits"] if isinstance(outputs, dict) else outputs[0]
            logits = logits.float()

            vocab_size = logits.shape[-1]
            bsz = logits.shape[0]

            if shift_labels is None:
                # Shift so that tokens < n predict n
                labels = F.pad(labels, (0, 1), value=ignore_index)
                shift_labels = labels[..., 1:].contiguous()

            # Flatten the tokens
            logits = logits.view(-1, vocab_size)
            shift_labels = shift_labels.view(-1)



            reduction = "none" if num_items_in_batch is not None else "mean"
            loss = F.cross_entropy(logits, shift_labels, ignore_index=ignore_index, reduction=reduction)
            if reduction == "none":
                if torch.is_tensor(num_items_in_batch):
                    num_items_in_batch = num_items_in_batch.to(loss.device)
                # num_valid_tokens = (shift_labels != ignore_index).sum()
                # logger.info_rank0(f"weight: {weight}, num_items_in_batch: {num_items_in_batch},num_valid_tokens: {num_valid_tokens}")
                if weight is not None:
                    loss = loss.view(bsz, -1)
                    if weight.dim() == 1:
                        weight = weight.unsqueeze(1)
                    # test_weight = torch.ones_like(weight)
                    # loss = loss * test_weight
                    loss = loss * weight
                    loss = loss.sum()
                    loss = loss / num_items_in_batch
                else:
                    loss = loss.sum() / num_items_in_batch

            return loss

        self.compute_loss_func = custom_weighted_loss
        if (self.label_smoother is not None or self.compute_loss_func is not None) and "labels" in inputs:
            labels = inputs.pop("labels")
        else:
            labels = None

        # Pop ref_log_probs before model forward (offline mode, avoid passing to model)
        ref_log_probs_cached = inputs.pop("ref_log_probs", None)

        if self.model_accepts_loss_kwargs:
            loss_kwargs = {}
            if num_items_in_batch is not None:
                loss_kwargs["num_items_in_batch"] = num_items_in_batch
            inputs = {**inputs, **loss_kwargs}
        outputs = model(**inputs)

        # Importance weighting: compute W_token and merge into weight
        if labels is not None and num_items_in_batch is not None:
            w_token = self._compute_token_weight(inputs, outputs, labels, ref_log_probs_cached)
            if w_token is not None:
                if w_token.dim() == 2:
                    # Token-level: [bsz, seq_len-1] → pad to [bsz, seq_len] to align with loss
                    w_token = F.pad(w_token, (0, 1), value=1.0)
                    if "weight" in inputs:
                        # sample weight [bsz] → [bsz, 1], broadcast multiply
                        sample_w = inputs["weight"]
                        if sample_w.dim() == 1:
                            sample_w = sample_w.unsqueeze(1)
                        inputs["weight"] = sample_w * w_token   # [bsz, seq_len]
                    else:
                        inputs["weight"] = w_token
                else:
                    # Sample-level: [bsz]
                    if "weight" in inputs:
                        inputs["weight"] = inputs["weight"] * w_token
                    else:
                        inputs["weight"] = w_token

        # Save past state if it exists
        # TODO: this needs to be fixed and made cleaner later.
        if self.args.past_index >= 0:
            self._past = outputs[self.args.past_index]

        if labels is not None:
            unwrapped_model = self.accelerator.unwrap_model(model)
            if _is_peft_model(unwrapped_model):
                model_name = unwrapped_model.base_model.model._get_name()
            else:
                model_name = unwrapped_model._get_name()
            # User-defined compute_loss function
            if self.compute_loss_func is not None:
                loss = self.compute_loss_func(outputs, labels, **inputs)
            elif model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
                loss = self.label_smoother(outputs, labels, shift_labels=True)
            else:
                loss = self.label_smoother(outputs, labels)
        else:
            if isinstance(outputs, dict) and "loss" not in outputs:
                raise ValueError(
                    "The model did not return a loss from the inputs, only the following keys: "
                    f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
                )
            # We don't use .loss here since the model may return tuples instead of ModelOutput.
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]

        if (
                self.args.average_tokens_across_devices
                and (self.model_accepts_loss_kwargs or self.compute_loss_func)
                and num_items_in_batch is not None
        ):
            loss *= self.accelerator.num_processes

        res_2 = loss
        # self.compute_loss_func = None
        # logger.info_rank0(f"Loss_1: {res_1}, Loss_2: {res_2}")
        # logger.info_rank0(f"Loss: {res_2}")
        return res_2

        
    

            
    @override
    def prediction_step(
        self,
        model: "torch.nn.Module",
        inputs: dict[str, Union["torch.Tensor", Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[list[str]] = None,
        **gen_kwargs,
    ) -> tuple[Optional[float], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        r"""Remove the prompt part in the generated tokens.

        Subclass and override to inject custom behavior.
        """
        if self.args.predict_with_generate:  # do not pass labels to model when generate
            labels = inputs.pop("labels", None)
        else:
            labels = inputs.get("labels")

        # Remove ref_log_probs to avoid passing to model during evaluation
        inputs.pop("ref_log_probs", None)

        loss, generated_tokens, _ = super().prediction_step(
            model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs
        )
        if generated_tokens is not None and self.args.predict_with_generate:
            generated_tokens[:, : inputs["input_ids"].size(-1)] = self.processing_class.pad_token_id
            generated_tokens = generated_tokens.contiguous()

        return loss, generated_tokens, labels

    def save_predictions(
        self, dataset: "Dataset", predict_results: "PredictionOutput", skip_special_tokens: bool = True
    ) -> None:
        r"""Save model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info_rank0(f"Saving prediction results to {output_prediction_file}")

        labels = np.where(
            predict_results.label_ids != IGNORE_INDEX, predict_results.label_ids, self.processing_class.pad_token_id
        )
        preds = np.where(
            predict_results.predictions != IGNORE_INDEX,
            predict_results.predictions,
            self.processing_class.pad_token_id,
        )

        for i in range(len(preds)):
            pad_len = np.nonzero(preds[i] != self.processing_class.pad_token_id)[0]
            if len(pad_len):  # move pad token to last
                preds[i] = np.concatenate((preds[i][pad_len[0] :], preds[i][: pad_len[0]]), axis=-1)

        decoded_inputs = self.processing_class.batch_decode(dataset["input_ids"], skip_special_tokens=False)
        decoded_preds = self.processing_class.batch_decode(preds, skip_special_tokens=skip_special_tokens)
        decoded_labels = self.processing_class.batch_decode(labels, skip_special_tokens=skip_special_tokens)

        with open(output_prediction_file, "w", encoding="utf-8") as f:
            for text, pred, label in zip(decoded_inputs, decoded_preds, decoded_labels):
                f.write(json.dumps({"prompt": text, "predict": pred, "label": label}, ensure_ascii=False) + "\n")
