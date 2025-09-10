# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from fairseq import utils
from fairseq.logging import metrics
from fairseq.criterions import FairseqCriterion, register_criterion
from fairseq.dataclass import FairseqDataclass
from omegaconf import II
import numpy as np
from wsy import hparam as hp

@dataclass
class CrossEntropyCriterionConfig(FairseqDataclass):
    sentence_avg: bool = II("optimization.sentence_avg")


@register_criterion("cross_entropy", dataclass=CrossEntropyCriterionConfig)
class CrossEntropyCriterion(FairseqCriterion):
    def __init__(self, task, sentence_avg):
        super().__init__(task)
        self.sentence_avg = sentence_avg

    def forward(self, model, sample, reduce=True):
        """Compute the loss for the given sample.

        Returns a tuple with three elements:
        1) the loss
        2) the sample size, which is used as the denominator for the gradient
        3) logging outputs to display while training
        """
        net_output = model(**sample["net_input"])

        print(f"net_output {net_output.shape}")
        # print(f"haha {net_output['encoder_out'].shape}")
        loss, _ = self.compute_loss(model, net_output, sample, reduce=reduce)
        sample_size = (
            sample["target"].size(0) if self.sentence_avg else sample["ntokens"]
        )
        logging_output = {
            "loss": loss.data,
            "ntokens": sample["ntokens"],
            "nsentences": sample["target"].size(0),
            "sample_size": sample_size,
        }
        return loss, sample_size, logging_output

    def compute_loss(self, model, net_output, sample, reduce=True):
        print(f"net_output is {net_output.shape}")
        lprobs = model.get_normalized_probs(net_output, log_probs=True)
        # print(f"aaa lprobs is {lprobs.shape}")
        # lprobs = lprobs.view(-1, lprobs.size(-1))
        # lprobs = lprobs.mean(dim=0)
        # print(f"lprobs is {lprobs.shape}, haha is {lprobs}")
        predict_index = torch.argmax(lprobs, dim=-1)
        print(f"predict_index is {predict_index}")
        target = model.get_targets(sample, net_output).view(-1).long()
        target = target.to(lprobs.device)
        print(f"target is {target.shape}")
        # print(f"model is {model}, target is {target}")
        print(f"target is aa {target}")
        if hp.prototype:
            output_path = "/root/lanyun-tmp/PB-DSR/wsy/prototype_classification_result.txt"
            with open(output_path, "a") as f:
                np.savetxt(f, target.cpu().detach().numpy(), fmt="%.6f")
        with open("/root/lanyun-tmp/PB-DSR/wsy/classification_result.txt", "a") as f:
            f.write(f"Target is {target}, predict is {predict_index}\n")
        weight = torch.ones(lprobs.size(-1)).to(lprobs.device)
        print(f" self.padding_idx is {self.padding_idx}")
        # weight[10] = 0.04
        loss = F.nll_loss(
            lprobs,
            target,
            weight=weight,
            ignore_index=self.padding_idx,
            reduction="sum" if reduce else "none",
        )
        return loss, loss

    @staticmethod
    def reduce_metrics(logging_outputs) -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        ntokens = sum(log.get("ntokens", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)

        # we divide by log(2) to convert the loss from base e to base 2
        metrics.log_scalar(
            "loss", loss_sum / sample_size / math.log(2), sample_size, round=3
        )
        if sample_size != ntokens:
            metrics.log_scalar(
                "nll_loss", loss_sum / ntokens / math.log(2), ntokens, round=3
            )
            metrics.log_derived(
                "ppl", lambda meters: utils.get_perplexity(meters["nll_loss"].avg)
            )
        else:
            metrics.log_derived(
                "ppl", lambda meters: utils.get_perplexity(meters["loss"].avg)
            )

    @staticmethod
    def logging_outputs_can_be_summed() -> bool:
        """
        Whether the logging outputs returned by `forward` can be summed
        across workers prior to calling `reduce_metrics`. Setting this
        to True will improves distributed training speed.
        """
        return True
