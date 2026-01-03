from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from tgpt.model import TGPT3DFMT
from tgpt.dataset import collate_raw_transactions, rawTransaction, SelfSupervisedTargets


class SelfSupervisedHeads(nn.Module):
    def __init__(
        self,
        temporal_dim: int,
        merchant_vocab_size: int,
        mcc_vocab_size: int,
        hidden_dim: int = 256,
        weight_tied_merchant: Optional[nn.Embedding] = None,
    ) -> None:
        super().__init__()
        self.time_gap_head = nn.Sequential(
            nn.Linear(temporal_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.amount_head = nn.Sequential(
            nn.Linear(temporal_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.mcc_head = nn.Linear(temporal_dim, mcc_vocab_size)
        self.merchant_head = None
        if weight_tied_merchant is None:
            self.merchant_head = nn.Linear(temporal_dim, merchant_vocab_size)
        else:
            self.merchant_embedding = weight_tied_merchant

    def forward(self, last_k: torch.Tensor) -> Dict[str, torch.Tensor]:
        pooled = last_k.mean(dim=1)
        outputs = {
            "time_gap": self.time_gap_head(pooled).squeeze(-1),
            "amount": self.amount_head(pooled).squeeze(-1),
            "mcc": self.mcc_head(pooled),
        }
        if self.merchant_head is not None:
            outputs["merchant"] = self.merchant_head(pooled)
        else:
            outputs["merchant"] = pooled @ self.merchant_embedding.weight.t()
        return outputs


class SelfSupervisedTrainer:
    def __init__(
        self,
        model: TGPT3DFMT,
        heads: SelfSupervisedHeads,
        k: int = 1,
        eps: float = 1e-6,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.heads = heads
        self.k = k
        self.eps = eps
        self.device = device or torch.device("cpu")

        self.model.to(self.device)
        self.heads.to(self.device)

        self.mse = nn.MSELoss()
        self.ce = nn.CrossEntropyLoss()

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: SelfSupervisedTargets,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        time_gap_loss = self.mse(
            outputs["time_gap"],
            torch.log(targets.time_gap + self.eps),
        )
        amount_loss = self.mse(
            outputs["amount"],
            torch.log(targets.amount + self.eps),
        )
        merchant_loss = self.ce(outputs["merchant"], targets.merchant)
        mcc_loss = self.ce(outputs["mcc"], targets.mcc)
        total = time_gap_loss + amount_loss + merchant_loss + mcc_loss
        return total, {
            "time_gap": time_gap_loss.detach(),
            "amount": amount_loss.detach(),
            "merchant": merchant_loss.detach(),
            "mcc": mcc_loss.detach(),
        }

    def train_epoch(
        self,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        self.model.train()
        self.heads.train()
        totals = {
            "loss": 0.0,
            "time_gap": 0.0,
            "amount": 0.0,
            "merchant": 0.0,
            "mcc": 0.0,
        }
        count = 0
        for batch in dataloader:
            # if isinstance(batch, dict):
            #     batch = rawTransaction(**batch)

            optimizer.zero_grad(set_to_none=True)
            # feature = batch.feature_tokens.to(self.device)
            # metadata = batch.metadata_tokens.to(self.device)
            # targets = SelfSupervisedTargets(
            #     time_gap=batch.targets.time_gap.to(self.device),
            #     amount=batch.targets.amount.to(self.device),
            #     merchant=batch.targets.merchant.to(self.device),
            #     mcc=batch.targets.mcc.to(self.device),
            # )

            temporal_out, _ = self.model(batch)
            last_k = self.model.select_last_k(temporal_out, self.k)
            outputs = self.heads(last_k)
            for key in outputs:
                print(f"outputs {key}: ", outputs[key].shape)
            loss, parts = self.compute_loss(outputs, SelfSupervisedTargets(**batch["targets"]))
            loss.backward()
            optimizer.step()

            totals["loss"] += loss.item()
            for key in parts:
                totals[key] += parts[key].item()
            count += 1

        return {key: value / max(count, 1) for key, value in totals.items()}


def build_dataloader(
    dataset,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,  # set >0 if you want multiprocessing
        pin_memory=True,  # good if training on GPU
        collate_fn=collate_raw_transactions,
    )
