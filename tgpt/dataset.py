import torch
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass


@dataclass(frozen=True)
class SelfSupervisedTargets:
    time_gap: torch.Tensor
    amount: torch.Tensor
    merchant: torch.Tensor
    mcc: torch.Tensor


@dataclass(frozen=True)
class rawTransaction:
    feature_tokens: torch.Tensor
    metadata_tokens: torch.Tensor
    targets: SelfSupervisedTargets


class ToyDataset(Dataset):
    def __init__(
        self,
        num_samples,
        seq_len,
        num_feature_tokens,
        num_metadata_tokens,
        feature_dim,
        metadata_dim,
        num_feature_numeric,
        num_feature_categorical,
        feature_cat_vocab_size,
        num_metadata_numeric,
        num_metadata_categorical,
        num_metadata_entity,
        metadata_cat_vocab_size,
        entity_vocab_size,
    ):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.num_feature_tokens = num_feature_tokens
        self.num_metadata_tokens = num_metadata_tokens
        self.feature_dim = feature_dim
        self.metadata_dim = metadata_dim
        self.num_feature_numeric = num_feature_numeric
        self.num_feature_categorical = num_feature_categorical
        self.num_metadata_numeric = num_metadata_numeric
        self.num_metadata_categorical = num_metadata_categorical
        self.num_metadata_entity = num_metadata_entity
        self.metadata_cat_vocab_size = metadata_cat_vocab_size
        self.entity_vocab_size = entity_vocab_size
        self.feature_cat_vocab_size = feature_cat_vocab_size

        if num_feature_numeric + num_feature_categorical != num_feature_tokens:
            raise ValueError("Feature token counts must add up.")
        if (
            num_metadata_numeric + num_metadata_categorical + num_metadata_entity
            != num_metadata_tokens
        ):
            raise ValueError("Metadata token counts must add up.")

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        feature_numeric = torch.randn(self.seq_len, self.num_feature_numeric)
        feature_cat_ids = torch.randint(
            0, self.feature_cat_vocab_size, (self.seq_len, self.num_feature_categorical)
        )
        # feature_values = torch.cat([
        #     feature_numeric,
        #     feature_cat_ids.float(),
        # ], dim=1)
        # feature_tokens = torch.zeros(
        #     self.seq_len, self.num_feature_tokens, self.feature_dim
        # )
        # feature_tokens[..., 0] = feature_values

        metadata_numeric = torch.randn(self.seq_len, self.num_metadata_numeric)
        metadata_cat_ids = torch.randint(
            0,
            self.metadata_cat_vocab_size,
            (self.seq_len, self.num_metadata_categorical),
        )
        metadata_entity_ids = torch.randint(
            0, self.entity_vocab_size, (self.seq_len, self.num_metadata_entity)
        )

        targets = SelfSupervisedTargets(
            time_gap=torch.randint(1, 300, (1,), dtype=torch.float32).squeeze(0),
            amount=torch.randint(1, 5000, (1,), dtype=torch.float32).squeeze(0),
            merchant=torch.randint(0, 500, (1,), dtype=torch.long).squeeze(0),
            mcc=torch.randint(0, 50, (1,), dtype=torch.long).squeeze(0),
        )
        return rawTransaction(
            feature_tokens=(feature_cat_ids, feature_numeric),
            metadata_tokens=(metadata_cat_ids, metadata_numeric, metadata_entity_ids),
            targets=targets,
        )


import torch
from torch.utils.data import DataLoader


def collate_raw_transactions(batch):
    """
    batch: List[rawTransaction]
    Returns a dict of batched tensors (easy to feed into a model).
    """
    # feature_tokens = (feature_cat_ids, feature_numeric)
    feat_cat = torch.stack([b.feature_tokens[0] for b in batch], dim=0)  # (B, S, F_cat)
    feat_num = torch.stack([b.feature_tokens[1] for b in batch], dim=0)  # (B, S, F_num)

    # metadata_tokens = (metadata_cat_ids, metadata_numeric, metadata_entity_ids)
    meta_cat = torch.stack(
        [b.metadata_tokens[0] for b in batch], dim=0
    )  # (B, S, M_cat)
    meta_num = torch.stack(
        [b.metadata_tokens[1] for b in batch], dim=0
    )  # (B, S, M_num)
    meta_ent = torch.stack(
        [b.metadata_tokens[2] for b in batch], dim=0
    )  # (B, S, M_ent)

    # targets = SelfSupervisedTargets(...)
    time_gap = torch.stack([b.targets.time_gap for b in batch], dim=0)  # (B,)
    amount = torch.stack([b.targets.amount for b in batch], dim=0)  # (B,)
    merchant = torch.stack([b.targets.merchant for b in batch], dim=0)  # (B,)
    mcc = torch.stack([b.targets.mcc for b in batch], dim=0)  # (B,)

    return {
        "feature_cat_ids": feat_cat,
        "feature_numeric": feat_num,
        "metadata_cat_ids": meta_cat,
        "metadata_numeric": meta_num,
        "metadata_entity_ids": meta_ent,
        "targets": {
            "time_gap": time_gap,
            "amount": amount,
            "merchant": merchant,
            "mcc": mcc,
        },
    }


# # Example: build dataset + dataloader
# dataset = ToyDataset(
#     num_samples=1000,
#     seq_len=32,
#     num_feature_tokens=10,
#     num_metadata_tokens=12,
#     feature_dim=16,
#     metadata_dim=16,
#     num_feature_numeric=4,
#     num_feature_categorical=6,
#     feature_cat_vocab_size=100,
#     num_metadata_numeric=5,
#     num_metadata_categorical=5,
#     num_metadata_entity=2,
#     metadata_cat_vocab_size=200,
#     entity_vocab_size=500,
# )
