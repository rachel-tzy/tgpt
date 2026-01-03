from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn

import mmh3


@dataclass(frozen=True)
class TGPT3DFMTConfig:
    max_seq_len: int
    num_feature_tokens: int
    num_metadata_tokens: int
    feature_dim: int
    metadata_dim: int
    temporal_dim: int
    v_feature_tokens: int
    v_transaction_tokens: int
    feature_vocab_size: Optional[int] = None
    metadata_vocab_size: Optional[int] = None
    feature_num_tokens: Optional[int] = None
    feature_cat_tokens: Optional[int] = None
    metadata_num_tokens: Optional[int] = None
    metadata_cat_tokens: Optional[int] = None
    entity_vocab_size: Optional[int] = None
    entity_tokens: Optional[int] = None
    entity_hash_size: Optional[int] = None
    entity_hashes: int = 2
    temporal_layers: int = 4
    metadata_layers: int = 2
    feature_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    vtl_hidden_dim: Optional[int] = None
    head_dim: Optional[int] = None
    use_positional_embedding: bool = True


class VirtualTokenLayer(nn.Module):
    def __init__(
        self,
        in_tokens: int,
        in_dim: int,
        out_tokens: int,
        out_dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_tokens = in_tokens
        self.out_tokens = out_tokens
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.linear_token_mix = nn.Parameter(torch.empty(out_tokens, in_tokens))
        self.linear_dim_proj = nn.Linear(in_dim, out_dim, bias=False)

        hidden_dim = hidden_dim or in_dim
        self.nonlinear_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        self.nonlinear_token_mix = nn.Parameter(torch.empty(out_tokens, in_tokens))
        self.dropout = nn.Dropout(dropout)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.linear_token_mix)
        nn.init.xavier_uniform_(self.nonlinear_token_mix)
        nn.init.xavier_uniform_(self.linear_dim_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] != self.in_tokens:
            raise ValueError(f"Expected {self.in_tokens} tokens, got {x.shape[-2]}.")

        linear = torch.einsum("oi,bid->bod", self.linear_token_mix, x)
        linear = self.linear_dim_proj(linear)

        nonlinear = self.nonlinear_mlp(x)
        nonlinear = torch.einsum("oi,bid->bod", self.nonlinear_token_mix, nonlinear)

        return self.dropout(linear + nonlinear)


class FeatureEmbedding(nn.Module):
    def __init__(
        self,
        cat_embedding: Optional["CategoricalFeatureEmbedding"],
        num_embedding: Optional["NumericalFeatureEmbedding"],
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.cat_embedding = cat_embedding
        self.num_embedding = num_embedding
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        categorical_ids: Optional[torch.Tensor] = None,
        numerical_values: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        embeddings = []
        if self.cat_embedding is not None:
            if categorical_ids is None:
                raise ValueError("categorical_ids required for categorical features.")
            embeddings.append(self.cat_embedding(categorical_ids))
        if self.num_embedding is not None:
            if numerical_values is None:
                raise ValueError("numerical_values required for numerical features.")
            embeddings.append(self.num_embedding(numerical_values))
        if not embeddings:
            raise ValueError("No feature embeddings configured.")
        if len(embeddings) == 1:
            return self.dropout(embeddings[0])
        return self.dropout(torch.cat(embeddings, dim=-2))


class CategoricalFeatureEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(token_ids)


class NumericalFeatureEmbedding(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: Optional[int] = None) -> None:
        super().__init__()
        hidden_dim = hidden_dim or embed_dim
        self.proj = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = torch.log1p(values)
        return self.proj(values.unsqueeze(-1))


class MetadataEmbedding(nn.Module):
    def __init__(
        self,
        cat_embedding: Optional["CategoricalMetadataEmbedding"],
        num_embedding: Optional["NumericalMetadataEmbedding"],
        entity_embedding: Optional["EntityEmbedding"],
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.cat_embedding = cat_embedding
        self.num_embedding = num_embedding
        self.entity_embedding = entity_embedding
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        categorical_ids: Optional[torch.Tensor] = None,
        numerical_values: Optional[torch.Tensor] = None,
        entity_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        embeddings = []
        if self.cat_embedding is not None:
            if categorical_ids is None:
                raise ValueError("categorical_ids required for categorical metadata.")
            embeddings.append(self.cat_embedding(categorical_ids))
        if self.num_embedding is not None:
            if numerical_values is None:
                raise ValueError("numerical_values required for numerical metadata.")
            embeddings.append(self.num_embedding(numerical_values))
        if self.entity_embedding is not None:
            if entity_ids is None:
                raise ValueError("entity_ids required for entity metadata.")
            embeddings.append(self.entity_embedding(entity_ids))

        if not embeddings:
            raise ValueError("No metadata embeddings configured.")
        if len(embeddings) == 1:
            return self.dropout(embeddings[0])
        return self.dropout(torch.cat(embeddings, dim=-2))


class CategoricalMetadataEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(token_ids)


class NumericalMetadataEmbedding(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: Optional[int] = None) -> None:
        super().__init__()
        hidden_dim = hidden_dim or embed_dim
        self.proj = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = torch.log1p(values)
        return self.proj(values.unsqueeze(-1))


def _murmurhash3_32(value: int, seed: int) -> int:
    return mmh3.hash(str(value), seed, signed=False)


class CompositionalEmbedding(nn.Module):
    def __init__(
        self, num_entities: int, hash_size: int, dim: int, num_hashes: int
    ) -> None:
        super().__init__()
        self.num_entities = num_entities
        self.hash_size = hash_size
        self.num_hashes = num_hashes
        self.embedding_bag = nn.EmbeddingBag(
            hash_size + 1,
            dim,
            mode="mean",
            padding_idx=0,
        )

        hashed = []
        for seed in range(num_hashes):
            indices = []
            for entity_id in range(num_entities + 1):
                hashed_id = _murmurhash3_32(entity_id, seed)
                mapped = (hashed_id % hash_size) + 1
                indices.append(mapped)
            indices[0] = 0
            hashed.append(indices)
        table = torch.tensor(hashed, dtype=torch.long)
        self.register_buffer("lookup_table", table, persistent=False)

    def forward(self, entity_ids: torch.Tensor) -> torch.Tensor:
        if entity_ids.dtype != torch.long:
            entity_ids = entity_ids.long()
        entity_ids = torch.where(
            entity_ids <= self.num_entities, entity_ids, torch.zeros_like(entity_ids)
        )
        hashed = self.lookup_table[:, entity_ids]
        hashed = hashed.movedim(0, -1)
        flat = hashed.reshape(-1, self.num_hashes)
        embedded = self.embedding_bag(flat)
        return embedded.view(*entity_ids.shape, -1)


class EntityEmbedding(nn.Module):
    def __init__(
        self, num_entities: int, hash_size: int, dim: int, num_hashes: int
    ) -> None:
        super().__init__()
        self.compositional = CompositionalEmbedding(
            num_entities, hash_size, dim, num_hashes
        )

    def forward(self, entity_ids: torch.Tensor) -> torch.Tensor:
        return self.compositional(entity_ids)


class FeatureTransformer(nn.Module):
    def __init__(
        self,
        model_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = self._build_encoder(model_dim, num_layers, num_heads, dropout)

    def _build_encoder(
        self,
        model_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
    ) -> nn.TransformerEncoder:
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        return nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.encoder(tokens)


class MetadataTransformer(nn.Module):
    def __init__(
        self,
        model_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = self._build_encoder(model_dim, num_layers, num_heads, dropout)

    def _build_encoder(
        self,
        model_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
    ) -> nn.TransformerEncoder:
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        return nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.encoder(tokens)


class TemporalTransformer(nn.Module):
    def __init__(
        self,
        model_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = self._build_encoder(model_dim, num_layers, num_heads, dropout)

    def _build_encoder(
        self,
        model_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
    ) -> nn.TransformerEncoder:
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        return nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(tokens, mask=mask)


class TGPT3DFMT(nn.Module):
    def __init__(self, config: TGPT3DFMTConfig) -> None:
        super().__init__()
        self.config = config

        if config.temporal_dim % config.num_heads != 0:
            raise ValueError("temporal_dim must be divisible by num_heads.")

        self.feature_embedding = None
        if config.feature_vocab_size is not None or config.feature_num_tokens:
            num_cat = config.feature_cat_tokens or 0
            num_num = config.feature_num_tokens or 0
            if num_cat + num_num != config.num_feature_tokens:
                raise ValueError("Feature token counts must add up.")
            cat_embedding = None
            if num_cat:
                if config.feature_vocab_size is None:
                    raise ValueError(
                        "feature_vocab_size required for categorical features."
                    )
                cat_embedding = CategoricalFeatureEmbedding(
                    config.feature_vocab_size, config.feature_dim
                )
            num_embedding = None
            if num_num:
                num_embedding = NumericalFeatureEmbedding(
                    config.feature_dim, hidden_dim=config.vtl_hidden_dim
                )
            self.feature_embedding = FeatureEmbedding(
                cat_embedding,
                num_embedding,
                config.dropout,
            )
        self.metadata_embedding = None
        if (
            config.metadata_vocab_size is not None
            or config.metadata_num_tokens
            or config.entity_tokens
        ):
            num_cat = config.metadata_cat_tokens or 0
            num_num = config.metadata_num_tokens or 0
            num_entity = config.entity_tokens or 0
            if num_cat + num_num + num_entity != config.num_metadata_tokens:
                raise ValueError("Metadata token counts must add up.")

            cat_embedding = None
            if num_cat:
                if config.metadata_vocab_size is None:
                    raise ValueError(
                        "metadata_vocab_size required for categorical metadata."
                    )
                cat_embedding = CategoricalMetadataEmbedding(
                    config.metadata_vocab_size, config.metadata_dim
                )
            num_embedding = None
            if num_num:
                num_embedding = NumericalMetadataEmbedding(
                    config.metadata_dim, hidden_dim=config.vtl_hidden_dim
                )
            entity_embedding = None
            if num_entity:
                if config.entity_vocab_size is None or config.entity_hash_size is None:
                    raise ValueError("entity_vocab_size and entity_hash_size required.")
                entity_embedding = EntityEmbedding(
                    config.entity_vocab_size,
                    config.entity_hash_size,
                    config.metadata_dim,
                    config.entity_hashes,
                )
            self.metadata_embedding = MetadataEmbedding(
                cat_embedding,
                num_embedding,
                entity_embedding,
                config.dropout,
            )

        self.feature_transformer = FeatureTransformer(
            config.feature_dim,
            config.feature_layers,
            config.num_heads,
            config.dropout,
        )
        self.feature_vtl = VirtualTokenLayer(
            in_tokens=config.num_feature_tokens,
            in_dim=config.feature_dim,
            out_tokens=config.v_feature_tokens,
            out_dim=config.metadata_dim,
            hidden_dim=config.vtl_hidden_dim,
            dropout=config.dropout,
        )

        self.metadata_transformer = MetadataTransformer(
            config.metadata_dim,
            config.metadata_layers,
            config.num_heads,
            config.dropout,
        )
        self.transaction_vtl = VirtualTokenLayer(
            in_tokens=config.num_metadata_tokens + config.v_feature_tokens,
            in_dim=config.metadata_dim,
            out_tokens=config.v_transaction_tokens,
            out_dim=config.temporal_dim,
            hidden_dim=config.vtl_hidden_dim,
            dropout=config.dropout,
        )

        self.temporal_transformer = TemporalTransformer(
            config.temporal_dim,
            config.temporal_layers,
            config.num_heads,
            config.dropout,
        )

        self.pos_embedding = None
        if config.use_positional_embedding:
            max_tokens = config.max_seq_len * config.v_transaction_tokens
            self.pos_embedding = nn.Embedding(max_tokens, config.temporal_dim)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        return mask.masked_fill(mask == 1, float("-inf"))

    def forward(self, batch) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            feature_tokens: (batch, seq_len, num_feature_tokens, feature_dim)
                or (batch, seq_len, num_feature_tokens) if embedding is enabled.
            metadata_tokens: (batch, seq_len, num_metadata_tokens, metadata_dim)
                or (batch, seq_len, num_metadata_tokens) if embedding is enabled.
        Returns:
            temporal_out: (batch, seq_len * v_transaction_tokens, temporal_dim)
            transaction_tokens: (batch, seq_len, v_transaction_tokens, temporal_dim)
        """

        if self.feature_embedding is not None:
            feature_tokens = self.feature_embedding(
                batch["feature_cat_ids"], batch["feature_numeric"]
            )
        else:
            feature_tokens = None
        print("feature_tokens: ", feature_tokens.shape)

        if self.metadata_embedding is not None:
            metadata_tokens = self.metadata_embedding(
                batch["metadata_cat_ids"],
                batch["metadata_numeric"],
                batch["metadata_entity_ids"],
            )
        else:
            metadata_tokens = None

        print("metadata_tokens: ", metadata_tokens.shape)

        batch, seq_len, num_features, feat_dim = feature_tokens.shape
        batch_m, seq_len_m, num_meta, meta_dim = metadata_tokens.shape
        if batch != batch_m or seq_len != seq_len_m:
            raise ValueError("Feature and metadata sequences must align.")
        if num_features != self.config.num_feature_tokens:
            raise ValueError("Unexpected number of feature tokens.")
        if num_meta != self.config.num_metadata_tokens:
            raise ValueError("Unexpected number of metadata tokens.")
        if feat_dim != self.config.feature_dim:
            raise ValueError("Unexpected feature_dim.")
        if meta_dim != self.config.metadata_dim:
            raise ValueError("Unexpected metadata_dim.")
        if seq_len > self.config.max_seq_len:
            raise ValueError("Sequence length exceeds max_seq_len.")

        feat_flat = feature_tokens.reshape(-1, num_features, feat_dim)
        print("feat_flat: ", feat_flat.shape)
        feat_encoded = self.feature_transformer(feat_flat)
        print("feat_encoded: ", feat_encoded.shape)
        feat_virtual = self.feature_vtl(feat_encoded)
        print("feat_virtual: ", feat_virtual.shape)
        feat_virtual = feat_virtual.view(batch, seq_len, -1, self.config.metadata_dim)
        print("feat_virtual: ", feat_virtual.shape)

        meta_flat = metadata_tokens.reshape(-1, num_meta, meta_dim)
        print("meta_flat: ", meta_flat.shape)
        meta_input = torch.cat(
            [
                meta_flat,
                feat_virtual.reshape(-1, self.config.v_feature_tokens, meta_dim),
            ],
            dim=1,
        )
        print("meta_input: ", meta_input.shape)
        meta_encoded = self.metadata_transformer(meta_input)
        print("meta_encoded: ", meta_encoded.shape)
        trans_virtual = self.transaction_vtl(meta_encoded)
        print("trans_virtual: ", trans_virtual.shape)
        trans_virtual = trans_virtual.view(
            batch, seq_len, self.config.v_transaction_tokens, self.config.temporal_dim
        )
        print("trans_virtual: ", trans_virtual.shape)

        temporal_tokens = trans_virtual.reshape(
            batch, seq_len * self.config.v_transaction_tokens, self.config.temporal_dim
        )

        if self.pos_embedding is not None:
            positions = torch.arange(
                temporal_tokens.shape[1], device=temporal_tokens.device
            ).unsqueeze(0)
            temporal_tokens = temporal_tokens + self.pos_embedding(positions)
        print("temporal_tokens: ", temporal_tokens.shape)

        mask = self._causal_mask(temporal_tokens.shape[1], temporal_tokens.device)
        temporal_out = self.temporal_transformer(temporal_tokens, mask=mask)
        print("temporal_out: ", temporal_out.shape)

        return temporal_out, trans_virtual

    def select_last_k(self, temporal_out: torch.Tensor, k: int) -> torch.Tensor:
        if k < 1 or k > self.config.v_transaction_tokens:
            raise ValueError("k must be within the virtual transaction token count.")
        batch = temporal_out.shape[0]
        seq_len = temporal_out.shape[1] // self.config.v_transaction_tokens
        reshaped = temporal_out.view(
            batch, seq_len, self.config.v_transaction_tokens, self.config.temporal_dim
        )
        return reshaped[:, -1, -k:, :]
