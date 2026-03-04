import torch
from torch import nn

from src.utils.tensor_utils import create_masked_tensor, get_last


class PointWiseFeedForward(nn.Module):
    def __init__(self, hidden_units: int, dropout_rate: float):
        super().__init__()
        self.fc1 = nn.Linear(hidden_units, hidden_units)
        self.dropout1 = nn.Dropout(p=dropout_rate)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_units, hidden_units)
        self.dropout2 = nn.Dropout(p=dropout_rate)

    def forward(self, x):
        x = self.dropout1(self.relu(self.fc1(x)))
        x = self.dropout2(self.fc2(x))
        return x


class SasRecBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout_rate: float):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(d_model, eps=1e-8)
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout_rate, batch_first=True
        )
        self.dropout1 = nn.Dropout(p=dropout_rate)

        self.layer_norm2 = nn.LayerNorm(d_model, eps=1e-8)
        self.ffn = PointWiseFeedForward(d_model, dropout_rate)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.layer_norm1(x)
        x_attn, _ = self.attention(
            query=x,
            key=x,
            value=x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = residual + self.dropout1(x_attn)

        residual = x
        x = self.layer_norm2(x)
        x_ffn = self.ffn(x)
        x = residual + x_ffn

        return x


class SASRecBackbone(nn.Module):
    def __init__(
        self,
        num_items: int,
        embedding_dim: int = 64,
        num_heads: int = 2,
        max_seq_len: int = 512,
        dropout_rate: float = 0.2,
        num_transformer_layers: int = 2,
    ) -> None:
        super().__init__()
        self.num_items = num_items
        self.embedding_dim = embedding_dim

        self.item_embeddings = nn.Embedding(self.num_items, self.embedding_dim)
        self.position_embeddings = nn.Embedding(max_seq_len, self.embedding_dim)
        self.emb_dropout = nn.Dropout(p=dropout_rate)

        self.blocks = nn.ModuleList(
            [SasRecBlock(self.embedding_dim, num_heads, dropout_rate) for _ in range(num_transformer_layers)]
        )

        self.final_layer_norm = nn.LayerNorm(self.embedding_dim, eps=1e-8)

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        lengths = inputs["lengths"]  # (batch_size,)
        item_ids = inputs["item_id"]  # (total,)
        positions = inputs["positions"]  # (total,)

        embeddings = self.item_embeddings(item_ids)
        position_embeddings = self.position_embeddings(positions)
        embeddings = embeddings + position_embeddings  # (total, embedding_dim)
        embeddings = self.emb_dropout(embeddings)

        embeddings, mask = create_masked_tensor(
            data=embeddings, lengths=lengths
        )  # (batch_size, seq_len, embedding_dim), (batch_size, seq_len)

        device = embeddings.device
        seq_len = embeddings.size(1)
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=device, dtype=torch.bool),
            diagonal=1,
        )

        key_padding_mask = ~mask

        for block in self.blocks:
            embeddings = block(embeddings, attn_mask=causal_mask, key_padding_mask=key_padding_mask)

        embeddings = self.final_layer_norm(embeddings)
        encoder_output = embeddings[mask]

        return {"encoder_output": encoder_output}


class SASRecModel(nn.Module):
    def __init__(
        self,
        backbone: SASRecBackbone,
        init_method: str = "trunc_normal",
        initializer_range: float = 0.02,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.init_method = init_method
        self.initializer_range = initializer_range
        self.init_weights()

    @torch.no_grad()
    def init_weights(self) -> None:
        for key, value in self.named_parameters():
            if "weight" in key:
                if "norm" in key:
                    nn.init.ones_(value.data)
                else:
                    if self.init_method == "trunc_normal":
                        nn.init.trunc_normal_(
                            value.data,
                            std=self.initializer_range,
                            a=-2 * self.initializer_range,
                            b=2 * self.initializer_range,
                        )
                    elif self.init_method == "xavier_uniform":
                        if value.data.dim() >= 2:
                            nn.init.xavier_uniform_(value.data)
                        else:
                            nn.init.uniform_(value.data, -self.initializer_range, self.initializer_range)
                    elif self.init_method == "xavier_normal":
                        if value.data.dim() >= 2:
                            nn.init.xavier_normal_(value.data)
                        else:
                            nn.init.normal_(value.data, 0, self.initializer_range)
                    else:
                        raise ValueError(f"Unknown init_method: {self.init_method}")
            else:
                if "bias" in key:
                    nn.init.zeros_(value.data)

    def forward(self, history, labels, **batch):
        backbone_outputs = self.backbone(history)

        if self.training:
            query_embeddings = backbone_outputs["encoder_output"]
            positive_embeddings = self.backbone.item_embeddings(labels["item_id"])

            random_item_ids = torch.randint(
                low=0,
                high=self.backbone.num_items,
                size=(positive_embeddings.shape[0],),
                device=positive_embeddings.device,
            )
            negative_embeddings = self.backbone.item_embeddings(random_item_ids)

            return {
                "query_embeddings": query_embeddings,
                "positive_embeddings": positive_embeddings,
                "negative_embeddings": negative_embeddings,
            }
        else:
            last_embeddings = get_last(backbone_outputs["encoder_output"], history["lengths"])
            last_labels = get_last(labels["item_id"], history["lengths"])

            last_labels_embeddings = self.backbone.item_embeddings(last_labels)
            all_item_embeddings = self.backbone.item_embeddings.weight

            all_scores = last_embeddings @ all_item_embeddings.t()
            positive_score = (last_embeddings * last_labels_embeddings).sum(dim=-1)

            return {
                "all_scores": all_scores,
                "positive_scores": positive_score,
            }

    def __str__(self):
        """
        Model prints with the number of parameters.
        """
        all_parameters = sum([p.numel() for p in self.parameters()])
        trainable_parameters = sum([p.numel() for p in self.parameters() if p.requires_grad])

        result_info = super().__str__()
        result_info = result_info + f"\nAll parameters: {all_parameters}"
        result_info = result_info + f"\nTrainable parameters: {trainable_parameters}"

        return result_info
