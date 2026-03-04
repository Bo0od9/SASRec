import torch
from torch import nn

from src.utils.tensor_utils import create_masked_tensor, get_last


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

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embedding_dim,
            nhead=num_heads,
            dropout=dropout_rate,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer, num_layers=num_transformer_layers, enable_nested_tensor=False
        )

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        lengths = inputs["lengths"]  # (batch_size,)
        item_ids = inputs["item_id"]  # (total,)
        positions = inputs["positions"]  # (total,)

        embeddings = self.item_embeddings(item_ids)
        position_embeddings = self.position_embeddings(positions)
        embeddings = embeddings + position_embeddings  # (batch_size, seq_len, embedding_dim)

        embeddings, mask = create_masked_tensor(
            data=embeddings, lengths=lengths
        )  # (batch_size, seq_len, embedding_dim), (batch_size, seq_len)

        causal_mask = torch.triu(
            torch.ones((embeddings.shape[1], embeddings.shape[1]), device=embeddings.device, dtype=torch.bool),
            diagonal=1,
        )
        encoder_output = self.transformer_encoder(embeddings, mask=causal_mask, src_key_padding_mask=~mask)
        encoder_output = encoder_output[mask]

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
