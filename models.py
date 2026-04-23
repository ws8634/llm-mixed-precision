import torch
import torch.nn as nn
import torch.nn.functional as F


class ShallowMLP(nn.Module):
    """
    浅层 MLP 模型，适用于混合精度训练演示。
    
    结构：输入层 -> 隐藏层(带 Dropout) -> 输出层
    隐藏层使用较大维度以体现显存优化效果。
    """
    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 2048,
        output_dim: int = 10,
        dropout: float = 0.1,
        num_layers: int = 3
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        layers = []
        in_dim = input_dim
        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim
        
        self.hidden_layers = nn.Sequential(*layers)
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入张量，形状为 (batch_size, input_dim)
        Returns:
            输出张量，形状为 (batch_size, output_dim)
        """
        x = self.hidden_layers(x)
        x = self.output_layer(x)
        return x


class TinyTransformer(nn.Module):
    """
    小型 Transformer 模型，适用于混合精度训练演示。
    
    使用 nn.TransformerEncoderLayer，便于 AMP 自动识别可半精度计算的操作。
    """
    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        vocab_size: int = 10000,
        max_seq_len: int = 128,
        num_classes: int = 10
    ):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: 输入序列，形状为 (batch_size, seq_len) 的 token IDs
            mask: 可选的 padding mask，形状为 (batch_size, seq_len)
        Returns:
            分类输出，形状为 (batch_size, num_classes)
        """
        x = self.embedding(x)
        x = self.pos_encoder(x)
        
        if mask is not None:
            key_padding_mask = (mask == 0)
        else:
            key_padding_mask = None
            
        x = self.transformer_encoder(x, src_key_padding_mask=key_padding_mask)
        
        x = x.mean(dim=1)
        x = self.classifier(x)
        return x


class PositionalEncoding(nn.Module):
    """
    正弦余弦位置编码。
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 嵌入后的张量，形状为 (batch_size, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


def get_model(model_type: str = "mlp", **kwargs) -> nn.Module:
    """
    工厂函数：根据类型获取模型实例。
    
    Args:
        model_type: "mlp" 或 "transformer"
        **kwargs: 传递给模型构造函数的额外参数
    """
    if model_type.lower() == "mlp":
        return ShallowMLP(**kwargs)
    elif model_type.lower() == "transformer":
        return TinyTransformer(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Choose 'mlp' or 'transformer'.")
