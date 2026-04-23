import torch
import torch.utils.data as data
from typing import Tuple, Optional


class SyntheticMLPDataset(data.Dataset):
    """
    用于 MLP 的合成数据集。
    
    生成随机输入向量和对应分类标签，模拟特征分类任务。
    """
    def __init__(
        self,
        num_samples: int = 10000,
        input_dim: int = 768,
        num_classes: int = 10,
        seed: int = 42
    ):
        super().__init__()
        self.num_samples = num_samples
        self.input_dim = input_dim
        self.num_classes = num_classes
        
        generator = torch.Generator().manual_seed(seed)
        
        self.inputs = torch.randn(num_samples, input_dim, generator=generator)
        self.labels = torch.randint(0, num_classes, (num_samples,), generator=generator)
        
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[idx], self.labels[idx]


class SyntheticTransformerDataset(data.Dataset):
    """
    用于 Transformer 的合成数据集。
    
    生成随机 token ID 序列和对应分类标签，模拟文本分类任务。
    """
    def __init__(
        self,
        num_samples: int = 10000,
        seq_len: int = 128,
        vocab_size: int = 10000,
        num_classes: int = 10,
        seed: int = 42
    ):
        super().__init__()
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        
        generator = torch.Generator().manual_seed(seed)
        
        self.input_ids = torch.randint(
            low=1,
            high=vocab_size,
            size=(num_samples, seq_len),
            generator=generator
        )
        
        self.attention_mask = torch.ones(num_samples, seq_len, dtype=torch.long)
        
        self.labels = torch.randint(0, num_classes, (num_samples,), generator=generator)
        
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.input_ids[idx], self.attention_mask[idx], self.labels[idx]


def get_dataloader(
    model_type: str = "mlp",
    batch_size: int = 32,
    num_samples: int = 10000,
    num_workers: int = 0,
    shuffle: bool = True,
    seed: int = 42,
    **kwargs
) -> data.DataLoader:
    """
    工厂函数：根据模型类型获取数据加载器。
    
    Args:
        model_type: "mlp" 或 "transformer"
        batch_size: 批次大小
        num_samples: 样本数量
        num_workers: DataLoader  worker 数量
        shuffle: 是否打乱数据
        seed: 随机种子
        **kwargs: 传递给数据集构造函数的额外参数
    """
    if model_type.lower() == "mlp":
        dataset = SyntheticMLPDataset(
            num_samples=num_samples,
            seed=seed,
            **kwargs
        )
    elif model_type.lower() == "transformer":
        dataset = SyntheticTransformerDataset(
            num_samples=num_samples,
            seed=seed,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}. Choose 'mlp' or 'transformer'.")
    
    dataloader = data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True
    )
    
    return dataloader
