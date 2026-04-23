import time
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Optional, List
from dataclasses import dataclass

try:
    from torch.cuda.amp import autocast, GradScaler
    HAS_AMP = True
except ImportError:
    HAS_AMP = False


@dataclass
class TrainingMetrics:
    loss: float
    step_time: float
    memory_allocated: float
    memory_reserved: float
    accuracy: float = 0.0


def _cuda_synchronize(device: torch.device):
    """仅在 CUDA 设备上同步。"""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _get_memory_stats(device: torch.device) -> tuple:
    """获取显存统计，CPU 时返回 0。"""
    if device.type == "cuda":
        allocated = torch.cuda.max_memory_allocated(device) / 1024**3
        reserved = torch.cuda.max_memory_reserved(device) / 1024**3
        return allocated, reserved
    return 0.0, 0.0


def _reset_memory_stats(device: torch.device):
    """重置显存统计，仅 CUDA 有效。"""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()


def _empty_cache(device: torch.device):
    """清空 CUDA 缓存，仅 CUDA 有效。"""
    if device.type == "cuda":
        torch.cuda.empty_cache()


class Trainer:
    """
    训练器，支持 AMP（仅 CUDA）和纯 FP32 两种模式。
    
    关键设计决策：
    - 使用 torch.cuda.amp.autocast 进行自动类型转换（仅 CUDA）
    - 使用 GradScaler 防止 FP16 下溢（仅 CUDA）
    - 梯度缩放/反缩放与优化器 step 的顺序必须正确
    - CPU 模式下自动禁用 AMP，仅走 FP32 路径
    - 显存统计仅在 CUDA 下有效
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
        use_amp: bool = True,
        grad_clip: Optional[float] = None
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.grad_clip = grad_clip
        
        self.is_cuda = device.type == "cuda"
        
        self.use_amp = use_amp and self.is_cuda and HAS_AMP
        
        if self.use_amp:
            self.scaler = GradScaler(enabled=True)
        else:
            self.scaler = None
        
    def _get_autocast_context(self):
        """获取 autocast 上下文，非 CUDA 时返回空上下文。"""
        if self.use_amp:
            return autocast(device_type='cuda', dtype=torch.float16, enabled=True)
        else:
            from contextlib import nullcontext
            return nullcontext()
    
    def train_step_mlp(self, inputs: torch.Tensor, labels: torch.Tensor) -> TrainingMetrics:
        """
        单步训练（MLP 模型）。
        
        关键流程（CUDA + AMP 模式）：
        1. autocast 上下文：前向计算自动使用 FP16（适合的操作）
        2. scaler.scale(loss)：缩放损失，防止梯度下溢
        3. scaler.scale(loss).backward()：反向传播（梯度已缩放）
        4. scaler.unscale_(optimizer)：梯度反缩放（用于梯度裁剪等）
        5. scaler.step(optimizer)：先检查梯度是否有效（无 inf/nan），再更新参数
        6. scaler.update()：更新缩放因子
        
        CPU 或非 AMP 模式：走标准 FP32 流程。
        """
        _cuda_synchronize(self.device)
        start_time = time.perf_counter()
        
        inputs = inputs.to(self.device)
        labels = labels.to(self.device)
        
        self.optimizer.zero_grad(set_to_none=True)
        
        with self._get_autocast_context():
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
        
        if self.use_amp and self.scaler is not None:
            self.scaler.scale(loss).backward()
            
            if self.grad_clip is not None:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            
            if self.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            
            self.optimizer.step()
        
        _cuda_synchronize(self.device)
        step_time = time.perf_counter() - start_time
        
        with torch.no_grad():
            preds = outputs.argmax(dim=1)
            accuracy = (preds == labels).float().mean().item()
        
        memory_allocated, memory_reserved = _get_memory_stats(self.device)
        
        return TrainingMetrics(
            loss=loss.item(),
            step_time=step_time,
            memory_allocated=memory_allocated,
            memory_reserved=memory_reserved,
            accuracy=accuracy
        )
    
    def train_step_transformer(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor, 
        labels: torch.Tensor
    ) -> TrainingMetrics:
        """
        单步训练（Transformer 模型）。
        
        流程与 MLP 相同，仅输入参数不同。
        """
        _cuda_synchronize(self.device)
        start_time = time.perf_counter()
        
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        labels = labels.to(self.device)
        
        self.optimizer.zero_grad(set_to_none=True)
        
        with self._get_autocast_context():
            outputs = self.model(input_ids, attention_mask)
            loss = self.criterion(outputs, labels)
        
        if self.use_amp and self.scaler is not None:
            self.scaler.scale(loss).backward()
            
            if self.grad_clip is not None:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            
            if self.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            
            self.optimizer.step()
        
        _cuda_synchronize(self.device)
        step_time = time.perf_counter() - start_time
        
        with torch.no_grad():
            preds = outputs.argmax(dim=1)
            accuracy = (preds == labels).float().mean().item()
        
        memory_allocated, memory_reserved = _get_memory_stats(self.device)
        
        return TrainingMetrics(
            loss=loss.item(),
            step_time=step_time,
            memory_allocated=memory_allocated,
            memory_reserved=memory_reserved,
            accuracy=accuracy
        )
    
    def train_epoch(
        self,
        dataloader,
        model_type: str = "mlp",
        max_steps: Optional[int] = None,
        log_every: int = 10
    ) -> List[TrainingMetrics]:
        """
        训练一个 epoch（或指定步数）。
        
        Args:
            dataloader: 数据加载器
            model_type: "mlp" 或 "transformer"
            max_steps: 最大步数（None 表示遍历整个 dataloader）
            log_every: 每多少步打印日志
        """
        self.model.train()
        metrics_history = []
        
        for step, batch in enumerate(dataloader):
            if max_steps is not None and step >= max_steps:
                break
            
            if model_type.lower() == "mlp":
                inputs, labels = batch
                metrics = self.train_step_mlp(inputs, labels)
            elif model_type.lower() == "transformer":
                input_ids, attention_mask, labels = batch
                metrics = self.train_step_transformer(input_ids, attention_mask, labels)
            else:
                raise ValueError(f"Unknown model type: {model_type}")
            
            metrics_history.append(metrics)
            
            if (step + 1) % log_every == 0 or step == 0:
                mode = "AMP" if self.use_amp else "FP32"
                if self.is_cuda:
                    mem_str = f"Mem={metrics.memory_allocated:.2f}GB"
                else:
                    mem_str = "Mem=N/A (CPU)"
                print(
                    f"[{mode}] Step {step + 1}: "
                    f"Loss={metrics.loss:.4f}, "
                    f"Acc={metrics.accuracy:.2%}, "
                    f"Time={metrics.step_time:.3f}s, "
                    f"{mem_str}"
                )
        
        return metrics_history
    
    def reset_memory_stats(self):
        """重置显存统计，仅 CUDA 有效。"""
        _reset_memory_stats(self.device)


def run_comparison(
    model_factory,
    optimizer_factory,
    dataloader,
    model_type: str,
    device: torch.device,
    steps: int = 50,
    grad_clip: Optional[float] = None
) -> Optional[Dict]:
    """
    运行 AMP 与非 AMP 的对比实验。
    
    注意：此功能依赖 CUDA。在 CPU 上会直接返回 None 并打印提示。
    """
    is_cuda = device.type == "cuda"
    
    if not is_cuda:
        print("\n" + "="*60)
        print("⚠  对比实验不可用")
        print("="*60)
        print("\n原因：未检测到 CUDA 设备。")
        print("\n对比实验依赖以下 CUDA 特性：")
        print("  - AMP (autocast + GradScaler) 仅 CUDA 支持")
        print("  - 显存统计 (max_memory_allocated) 仅 CUDA 支持")
        print("\n建议：")
        print("  1. 在有 GPU 的环境中重新运行以体验完整功能")
        print("  2. 或使用 --no-amp 在 CPU 上进行纯 FP32 训练")
        print("="*60 + "\n")
        return None
    
    print("\n" + "="*60)
    print("开始对比实验：AMP vs FP32")
    print("="*60)
    
    results = {}
    
    for use_amp in [True, False]:
        mode_name = "AMP (FP16/FP32 Mixed)" if use_amp else "FP32 Only"
        print(f"\n--- {mode_name} ---")
        
        torch.manual_seed(42)
        model = model_factory()
        optimizer = optimizer_factory(model)
        criterion = nn.CrossEntropyLoss()
        
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            grad_clip=grad_clip
        )
        
        trainer.reset_memory_stats()
        
        metrics = trainer.train_epoch(
            dataloader=dataloader,
            model_type=model_type,
            max_steps=steps,
            log_every=10
        )
        
        avg_loss = sum(m.loss for m in metrics) / len(metrics)
        avg_time = sum(m.step_time for m in metrics) / len(metrics)
        max_memory = max(m.memory_allocated for m in metrics)
        
        results[use_amp] = {
            "avg_loss": avg_loss,
            "avg_step_time": avg_time,
            "peak_memory_gb": max_memory,
            "metrics": metrics
        }
        
        print(f"\n{mode_name} 汇总:")
        print(f"  平均 Loss: {avg_loss:.4f}")
        print(f"  平均每步耗时: {avg_time:.3f}s")
        print(f"  峰值显存: {max_memory:.2f}GB")
        
        del model, optimizer, trainer
        _empty_cache(device)
    
    print("\n" + "="*60)
    print("对比结果汇总")
    print("="*60)
    
    amp_result = results[True]
    fp32_result = results[False]
    
    time_speedup = fp32_result["avg_step_time"] / amp_result["avg_step_time"]
    memory_reduction = (1 - amp_result["peak_memory_gb"] / fp32_result["peak_memory_gb"]) * 100
    
    print(f"\n耗时对比:")
    print(f"  FP32: {fp32_result['avg_step_time']:.3f}s/step")
    print(f"  AMP:  {amp_result['avg_step_time']:.3f}s/step")
    print(f"  加速比: {time_speedup:.2f}x")
    
    print(f"\n显存对比:")
    print(f"  FP32: {fp32_result['peak_memory_gb']:.2f}GB")
    print(f"  AMP:  {amp_result['peak_memory_gb']:.2f}GB")
    print(f"  显存节省: {memory_reduction:.1f}%")
    
    return results
