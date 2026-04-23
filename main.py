import argparse
import sys
import torch
import torch.nn as nn
import torch.optim as optim

from models import get_model
from data import get_dataloader
from trainer import Trainer, run_comparison


def parse_args():
    parser = argparse.ArgumentParser(
        description="PyTorch 混合精度训练示例",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 基础训练 (默认启用 AMP，无 CUDA 时自动回退到 FP32)
  python main.py
  
  # 对比实验 (仅 CUDA 可用，对比 AMP vs FP32 的显存和耗时)
  python main.py --compare
  
  # 使用 Transformer 模型
  python main.py --model transformer
  
  # 强制纯 FP32 训练
  python main.py --no-amp
        """
    )
    
    parser.add_argument(
        "--model", 
        type=str, 
        default="mlp", 
        choices=["mlp", "transformer"],
        help="模型类型: mlp 或 transformer (默认: mlp)"
    )
    
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=64,
        help="批次大小 (默认: 64)"
    )
    
    parser.add_argument(
        "--steps", 
        type=int, 
        default=100,
        help="训练步数 (默认: 100)"
    )
    
    parser.add_argument(
        "--lr", 
        type=float, 
        default=1e-3,
        help="学习率 (默认: 1e-3)"
    )
    
    parser.add_argument(
        "--no-amp", 
        action="store_true",
        help="禁用 AMP，使用纯 FP32 训练"
    )
    
    parser.add_argument(
        "--compare", 
        action="store_true",
        help="运行对比实验: AMP vs FP32 (仅 CUDA 可用)"
    )
    
    parser.add_argument(
        "--grad-clip", 
        type=float, 
        default=1.0,
        help="梯度裁剪阈值 (默认: 1.0)"
    )
    
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42,
        help="随机种子 (默认: 42)"
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    torch.manual_seed(args.seed)
    
    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    
    if has_cuda:
        torch.cuda.manual_seed_all(args.seed)
    
    print("="*60)
    print("PyTorch 混合精度训练示例")
    print("="*60)
    print(f"设备: {device}")
    print(f"模型: {args.model}")
    print(f"批次大小: {args.batch_size}")
    print(f"训练步数: {args.steps}")
    print(f"学习率: {args.lr}")
    
    if args.compare:
        if not has_cuda:
            print(f"模式: 对比实验 (请求)")
        else:
            print(f"模式: 对比实验 (AMP vs FP32)")
    else:
        if args.no_amp:
            print(f"AMP: 禁用 (纯 FP32)")
        elif has_cuda:
            print(f"AMP: 启用 (FP16/FP32 混合)")
        else:
            print(f"AMP: 不可用 (无 CUDA，自动使用 FP32)")
    print("="*60)
    
    if args.compare and not has_cuda:
        print("\n" + "="*60)
        print("✗ 无法执行对比实验")
        print("="*60)
        print("\n原因：未检测到 CUDA 设备。")
        print("\n对比实验依赖以下 CUDA 专有特性：")
        print("  1. AMP (autocast + GradScaler) - 仅 CUDA 支持")
        print("  2. 显存统计 (max_memory_allocated) - 仅 CUDA 支持")
        print("\n可选项：")
        print("  1. 在有 GPU 的环境中重新运行以体验完整功能")
        print("  2. 移除 --compare 参数，在 CPU 上进行纯 FP32 训练")
        print("="*60 + "\n")
        sys.exit(1)
    
    if not has_cuda:
        print("\nℹ  提示：当前在 CPU 上运行，部分功能受限：")
        print("   - AMP 自动禁用，仅支持 FP32 训练")
        print("   - 显存统计不可用")
        print("   - 对比实验 (--compare) 不可用\n")
    
    dataloader = get_dataloader(
        model_type=args.model,
        batch_size=args.batch_size,
        num_samples=args.batch_size * args.steps * 2,
        seed=args.seed
    )
    
    def model_factory():
        return get_model(model_type=args.model)
    
    def optimizer_factory(model):
        return optim.AdamW(model.parameters(), lr=args.lr)
    
    if args.compare:
        run_comparison(
            model_factory=model_factory,
            optimizer_factory=optimizer_factory,
            dataloader=dataloader,
            model_type=args.model,
            device=device,
            steps=args.steps,
            grad_clip=args.grad_clip
        )
    else:
        model = model_factory()
        optimizer = optimizer_factory(model)
        criterion = nn.CrossEntropyLoss()
        
        use_amp = not args.no_amp and has_cuda
        
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            grad_clip=args.grad_clip
        )
        
        if has_cuda:
            mode_str = "AMP" if use_amp else "FP32"
        else:
            mode_str = "FP32 (CPU)"
        print(f"开始训练... (模式: {mode_str})\n")
        
        metrics = trainer.train_epoch(
            dataloader=dataloader,
            model_type=args.model,
            max_steps=args.steps,
            log_every=10
        )
        
        avg_loss = sum(m.loss for m in metrics) / len(metrics)
        avg_time = sum(m.step_time for m in metrics) / len(metrics)
        max_memory = max(m.memory_allocated for m in metrics)
        
        print("\n" + "="*60)
        print("训练完成汇总")
        print("="*60)
        print(f"平均 Loss: {avg_loss:.4f}")
        print(f"平均每步耗时: {avg_time:.3f}s")
        
        if has_cuda:
            print(f"峰值显存: {max_memory:.2f}GB")
        else:
            print(f"峰值显存: N/A (CPU 模式)")
        
        print(f"初始 Loss: {metrics[0].loss:.4f}")
        print(f"最终 Loss: {metrics[-1].loss:.4f}")
        
        if metrics[-1].loss < metrics[0].loss:
            print(f"\n✓ Loss 下降，训练有效！")
        else:
            print(f"\n⚠ Loss 未明显下降，可能需要调整学习率或增加步数")


if __name__ == "__main__":
    main()
