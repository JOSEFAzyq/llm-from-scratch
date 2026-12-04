import time
import torch
import os
import torch.nn as nn
import config

from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.dataset import GPTDataset
from src.models.gpt import GPT

def train(model:nn.Module,train_loader:DataLoader,optimizer,val_batches,total_steps,checkpoint_path,loss_fn,vocab_size,batch_size,block_size,model_version,num_heads,num_layers,d_model,hidden_dim,learning_rate,device,use_bf16,ffn_type):
    # 正式训练
    start_epoch = 0
    global_step = 0

    # 加载checkpoint
    if os.path.exists(checkpoint_path):
        print("发现checkpoint,正在恢复训练...")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        start_epoch = checkpoint["epoch"]
        global_step = checkpoint["global_step"]
        print(f"恢复成功,Epoch: {start_epoch}")
        print(f"恢复成功,Global Step: {global_step}")
    else:
        print("未发现 Checkpoint,从头开始训练")

    print("模型参数量:", sum(p.numel() for p in model.parameters()))
    epoch = start_epoch

    while global_step < total_steps:
        epoch += 1
        model.train()
        total_loss = 0.0

        actual_steps = 0

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        train_start = time.perf_counter()

        for step, (x, y) in enumerate(train_loader):
            x = x.to(device)
            y = y.to(device)

            # 清空梯度
            optimizer.zero_grad()

            # 前向传播
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                logits = model(x)

                loss = loss_fn(logits.reshape(-1, vocab_size), y.reshape(-1))

            # 反向传播
            loss.backward()

            # 更新参数
            optimizer.step()

            # 记录训练信息
            total_loss += loss.item()
            global_step += 1
            actual_steps += 1

            if (step + 1) % 100 == 0:
                print(
                    f"Epoch: {epoch}, "
                    f"Step: {step + 1}, "
                    f"Global Step: {global_step}, "
                    f"Loss: {loss.item():.4f}"
                )
            # 达到总训练目标就停止
            if global_step >= total_steps:
                break
        # 等待 GPU 完成计算，保证计时准确
        if device.type == "cuda":
            torch.cuda.synchronize()

        train_elapsed = time.perf_counter() - train_start

        # 当前 Epoch 实际处理的 Token 数
        tokens_processed = actual_steps * batch_size * block_size

        tokens_per_sec = tokens_processed / train_elapsed
        avg_step_ms = train_elapsed / actual_steps * 1000

        if device.type == "cuda":
            peak_memory = torch.cuda.max_memory_allocated(device) / (1024**3)
        else:
            peak_memory = 0.0

        avg_loss = total_loss / actual_steps

        val_loss = evaluate(
            model=model,
            val_batches=val_batches,
            loss_fn=loss_fn,
            vocab_size=vocab_size,
            device=device,
            use_bf16=use_bf16,
        )
        print(
            f"Epoch: {epoch}, "
            f"Training Loss: {avg_loss:.4f}, "
            f"Validation Loss: {val_loss:.4f}"
        )

        print(
            f"Training Time: {train_elapsed:.2f}s, "
            f"Avg Step: {avg_step_ms:.2f}ms, "
            f"Tokens/s: {tokens_per_sec:.0f}, "
            f"Peak Memory: {peak_memory:.2f}GB"
        )

        checkpoint = {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "config": {
                "precision": "bf16" if use_bf16 else "fp32",
                "model_version": model_version,
                "ffn_type": ffn_type,
                "vocab_size": vocab_size,
                "block_size": block_size,
                "d_model": d_model,
                "hidden_dim": hidden_dim,
                "num_heads": num_heads,
                "num_layers": num_layers,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
            },
        }
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint 已保存，Global Step: {global_step}")

    print("Training finished!")

def evaluate(model: nn.Module, val_batches, loss_fn, vocab_size, device, use_bf16):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for x, y in val_batches:
            x = x.to(device)
            y = y.to(device)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                logits = model(x)
                loss = loss_fn(logits.reshape(-1, vocab_size), y.reshape(-1))
            total_loss += loss.item()
    avg_loss = total_loss / len(val_batches)
    return avg_loss
