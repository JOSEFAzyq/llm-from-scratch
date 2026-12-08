
"""generate module."""

import torch
import config
from pathlib import Path
from datetime import datetime
from transformers import AutoTokenizer

from src.models.gpt import GPT


# ============================================================
# 固定评估 Prompt
# ============================================================

EVAL_PROMPTS = [
    # ① 语言能力
    "春天来了，森林里的小动物们开始",
    "小明发现桌子上有一个奇怪的盒子，盒子里面",

    # ② 故事生成
    "从前，有一只不喜欢游泳的小鸭子。",
    "小兔子和小狐狸决定一起去寻找传说中的宝藏。",

    # ③ 上下文连贯性
    "小狗叫豆豆，它最喜欢主人送给它的红色球。一天，豆豆发现球不见了",
    "小明和小红约好一起去公园。可是出门的时候，小明发现天气变了",

    # ④ 知识与事实复现
    "太阳每天从东方升起，到了晚上",
    "小鸟有翅膀，可以在天空中飞翔，而鱼儿",

    # ⑤ 长文本能力
    "从前有一个住在森林边的小男孩，他每天都会",
    "有一只小狐狸，它一直想交到一个真正的朋友",
]


# ============================================================
# 自回归生成
# ============================================================

def generate(
    model,
    tokenizer,
    prompt: str,
    device,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    seed: int = 42,
):
    if temperature <= 0:
        raise ValueError("temperature 必须大于 0")

    input_ids = tokenizer.encode(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(device)

    output_ids = input_ids.clone()

    model.eval()

    # 每次生成使用独立随机数生成器
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    with torch.inference_mode():
        for _ in range(max_new_tokens):

            context = output_ids[
                :, -model.position_encoding.num_embeddings:
                ]

            logits = model(context)

            next_token_logits = logits[:, -1, :]

            next_token_logits = next_token_logits / temperature

            probs = torch.softmax(next_token_logits, dim=-1)

            next_token = torch.multinomial(
                probs,
                num_samples=1,
                generator=generator,
            )

            output_ids = torch.cat(
                [output_ids, next_token],
                dim=1,
            )

            if (
                tokenizer.eos_token_id is not None
                and next_token.item() == tokenizer.eos_token_id
            ):
                break

    result = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True,
    )

    return result


# ============================================================
# 批量评估
# ============================================================

def evaluate_prompts(
    model,
    tokenizer,
    device,
    prompts,
    max_new_tokens=200,
    temperature=0.8,
    base_seed=42,
):
    results = []

    total = len(prompts)

    for index, prompt in enumerate(prompts):

        print(f"\n[{index + 1}/{total}] 正在生成...")

        result = generate(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=base_seed + index,
        )

        results.append({
            "index": index + 1,
            "prompt": prompt,
            "result": result,
        })

        print(result)

    return results


# ============================================================
# 保存评估报告
# ============================================================

def save_results(results, model_version):

    output_dir = Path("./evaluation_results")
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_path = output_dir / (
        f"{model_version}_{timestamp}.txt"
    )

    with open(output_path, "w", encoding="utf-8") as f:

        f.write(f"Model: {model_version}\n")
        f.write(f"Evaluation Time: {timestamp}\n")
        f.write(f"Total Prompts: {len(results)}\n")

        f.write("=" * 60 + "\n")

        for item in results:

            f.write(f"\nPrompt {item['index']}\n")

            f.write("-" * 60 + "\n")

            f.write(f"输入:\n{item['prompt']}\n\n")

            f.write(f"生成结果:\n{item['result']}\n")

            f.write("\n" + "=" * 60 + "\n")

    print(f"\n评估结果已保存: {output_path}")


# ============================================================
# 主程序
# ============================================================

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    checkpoint = torch.load(
        config.CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    checkpoint_config = checkpoint["config"]

    tokenizer = AutoTokenizer.from_pretrained(
        config.TOKENIZER_PATH,
        trust_remote_code=True,
    )

    print(f"Config: {checkpoint_config}")

    ffn_type = checkpoint_config.get("ffn_type", "relu")

    model = GPT(
        vocab_size=checkpoint_config["vocab_size"],
        d_model=checkpoint_config["d_model"],
        hidden_dim=checkpoint_config["hidden_dim"],
        num_heads=checkpoint_config["num_heads"],
        num_layers=checkpoint_config["num_layers"],
        max_seq_len=checkpoint_config["block_size"],
        ffn_type=ffn_type,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    model_version = checkpoint_config["model_version"]

    print(
        f"\n模型加载成功"
        f"\n训练步数: {checkpoint['global_step']}"
        f"\n模型版本: {model_version}"
    )

    # 评估参数
    max_new_tokens = 200
    temperature = 0.7

    print("\n========== 开始批量评估 ==========")

    results = evaluate_prompts(
        model=model,
        tokenizer=tokenizer,
        device=device,
        prompts=EVAL_PROMPTS,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        base_seed=42,
    )

    save_results(
        results=results,
        model_version=model_version,
    )

    print("\n========== 评估完成 ==========")


if __name__ == "__main__":
    main()
