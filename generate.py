"""gernerate module."""
import torch
import config
from transformers import AutoTokenizer

from src.models.gpt import GPT

def generate(
    model,
    tokenizer,
    prompt:str,
    device,
    max_new_tokens:int = 100,
    temperature:float = 0.8,
):
    if temperature <=0:
        raise ValueError("temperature必须大于0")

    # 中文编码成token ID
    input_ids = tokenizer.encode(
        prompt,
        return_tensors = "pt",
        add_special_tokens=False
    ).to(device) #[B,T]
    print("输入 Shape:", input_ids.shape)
    # 保存完整输入
    output_ids = input_ids.clone()
    # 自回归生成
    model.eval()
    # print(model.position_encoding.num_embeddings,tokenizer.eos_token_id)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            context = output_ids[:, -model.position_encoding.num_embeddings:] #[B,]
            # 前向传播
            logits = model(context)# [1,l,V]
            # 取最后一个位置预测结果
            next_token_logits = logits[:,-1,:]

            # temperature 调整概率分布
            next_token_logits = next_token_logits / temperature

            # 转换为概率
            probs = torch.softmax(next_token_logits,dim=-1)

            # 根据概率选择下一个token
            next_token = torch.multinomial(
                probs,
                num_samples=1
            )

            # 拼接到原有序列
            output_ids = torch.cat(
                [output_ids,next_token],
                dim = 1
            )

            if(
                tokenizer.eos_token_id is not None
                and next_token.item() == tokenizer.eos_token_id
            ):
                break


        # token id解码
        result = tokenizer.decode(
            output_ids[0],
            skip_special_tokens=True
        )
        return result
        
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"device:{device}")

    # 加载checkpoint
    checkpoint = torch.load(
        config.CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    checkpoint_config = checkpoint["config"]

    # 2. 加载 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.TOKENIZER_PATH,
        trust_remote_code=True
    )

    print(f"config:{checkpoint_config}")

    ffn_type = checkpoint_config.get("ffn_type","relu")
    # 3. 创建 GPT
    model = GPT(
        vocab_size=checkpoint_config["vocab_size"],
        d_model=checkpoint_config["d_model"],
        hidden_dim=checkpoint_config["hidden_dim"],
        num_heads=checkpoint_config["num_heads"],
        num_layers=checkpoint_config["num_layers"],
        max_seq_len=checkpoint_config["block_size"],
        ffn_type=ffn_type
    )

    model = model.to(device)

    # 4. 加载训练好的参数
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print(f"模型加载成功，训练步数: {checkpoint['global_step']} version: {checkpoint_config['model_version']}")

    # 5. 输入 Prompt
    prompt = "从前，有一只小兔子"

    result = generate(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=100,
        temperature=0.8,
        device=device
    )

    print("\n========== 生成结果 ==========")
    print(result)
    print("===============================")

if __name__ == "__main__":
    main()
