import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

"""
02_dpo_train.py  (官方 DPOTrainer 版，需要 trl>=0.9.0)

运行: python 02_dpo_train.py
输出: models/dpo_checkpoint/final/
"""

import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import DPOTrainer, DPOConfig

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────
DATA_DIR  = Path("data")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

BASE_MODEL = "/root/.cache/modelscope/hub/models/Qwen/Qwen2___5-1___5B-Instruct"
OUTPUT_DIR = MODEL_DIR / "dpo_checkpoint"

MAX_PROMPT_LEN = 512
MAX_RESP_LEN   = 128
MAX_LEN        = MAX_PROMPT_LEN + MAX_RESP_LEN
BATCH_SIZE     = 2
GRAD_ACCUM     = 16
NUM_EPOCHS     = 2
LR             = 1e-5
BETA           = 0.1

# ─────────────────────────────────────────────
# 1. Tokenizer
# ─────────────────────────────────────────────
print(f"Loading tokenizer: {BASE_MODEL}")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
tokenizer.pad_token    = tokenizer.eos_token
tokenizer.padding_side = "left"

# ─────────────────────────────────────────────
# 2. 加载并清洗 DPO 偏好对
# ─────────────────────────────────────────────
print("Loading DPO pairs...")
records = []
with open(DATA_DIR / "dpo_pairs.jsonl") as f:
    for line in f:
        p        = json.loads(line)
        prompt   = (p.get("prompt")   or "").strip()
        chosen   = (p.get("chosen")   or "").strip()
        rejected = (p.get("rejected") or "").strip()
        if not prompt or not chosen or not rejected:
            continue
        # 预截断 prompt，防止 prompt+response 超出 max_length
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > MAX_PROMPT_LEN:
            prompt = tokenizer.decode(prompt_ids[:MAX_PROMPT_LEN], skip_special_tokens=True)
        records.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})

print(f"  Valid pairs: {len(records)}")

hf_dataset = Dataset.from_list(records)
split      = hf_dataset.train_test_split(test_size=0.05, seed=42)
train_ds   = split["train"]
eval_ds    = split["test"]
print(f"  Train: {len(train_ds)}, Eval: {len(eval_ds)}")

# ─────────────────────────────────────────────
# 3. 模型（4-bit 量化）
# ─────────────────────────────────────────────
print(f"Loading model: {BASE_MODEL}")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
model.config.use_cache = False

# ─────────────────────────────────────────────
# 4. LoRA
# ─────────────────────────────────────────────
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    bias="none",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ─────────────────────────────────────────────
# 5. DPOConfig + DPOTrainer（trl >= 0.9.0）
# ─────────────────────────────────────────────
dpo_config = DPOConfig(
    output_dir=str(OUTPUT_DIR),
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    beta=BETA,
    max_prompt_length=MAX_PROMPT_LEN,
    max_length=MAX_LEN,
    bf16=True,
    logging_steps=50,
    eval_strategy="steps",
    eval_steps=200,
    save_steps=200,
    save_total_limit=2,
    load_best_model_at_end=True,
    report_to="none",
    remove_unused_columns=False,
    dataloader_num_workers=0,
)

print("Starting DPO training...")
trainer = DPOTrainer(
    model=model,
    ref_model=None,      # LoRA 模式传 None，trl 自动用 base 作为参考
    args=dpo_config,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    processing_class=tokenizer,
)

trainer.train()
trainer.save_model(str(OUTPUT_DIR / "final"))
tokenizer.save_pretrained(str(OUTPUT_DIR / "final"))
print(f"✅ DPO training complete. Model saved to {OUTPUT_DIR}/final")