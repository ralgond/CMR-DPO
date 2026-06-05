"""
03_inference.py
推理脚本：给 Blind-A 的每条记录预测 top-20 曲目 + 文字回复。
全部从本地 parquet 读取，不联网。

两种模式:
  MODE=embedding   : 纯 embedding 检索（不需要DPO模型，速度快）
  MODE=dpo_rerank  : embedding初筛 top-100，再用DPO模型重排序 top-20

运行: python 03_inference.py --mode embedding
      python 03_inference.py --mode dpo_rerank
输出: submission.json
"""

import argparse
import json
import pickle
import glob
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────
DATA_DIR  = Path("data")
MODEL_DIR = Path("models")

LOCAL = {
    # 预测时只用 test_* 文件缩小范围
    "blind":            DATA_DIR / "Challenge-Blind-A/test-00000-of-00001.parquet",
    "test_tracks_meta": DATA_DIR / "Track-Metadata/test_tracks-00000-of-00001.parquet",
    "test_tracks_emb":  DATA_DIR / "Track-Embedding/test_tracks-00000-of-00001.parquet",
    # 用户 embedding（包含 challenge 用户）
    "user_emb_train":   DATA_DIR / "User-Embedding/train-00000-of-00001.parquet",
    "user_emb_cold":    DATA_DIR / "User-Embedding/test_cold-00000-of-00001.parquet",
    "user_emb_warm":    DATA_DIR / "User-Embedding/test_warm-00000-of-00001.parquet",
}

BASE_MODEL   = "/root/.cache/modelscope/hub/models/Qwen/Qwen2___5-1___5B-Instruct"
DPO_MODEL    = str(MODEL_DIR / "dpo_checkpoint/final")
TOP_K_RECALL = 100
TOP_K_FINAL  = 20


# ─────────────────────────────────────────────
# 工具函数（与 01_data_prep.py 保持一致）
# ─────────────────────────────────────────────
def parse_conversation(row_dict: dict):
    convs = row_dict.get("conversations", [])
    by_turn = defaultdict(dict)
    for c in convs:
        tn = c["turn_number"]
        role = c["role"]
        if role == "user":
            by_turn[tn]["user"] = c["content"]
        elif role == "music":
            by_turn[tn]["music"] = c["content"]
        elif role == "assistant":
            by_turn[tn]["assistant"] = c["content"]

    goal_labels = {}
    for g in row_dict.get("goal_progress_assessments", []):
        goal_labels[g["turn_number"]] = g["goal_progress_assessment"]

    turns = []
    for tn in sorted(by_turn.keys()):
        t = by_turn[tn]
        turns.append({
            "turn_number":   tn,
            "user_msg":      t.get("user", ""),
            "track_id":      t.get("music"),
            "assistant_msg": t.get("assistant", ""),
        })
    return turns, goal_labels


def build_context_text(row_dict: dict, up_to_turn: int, track_meta: dict) -> str:
    profile = row_dict.get("user_profile", {}) or {}
    goal    = row_dict.get("conversation_goal", {}) or {}
    lines = [
        "[User Profile]",
        f"  Age:{profile.get('age')} Gender:{profile.get('gender')} "
        f"Country:{profile.get('country_name')} "
        f"Music:{profile.get('preferred_musical_culture')}",
        "[Goal]",
        f"  {goal.get('listener_goal', '')}",
        "[Dialogue]",
    ]
    turns, _ = parse_conversation(row_dict)
    for t in turns:
        if t["turn_number"] > up_to_turn:
            break
        lines.append(f"  User: {t['user_msg']}")
        tid = t["track_id"]
        if tid and tid in track_meta:
            m = track_meta[tid]
            lines.append(f"  Music: \"{m['track_name']}\" by {m['artist_name']}"
                         f" [{m['tags'][:60]}]")
        if t["assistant_msg"]:
            lines.append(f"  Assistant: {t['assistant_msg']}")
    return "\n".join(lines)


def track_to_text(track_id: str, track_meta: dict) -> str:
    if track_id not in track_meta:
        return f"Unknown track {track_id}"
    m = track_meta[track_id]
    return (f"\"{m['track_name']}\" by {m['artist_name']}"
            f" (Album:{m['album_name']}, Tags:{m['tags'][:60]})")


# ─────────────────────────────────────────────
# 1. 加载资源（全部本地）
# ─────────────────────────────────────────────
def load_track_resources():
    """
    加载 test_tracks 的元数据和 embedding。
    推理时只在 test_tracks 候选池里检索。
    """
    print("Loading test track metadata...")
    df_meta = pd.read_parquet(LOCAL["test_tracks_meta"])

    track_meta = {}
    for row in tqdm(df_meta.itertuples(index=False), total=len(df_meta)):
        tid = row.track_id
        tags = getattr(row, "tag_list", None)
        if tags is None or (isinstance(tags, float) and np.isnan(tags)):
            tags = []
        elif isinstance(tags, (list, np.ndarray)):
            tags = [t for t in tags if t is not None][:20]
        else:
            tags = []

        def first(val):
            if isinstance(val, (list, np.ndarray)):
                return val[0] if len(val) > 0 else ""
            return val or ""

        track_meta[tid] = {
            "track_id":    tid,
            "track_name":  first(row.track_name),
            "artist_name": first(row.artist_name),
            "album_name":  first(row.album_name),
            "tags":        ", ".join(str(t) for t in tags),
            "popularity":  float(row.popularity) if row.popularity is not None else 0.0,
        }

    print("Loading test track embeddings...")
    df_emb = pd.read_parquet(LOCAL["test_tracks_emb"])

    # 自动探测 embedding 列名
    emb_col = next((c for c in df_emb.columns if "embed" in c.lower()), None)
    if emb_col is None:
        raise ValueError(f"No embedding column found: {list(df_emb.columns)}")
    print(f"  Embedding column: '{emb_col}'")

    track_emb = {}
    for _, row in tqdm(df_emb.iterrows(), total=len(df_emb)):
        tid = row["track_id"]
        emb = row[emb_col]
        if emb is not None:
            track_emb[tid] = np.array(emb, dtype=np.float32)

    # 只保留 meta 和 emb 都有的 track
    valid_ids  = [tid for tid in track_meta if tid in track_emb]
    emb_matrix = np.stack([track_emb[tid] for tid in valid_ids], axis=0)
    emb_norm   = emb_matrix / (np.linalg.norm(emb_matrix, axis=1, keepdims=True) + 1e-9)

    print(f"  Test track candidates: {len(valid_ids):,}  emb shape: {emb_norm.shape}")
    return track_meta, track_emb, valid_ids, emb_norm


def load_user_embeddings():
    """
    合并 train / test_cold / test_warm 三个用户 embedding 文件。
    返回 {user_id: np.array}
    """
    print("Loading user embeddings...")
    dfs = []
    for key in ("user_emb_train", "user_emb_cold", "user_emb_warm"):
        p = LOCAL[key]
        if Path(p).exists():
            dfs.append(pd.read_parquet(p))
        else:
            print(f"  ⚠ Missing: {p}")
    df_all = pd.concat(dfs, ignore_index=True)

    emb_col = next((c for c in df_all.columns if "embed" in c.lower()), None)
    if emb_col is None:
        raise ValueError(f"No embedding column in user emb files: {list(df_all.columns)}")

    user_emb = {}
    for _, row in tqdm(df_all.iterrows(), total=len(df_all)):
        uid = row["user_id"]
        emb = row[emb_col]
        if emb is not None:
            user_emb[uid] = np.array(emb, dtype=np.float32)

    print(f"  User embeddings: {len(user_emb):,}")
    return user_emb


# ─────────────────────────────────────────────
# 2. Embedding 检索
# ─────────────────────────────────────────────
def embedding_recall(query_emb: np.ndarray,
                     emb_norm: np.ndarray,
                     track_ids: list,
                     top_k: int) -> tuple:
    q      = query_emb / (np.linalg.norm(query_emb) + 1e-9)
    scores = emb_norm @ q
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [track_ids[i] for i in top_idx], scores[top_idx]


def build_query_embedding(row_dict: dict,
                           user_emb: dict,
                           track_emb: dict) -> np.ndarray:
    """
    user_embedding（权重2）+ 最近3轮 track_embedding（正例1.5，负例0.5）
    """
    uid  = row_dict.get("user_id", "")
    vecs = []

    if uid in user_emb:
        vecs.append(user_emb[uid] * 2.0)

    turns, goal_labels = parse_conversation(row_dict)
    for t in sorted(turns, key=lambda x: x["turn_number"], reverse=True)[:3]:
        tid = t["track_id"]
        if tid and tid in track_emb:
            label  = goal_labels.get(t["turn_number"])
            weight = 1.5 if label == "MOVES_TOWARD_GOAL" else 0.5
            vecs.append(track_emb[tid] * weight)

    if not vecs:
        dim = next(iter(track_emb.values())).shape[0]
        return np.zeros(dim, dtype=np.float32)

    return np.mean(vecs, axis=0).astype(np.float32)


# ─────────────────────────────────────────────
# 3. DPO 重排序
# ─────────────────────────────────────────────
class DPOReranker:
    def __init__(self, model_path: str):
        print(f"Loading DPO model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            quantization_config=bnb,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model = PeftModel.from_pretrained(base, model_path)
        self.model.eval()
        self.device = next(self.model.parameters()).device

    @torch.no_grad()
    def score_candidates(self, prompt: str, candidates: list) -> np.ndarray:
        scores = []
        for cand in candidates:
            full_text = prompt + "\n" + cand
            enc = self.tokenizer(
                full_text, return_tensors="pt",
                max_length=640, truncation=True
            ).to(self.device)
            prompt_len = self.tokenizer(
                prompt, return_tensors="pt",
                max_length=512, truncation=True
            )["input_ids"].shape[1]

            outputs = self.model(**enc, labels=enc["input_ids"])
            logits  = outputs.logits[0]
            labels  = enc["input_ids"][0]

            cand_logits = logits[prompt_len - 1: -1]
            cand_labels = labels[prompt_len:]
            if cand_labels.shape[0] == 0:
                scores.append(0.0)
                continue

            log_probs    = torch.nn.functional.log_softmax(cand_logits, dim=-1)
            token_scores = log_probs.gather(1, cand_labels.unsqueeze(1)).squeeze(1)
            scores.append(token_scores.mean().item())
        return np.array(scores)


# ─────────────────────────────────────────────
# 4. 生成回复文本（规则模板）
# ─────────────────────────────────────────────
def generate_response(top_tracks: list, track_meta: dict, goal_text: str) -> str:
    if not top_tracks:
        return "I couldn't find suitable tracks for your request."
    first = top_tracks[0]
    if first not in track_meta:
        return f"Here's a track I recommend: {first}"
    m = track_meta[first]
    return (
        f"Based on your request, I'd recommend \"{m['track_name']}\" by {m['artist_name']}. "
        f"It features {m['tags'][:60]}, which aligns well with: {goal_text[:80]}."
    )


# ─────────────────────────────────────────────
# 5. 主推理流程
# ─────────────────────────────────────────────
def run_inference(mode: str = "embedding"):
    # 加载资源（全部本地）
    track_meta, track_emb, valid_ids, emb_norm = load_track_resources()
    user_emb = load_user_embeddings()

    # 加载 DPO 模型（可选）
    reranker = None
    if mode == "dpo_rerank":
        if Path(DPO_MODEL).exists():
            reranker = DPOReranker(DPO_MODEL)
        else:
            print(f"⚠ DPO model not found at {DPO_MODEL}. Falling back to embedding mode.")
            mode = "embedding"

    # 加载 Blind-A 测试集（本地）
    print("\nLoading blind test set...")
    df_blind = pd.read_parquet(LOCAL["blind"])
    print(f"  Blind rows: {len(df_blind):,}")

    results = []
    for row in tqdm(df_blind.itertuples(index=False), total=len(df_blind), desc="Inference"):
        row_dict = row._asdict()
        turns, _ = parse_conversation(row_dict)
        last_turn = max(t["turn_number"] for t in turns) if turns else 0
        next_turn = last_turn + 1

        # 构建查询向量
        query_emb = build_query_embedding(row_dict, user_emb, track_emb)

        # Embedding 初筛（在 test_tracks 候选池内）
        recall_ids, recall_scores = embedding_recall(
            query_emb, emb_norm, valid_ids, top_k=TOP_K_RECALL
        )

        if mode == "dpo_rerank" and reranker is not None:
            context = build_context_text(row_dict, last_turn, track_meta)
            cand_texts = [
                f"Recommend: {track_to_text(tid, track_meta)}"
                for tid in recall_ids
            ]
            dpo_scores = reranker.score_candidates(context, cand_texts)

            # 归一化后加权融合
            def norm01(arr):
                lo, hi = arr.min(), arr.max()
                return (arr - lo) / (hi - lo + 1e-9)

            combined = 0.4 * norm01(recall_scores) + 0.6 * norm01(dpo_scores)
            top20_idx = np.argsort(combined)[::-1][:TOP_K_FINAL]
            top20_ids = [recall_ids[i] for i in top20_idx]
        else:
            top20_ids = recall_ids[:TOP_K_FINAL]

        # 不足20条时从候选池补充
        if len(top20_ids) < TOP_K_FINAL:
            extra = [tid for tid in valid_ids if tid not in set(top20_ids)]
            top20_ids += extra[: TOP_K_FINAL - len(top20_ids)]

        goal_text = (row_dict.get("conversation_goal") or {}).get("listener_goal", "")
        response  = generate_response(top20_ids, track_meta, goal_text)

        results.append({
            "session_id":          row_dict["session_id"],
            "user_id":             row_dict["user_id"],
            "turn_number":         next_turn,
            "predicted_track_ids": top20_ids,
            "predicted_response":  response,
        })

    output_path = Path("submission.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Done. {len(results)} predictions → {output_path}")
    return results


# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["embedding", "dpo_rerank"],
        default="embedding",
        help="embedding: 纯向量检索；dpo_rerank: embedding初筛后DPO重排序"
    )
    args = parser.parse_args()
    run_inference(mode=args.mode)