"""
01_data_prep.py
数据加载 + DPO偏好对构建（全部从本地 parquet 读取，不联网）

运行: python 01_data_prep.py
输出: data/dpo_pairs.jsonl, data/track_meta.pkl, data/track_emb.pkl, data/blind_test.jsonl
"""

import json
import pickle
import glob
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

# ─────────────────────────────────────────────
# 配置：本地 parquet 路径
# ─────────────────────────────────────────────
DATA_DIR = Path("data")

LOCAL = {
    # Challenge 对话数据
    "train":        DATA_DIR / "Challenge-Data/train-00000-of-00001.parquet",
    "test":         DATA_DIR / "Challenge-Data/test-00000-of-00001.parquet",
    # 曲目元数据（全量，用于构建 track_meta）
    "track_meta":   DATA_DIR / "Track-Metadata/all_tracks-00000-of-00001.parquet",
    # 曲目 embedding（4 个分片，glob 读取）
    "track_emb_glob": str(DATA_DIR / "Track-Embedding/all_tracks-*.parquet"),
    # 用户 embedding
    "user_emb":     DATA_DIR / "User-Embedding/train-00000-of-00001.parquet",
    # Blind-A 测试集
    "blind":        DATA_DIR / "Challenge-Blind-A/test-00000-of-00001.parquet",
}


def read_parquet(path) -> pd.DataFrame:
    return pd.read_parquet(path)


def read_parquet_glob(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No parquet files found: {pattern}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


# ─────────────────────────────────────────────
# 1. 加载数据
# ─────────────────────────────────────────────
print("Loading datasets from local parquet...")

df_train      = read_parquet(LOCAL["train"])
df_test       = read_parquet(LOCAL["test"])
df_track_meta = read_parquet(LOCAL["track_meta"])
df_track_emb  = read_parquet_glob(LOCAL["track_emb_glob"])
df_user_emb   = read_parquet(LOCAL["user_emb"])
df_blind      = read_parquet(LOCAL["blind"])

print(f"  train:      {len(df_train):,} rows")
print(f"  test:       {len(df_test):,} rows")
print(f"  track_meta: {len(df_track_meta):,} rows")
print(f"  track_emb:  {len(df_track_emb):,} rows")
print(f"  user_emb:   {len(df_user_emb):,} rows")
print(f"  blind:      {len(df_blind):,} rows")

# ─────────────────────────────────────────────
# 2. 构建曲目元数据字典  {track_id -> meta_dict}
# ─────────────────────────────────────────────
print("\nBuilding track metadata index...")

track_meta = {}
for row in tqdm(df_track_meta.itertuples(index=False), total=len(df_track_meta)):
    tid = row.track_id
    # tag_list 可能是 list / None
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
        "release_date": str(row.release_date) if row.release_date else "",
    }

with open(DATA_DIR / "track_meta.pkl", "wb") as f:
    pickle.dump(track_meta, f)
print(f"  Saved track_meta.pkl  ({len(track_meta):,} tracks)")

# ─────────────────────────────────────────────
# 3. 构建曲目 Embedding 索引  {track_id -> np.array}
# ─────────────────────────────────────────────
print("\nBuilding track embedding index...")

# 自动探测 embedding 列名
emb_col = None
for col in df_track_emb.columns:
    if "embed" in col.lower():
        emb_col = col
        break
if emb_col is None:
    raise ValueError(f"Cannot find embedding column in: {list(df_track_emb.columns)}")
print(f"  Using embedding column: '{emb_col}'")

track_emb = {}
for _, row in tqdm(df_track_emb.iterrows(), total=len(df_track_emb)):
    tid = row["track_id"]
    emb = row[emb_col]
    if emb is not None:
        track_emb[tid] = np.array(emb, dtype=np.float32)

with open(DATA_DIR / "track_emb.pkl", "wb") as f:
    pickle.dump(track_emb, f)
print(f"  Saved track_emb.pkl  ({len(track_emb):,} tracks)")

# ─────────────────────────────────────────────
# 4. 工具函数：解析对话
# ─────────────────────────────────────────────
def parse_conversation(row_dict: dict):
    """
    row_dict: 一行数据的字典形式
    返回 (turns, goal_labels)
      turns = [{"turn_number", "user_msg", "track_id", "assistant_msg"}, ...]
      goal_labels = {turn_number: label_str | None}
    """
    convs = row_dict.get("conversations", [])
    by_turn = defaultdict(dict)
    for c in convs:
        tn   = c["turn_number"]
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


def build_context_text(row_dict: dict, up_to_turn: int) -> str:
    profile = row_dict.get("user_profile", {}) or {}
    goal    = row_dict.get("conversation_goal", {}) or {}

    lines = [
        "[User Profile]",
        f"  Age: {profile.get('age')}, Gender: {profile.get('gender')}",
        f"  Country: {profile.get('country_name')}",
        f"  Musical Culture: {profile.get('preferred_musical_culture')}",
        "[Conversation Goal]",
        f"  {goal.get('listener_goal', '')}",
        "[Dialogue History]",
    ]
    turns, _ = parse_conversation(row_dict)
    for t in turns:
        if t["turn_number"] > up_to_turn:
            break
        lines.append(f"  User: {t['user_msg']}")
        tid = t["track_id"]
        if tid and tid in track_meta:
            m = track_meta[tid]
            lines.append(
                f"  Recommended: \"{m['track_name']}\" by {m['artist_name']}"
                f" [{m['tags'][:60]}]"
            )
        if t["assistant_msg"]:
            lines.append(f"  Assistant: {t['assistant_msg']}")
    return "\n".join(lines)



def to_serializable(obj):
    """递归把 numpy / pandas 类型转成 Python 原生类型。"""
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj

def track_to_text(track_id: str) -> str:
    if track_id not in track_meta:
        return f"Track ID: {track_id}"
    m = track_meta[track_id]
    return (
        f"\"{m['track_name']}\" by {m['artist_name']}"
        f" (Album: {m['album_name']}, Tags: {m['tags'][:80]})"
    )


# ─────────────────────────────────────────────
# 5. 构建 DPO 偏好对
# ─────────────────────────────────────────────
print("\nBuilding DPO preference pairs...")

dpo_pairs = []
for split_name, df in [("train", df_train), ("test", df_test)]:
    for row in tqdm(df.itertuples(index=False), total=len(df), desc=f"Processing {split_name}"):
        row_dict = row._asdict()
        turns, goal_labels = parse_conversation(row_dict)

        for t in turns:
            tn    = t["turn_number"]
            label = goal_labels.get(tn)
            if label is None:
                continue
            track_id = t["track_id"]
            if not track_id:
                continue

            context    = build_context_text(row_dict, up_to_turn=tn - 1)
            track_text = track_to_text(track_id)
            dpo_pairs.append({
                "session_id":  row_dict["session_id"],
                "turn_number": tn,
                "label":       label,
                "prompt":      context,
                "response":    f"Recommend: {track_text}",
                "track_id":    track_id,
            })

print(f"  Total labeled turns: {len(dpo_pairs):,}")

# 按 session 分组，跨轮配对 chosen / rejected
session_groups = defaultdict(lambda: {"chosen": [], "rejected": []})
for p in dpo_pairs:
    if p["label"] == "MOVES_TOWARD_GOAL":
        session_groups[p["session_id"]]["chosen"].append(p)
    elif p["label"] == "DOES_NOT_MOVE_TOWARD_GOAL":
        session_groups[p["session_id"]]["rejected"].append(p)

final_pairs = []
for sid, groups in session_groups.items():
    chosen_list   = groups["chosen"]
    rejected_list = groups["rejected"]
    if not chosen_list or not rejected_list:
        continue
    for c in chosen_list:
        r = rejected_list[0]
        final_pairs.append({
            "prompt":            c["prompt"],
            "chosen":            c["response"],
            "rejected":          r["response"],
            "session_id":        sid,
            "chosen_track_id":   c["track_id"],
            "rejected_track_id": r["track_id"],
        })

print(f"  DPO pairs (cross-turn): {len(final_pairs):,}")

with open(DATA_DIR / "dpo_pairs.jsonl", "w") as f:
    for pair in final_pairs:
        f.write(json.dumps(to_serializable(pair), ensure_ascii=False) + "\n")
print(f"  Saved dpo_pairs.jsonl")

# ─────────────────────────────────────────────
# 6. 保存 Blind-A 测试集（待预测）
# ─────────────────────────────────────────────
print("\nSaving blind test set...")
blind_rows = []
for row in tqdm(df_blind.itertuples(index=False), total=len(df_blind)):
    row_dict = row._asdict()
    turns, _ = parse_conversation(row_dict)
    if not turns:
        continue
    last_turn = max(t["turn_number"] for t in turns)
    context   = build_context_text(row_dict, up_to_turn=last_turn)
    blind_rows.append({
        "session_id":        row_dict["session_id"],
        "user_id":           row_dict["user_id"],
        "turn_number":       last_turn + 1,
        "context":           context,
        "user_profile":      row_dict.get("user_profile", {}),
        "conversation_goal": row_dict.get("conversation_goal", {}),
        "last_user_msg":     turns[-1]["user_msg"],
        # 保存原始 row_dict 供推理时 build_query_embedding 使用
        "conversations":               row_dict.get("conversations", []),
        "goal_progress_assessments":   row_dict.get("goal_progress_assessments", []),
    })

with open(DATA_DIR / "blind_test.jsonl", "w") as f:
    for r in blind_rows:
        f.write(json.dumps(to_serializable(r), ensure_ascii=False) + "\n")
print(f"  Saved blind_test.jsonl  ({len(blind_rows)} rows)")
print("\n✅ Data preparation complete.")