import json
import glob
import os
import re
from collections import Counter
from pypinyin import pinyin, Style
import pandas as pd
from sklearn.model_selection import train_test_split

# ==========================================
# 1. Utility functions: Determine tone and extract rhyme
# ==========================================
def get_tone(char):
    try:
        tone = pinyin(char, style=Style.TONE3, errors='ignore')[0][0]
        if not tone: return 'u'
        tone_num = tone[-1]
        if tone_num in ['1', '2']: return 'p'
        elif tone_num in ['3', '4']: return 'z'
        return 'u'
    except:
        return 'u'

def get_rhyme(char):
    try:
        final = pinyin(char, style=Style.FINALS, errors='ignore')[0][0]
        return final if final else 'u'
    except:
        return 'u'

# ==========================================
# 2. Load data
# ==========================================
data_dir = os.path.join("data", "raw")
json_files = glob.glob(os.path.join(data_dir, "ci.song.*.json"))

all_poems = []
ci_pai_counter = Counter()

print("Loading raw data...")
for file_path in json_files:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        for item in data:
            if 'rhythmic' in item and 'paragraphs' in item and len(item['paragraphs']) > 0:
                all_poems.append(item)
                ci_pai_counter[item['rhythmic']] += 1

# Filter out Ci-Pai with less than 50 poems
valid_ci_pai = {name for name, count in ci_pai_counter.items() if count >= 50}
cleaned_poems = [p for p in all_poems if p['rhythmic'] in valid_ci_pai]
print(f"Cleaned dataset: {len(cleaned_poems)} poems, {len(valid_ci_pai)} classes.")

# ==========================================
# 3. Construct features (S, P, R, M, F)
# ==========================================
dataset_records = []
print("Extracting features...")
for i, item in enumerate(cleaned_poems):
    # Clean punctuation
    clean_lines = []
    for line in item['paragraphs']:
        clean_line = re.sub(r'[^\u4e00-\u9fa5]', '', line) 
        if clean_line:
            clean_lines.append(clean_line)
    
    if not clean_lines: continue
    full_text = "".join(clean_lines)
    
    feat_M = full_text
    line_lengths = [len(line) for line in clean_lines]
    feat_S = f"Lines: {len(clean_lines)}. Lengths: {','.join(map(str, line_lengths))}."
    tones = [get_tone(c) for line in clean_lines for c in line]
    feat_P = " ".join(tones)
    rhymes = [get_rhyme(line[-1]) for line in clean_lines]
    feat_R = " ".join(rhymes)
    feat_F = f"[S] {feat_S} [P] {feat_P} [R] {feat_R} [M] {feat_M}"
    
    dataset_records.append({
        'id': i,
        'label_name': item['rhythmic'],
        'S': feat_S, 'P': feat_P, 'R': feat_R, 'M': feat_M, 'F': feat_F,
        'raw_lines': clean_lines
    })

df = pd.DataFrame(dataset_records)

# ==========================================
# 4. Deduplication (CRITICAL FOR NO DATA LEAKAGE)
# ==========================================
print(f"Before deduplication: {len(df)} poems.")
df = df.drop_duplicates(subset=['M']).reset_index(drop=True)
print(f"After deduplication: {len(df)} poems.")

# ==========================================
# 5. Stratified split
# ==========================================
# Note: After deduplication, some rare classes might drop below 50. 
# To be safe, we filter again to ensure every class has at least 2 samples for splitting.
class_counts = df['label_name'].value_counts()
valid_classes = class_counts[class_counts >= 10].index # Lower threshold to 10 just for split safety
df = df[df['label_name'].isin(valid_classes)]
print(f"Final dataset after split-safety filter: {len(df)} poems, {df['label_name'].nunique()} classes.")

train_df, temp_df = train_test_split(df, test_size=0.2, stratify=df['label_name'], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label_name'], random_state=42)

labels = sorted(df['label_name'].unique())
label2id = {label: idx for idx, label in enumerate(labels)}

for split_df in [train_df, val_df, test_df]:
    split_df['label'] = split_df['label_name'].map(label2id)

# ==========================================
# 6. Save
# ==========================================
out_dir = os.path.join("data", "processed")
os.makedirs(out_dir, exist_ok=True)

train_df.to_json(os.path.join(out_dir, "train.jsonl"), orient="records", lines=True, force_ascii=False)
val_df.to_json(os.path.join(out_dir, "val.jsonl"), orient="records", lines=True, force_ascii=False)
test_df.to_json(os.path.join(out_dir, "test.jsonl"), orient="records", lines=True, force_ascii=False)

with open(os.path.join(out_dir, "label2id.json"), "w", encoding="utf-8") as f:
    json.dump(label2id, f, ensure_ascii=False, indent=4)

print("\n=== Processing Complete ===")
print(f"Train set: {len(train_df)} samples")
print(f"Val set:   {len(val_df)} samples")
print(f"Test set:  {len(test_df)} samples")