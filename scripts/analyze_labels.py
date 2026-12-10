import json
import glob
import os
from collections import Counter
import pandas as pd

# Set up data paths
data_dir = os.path.join("data", "raw")
json_files = glob.glob(os.path.join(data_dir, "ci.song.*.json"))

all_poems = []
ci_pai_counter = Counter()

# Load all data
for file_path in json_files:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        for item in data:
            if 'rhythmic' in item and 'paragraphs' in item:
                # Exclude empty poems
                if len(item['paragraphs']) > 0:
                    all_poems.append(item)
                    ci_pai_counter[item['rhythmic']] += 1

# 1. Total number of unique Ci-Pai
total_classes = len(ci_pai_counter)
print(f"Total unique Ci-Pai (classes): {total_classes}")

# 2. Distribution analysis
counts = list(ci_pai_counter.values())
print(f"Max poems for a single Ci-Pai: {max(counts)}")
print(f"Min poems for a single Ci-Pai: {min(counts)}")

# 3. How many Ci-Pai have less than 10, 20, 50 poems?
rare_10 = sum(1 for c in counts if c < 10)
rare_20 = sum(1 for c in counts if c < 20)
rare_50 = sum(1 for c in counts if c < 50)

print(f"Ci-Pai with < 10 poems: {rare_10}")
print(f"Ci-Pai with < 20 poems: {rare_20}")
print(f"Ci-Pai with < 50 poems: {rare_50}")

# 4. What if we only keep Ci-Pai with >= 50 poems?
valid_poems = [p for p in all_poems if ci_pai_counter[p['rhythmic']] >= 50]
print(f"\nIf we keep only Ci-Pai with >= 50 poems:")
print(f"Remaining classes: {len(set([p['rhythmic'] for p in valid_poems]))}")
print(f"Remaining total poems: {len(valid_poems)}")

# 5. What if we keep >= 20 poems?
valid_poems_20 = [p for p in all_poems if ci_pai_counter[p['rhythmic']] >= 20]
print(f"\nIf we keep only Ci-Pai with >= 20 poems:")
print(f"Remaining classes: {len(set([p['rhythmic'] for p in valid_poems_20]))}")
print(f"Remaining total poems: {len(valid_poems_20)}")