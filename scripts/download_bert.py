from modelscope import snapshot_download

print("Downloading from ModelScope (Alibaba Cloud)...")
model_dir = snapshot_download('tiansz/bert-base-chinese', cache_dir='./models')
print(f"Download complete! Model saved to: {model_dir}")