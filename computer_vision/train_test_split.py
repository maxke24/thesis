import os
import shutil
import random

# Paths
dataset_dir = '../yolo_dataset'
output_base = 'yolo_data_split'

images = sorted(os.listdir(os.path.join(dataset_dir, 'images')))
random.shuffle(images)

n = len(images)
train_split = int(n * 0.8)
val_split = int(n * 0.9)

splits = {'train': images[:train_split],
          'val': images[train_split:val_split],
          'test': images[val_split:]}

for split, files in splits.items():
    img_out = os.path.join(output_base, split, 'images')
    lbl_out = os.path.join(output_base, split, 'labels')
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)
    for file in files:
        shutil.copy(os.path.join(dataset_dir, 'images', file), img_out)
        label_file = file.replace('.jpg', '.txt')
        shutil.copy(os.path.join(dataset_dir, 'labels', label_file), lbl_out)

print("Data split complete.")
