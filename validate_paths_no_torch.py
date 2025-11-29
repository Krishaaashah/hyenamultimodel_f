import json
import os

img_root = r"c:\Users\cl502_12\Desktop\hyenamultimodel_f\data\coco\train2017"
ann = r"c:\Users\cl502_12\Desktop\hyenamultimodel_f\data\coco\annotations\captions_train2017.json"

with open(ann, 'r', encoding='utf-8') as f:
    data = json.load(f)

images = data.get('images', [])
print(f"Total images in JSON: {len(images)}")

# Check first N images from JSON exist on disk
N = 200
missing = []
checked = 0
for img in images[:N]:
    fn = img.get('file_name') or img.get('fileName') or img.get('filename')
    if not fn:
        continue
    path = os.path.join(img_root, fn)
    if not os.path.exists(path):
        missing.append(path)
    checked += 1

print(f"Checked {checked} files. Missing: {len(missing)}")
if missing:
    print("Examples of missing files:")
    for m in missing[:10]:
        print(' -', m)
else:
    print("All sampled files exist under img_root.")
