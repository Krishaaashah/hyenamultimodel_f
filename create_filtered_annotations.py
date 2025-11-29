import json
import os

img_root = r"c:\Users\cl502_12\Desktop\hyenamultimodel_f\data\coco\train2017"
ann_in = r"c:\Users\cl502_12\Desktop\hyenamultimodel_f\data\coco\annotations\captions_train2017.json"
ann_out = r"c:\Users\cl502_12\Desktop\hyenamultimodel_f\data\coco\annotations\captions_train2017.filtered.json"

print('Loading annotations...')
with open(ann_in, 'r', encoding='utf-8') as f:
    data = json.load(f)

images = {img['id']: img for img in data.get('images', [])}
annotations = data.get('annotations', [])
print(f'Total images: {len(images)}, total annotations: {len(annotations)}')

kept_ann = []
kept_image_ids = set()
missing = 0
for i, ann in enumerate(annotations):
    if i % 100000 == 0 and i > 0:
        print(f'  processed {i} annotations...')
    img_meta = images.get(ann['image_id'])
    if not img_meta:
        missing += 1
        continue
    path = os.path.join(img_root, img_meta['file_name'])
    if os.path.exists(path):
        kept_ann.append(ann)
        kept_image_ids.add(img_meta['id'])
    else:
        missing += 1

# Build new images list containing only referenced images
kept_images = [images[iid] for iid in images if iid in kept_image_ids]

out = {
    'info': data.get('info', {}),
    'licenses': data.get('licenses', []),
    'images': kept_images,
    'annotations': kept_ann
}

print(f'Keeping {len(kept_images)} images and {len(kept_ann)} annotations (filtered out {missing}).')
print(f'Writing filtered annotations to: {ann_out}')
with open(ann_out, 'w', encoding='utf-8') as f:
    json.dump(out, f)
print('Done.')
