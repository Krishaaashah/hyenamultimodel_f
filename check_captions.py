import json
import os

ann = r"c:\Users\cl502_12\Desktop\hyenamultimodel_f\data\coco\annotations\captions_train2017.json"

print('Loading annotations...')
with open(ann, 'r', encoding='utf-8') as f:
    data = json.load(f)

images = {img['id']: img for img in data.get('images', [])}
annotations = data.get('annotations', [])
print(f'Total images: {len(images)}, total annotations: {len(annotations)}')

missing_caption = 0
non_string = 0
empty_caption = 0
long_caption = 0
nan_caption = 0
missing_image_id = 0
invalid_image_ref = 0

for i, ann_item in enumerate(annotations):
    if i % 100000 == 0 and i>0:
        print(f'Checked {i} annotations...')
    # check image_id presence
    if 'image_id' not in ann_item:
        missing_image_id += 1
    else:
        if ann_item['image_id'] not in images:
            invalid_image_ref += 1
    # check caption
    cap = ann_item.get('caption', None)
    if cap is None:
        missing_caption += 1
        continue
    if not isinstance(cap, str):
        non_string += 1
        continue
    if cap.strip() == '':
        empty_caption += 1
    if '\n' in cap or '\r' in cap:
        # normalize newlines (allowed but flag)
        pass
    if len(cap) > 500:
        long_caption += 1

print('Report:')
print(' missing_caption:', missing_caption)
print(' non_string_caption:', non_string)
print(' empty_caption:', empty_caption)
print(' long_caption (>500 chars):', long_caption)
print(' missing_image_id:', missing_image_id)
print(' invalid_image_ref (image_id not in images):', invalid_image_ref)

# Print first few problematic examples
print('\nSample problematic annotations:')
cnt = 0
for ann_item in annotations:
    cap = ann_item.get('caption', None)
    if cap is None or not isinstance(cap, str) or cap.strip()=='' or len(cap)>500:
        print(ann_item)
        cnt += 1
        if cnt>=10:
            break

print('\nDone.')
