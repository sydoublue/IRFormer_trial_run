"""Find LLVIP on Google Drive and build a small paired subset.

Supports either an extracted LLVIP folder or LLVIP.zip. Only the trial
subset is copied or extracted. Original files are not modified.
"""

import argparse
import os
import random
import shutil
import zipfile
from pathlib import Path

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def is_image_name(name):
    return Path(name).suffix.lower() in IMAGE_EXTS


def list_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted([p.name for p in folder.iterdir() if p.is_file() and is_image_name(p.name)])


def paired_names(vis_dir, ir_dir):
    vis = set(list_images(vis_dir))
    ir = set(list_images(ir_dir))
    common = sorted(vis & ir)
    return common, sorted(vis - ir), sorted(ir - vis)


def looks_like_llvip(root):
    root = Path(root)
    layouts = [
        (root / 'visible' / 'train', root / 'infrared' / 'train',
         root / 'visible' / 'test', root / 'infrared' / 'test'),
        (root / 'vis' / 'train', root / 'ir' / 'train',
         root / 'vis' / 'test', root / 'ir' / 'test'),
        (root / 'train' / 'visible', root / 'train' / 'infrared',
         root / 'test' / 'visible', root / 'test' / 'infrared'),
        (root / 'train' / 'vis', root / 'train' / 'ir',
         root / 'test' / 'vis', root / 'test' / 'ir'),
        (root / 'train' / 'vis_img', root / 'train' / 'ir_img',
         root / 'test' / 'vis_img', root / 'test' / 'ir_img'),
    ]
    for vis_train, ir_train, vis_test, ir_test in layouts:
        if vis_train.is_dir() and ir_train.is_dir() and vis_test.is_dir() and ir_test.is_dir():
            return {
                'kind': 'folder',
                'root': str(root),
                'vis_train': str(vis_train),
                'ir_train': str(ir_train),
                'vis_test': str(vis_test),
                'ir_test': str(ir_test),
            }
    return None


def normalize_zip_name(name):
    return name.replace('\\', '/').lstrip('./')


def zip_split_maps(zip_path):
    vis_train, ir_train, vis_test, ir_test = {}, {}, {}, {}
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            path = normalize_zip_name(member)
            if path.endswith('/') or not is_image_name(path):
                continue
            lower = path.lower()
            filename = Path(path).name
            if lower.endswith('/visible/train/' + filename.lower()) or '/visible/train/' in lower:
                vis_train[filename] = member
            elif lower.endswith('/infrared/train/' + filename.lower()) or '/infrared/train/' in lower:
                ir_train[filename] = member
            elif lower.endswith('/visible/test/' + filename.lower()) or '/visible/test/' in lower:
                vis_test[filename] = member
            elif lower.endswith('/infrared/test/' + filename.lower()) or '/infrared/test/' in lower:
                ir_test[filename] = member
    return vis_train, ir_train, vis_test, ir_test


def looks_like_llvip_zip(zip_path):
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        return None
    try:
        vis_train, ir_train, vis_test, ir_test = zip_split_maps(zip_path)
    except zipfile.BadZipFile:
        return None
    if vis_train and ir_train and vis_test and ir_test:
        return {
            'kind': 'zip',
            'root': str(zip_path),
            'vis_train': vis_train,
            'ir_train': ir_train,
            'vis_test': vis_test,
            'ir_test': ir_test,
        }
    return None


def find_llvip(search_roots):
    hits = []
    seen = set()
    folder_rels = [
        'LLVIP', 'llvip', 'datasets/LLVIP', 'data/LLVIP',
        'ELEC4848/LLVIP', 'ELEC4848_IRFormer_trial/LLVIP',
    ]
    zip_rels = [
        'LLVIP.zip', 'llvip.zip',
        'ELEC4848_IRFormer_trial/LLVIP.zip',
        'ELEC4848_IRFormer_trial/llvip.zip',
        'LLVIP/LLVIP.zip',
    ]

    def add_hit(found):
        if found and found['root'] not in seen:
            hits.append(found)
            seen.add(found['root'])

    for search_root in search_roots:
        search_root = Path(search_root)
        if not search_root.exists():
            continue
        add_hit(looks_like_llvip(search_root))
        for rel in folder_rels:
            add_hit(looks_like_llvip(search_root / rel))
        for rel in zip_rels:
            add_hit(looks_like_llvip_zip(search_root / rel))
        for dirpath, dirnames, filenames in os.walk(search_root):
            base = os.path.basename(dirpath).lower()
            if base in {'.git', 'node_modules', '__pycache__'}:
                dirnames[:] = []
                continue
            for filename in filenames:
                if filename.lower() == 'llvip.zip':
                    add_hit(looks_like_llvip_zip(Path(dirpath) / filename))
            if 'llvip' not in base:
                continue
            add_hit(looks_like_llvip(dirpath))
            for child in list(dirnames):
                add_hit(looks_like_llvip(Path(dirpath) / child))
    # Prefer an extracted folder when both exist; otherwise use the zip.
    hits.sort(key=lambda item: 0 if item['kind'] == 'folder' else 1)
    return hits


def copy_pairs(names, vis_dir, ir_dir, out_split):
    vis_out = Path(out_split) / 'vis'
    ir_out = Path(out_split) / 'ir'
    vis_out.mkdir(parents=True, exist_ok=True)
    ir_out.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy2(Path(vis_dir) / name, vis_out / name)
        shutil.copy2(Path(ir_dir) / name, ir_out / name)


def extract_pairs(zip_path, names, vis_map, ir_map, out_split):
    vis_out = Path(out_split) / 'vis'
    ir_out = Path(out_split) / 'ir'
    vis_out.mkdir(parents=True, exist_ok=True)
    ir_out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for name in names:
            with zf.open(vis_map[name]) as src, open(vis_out / name, 'wb') as dst:
                shutil.copyfileobj(src, dst)
            with zf.open(ir_map[name]) as src, open(ir_out / name, 'wb') as dst:
                shutil.copyfileobj(src, dst)


def paired_from_maps(vis_map, ir_map):
    vis = set(vis_map)
    ir = set(ir_map)
    common = sorted(vis & ir)
    return common, sorted(vis - ir), sorted(ir - vis)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--search-root', action='append', default=[])
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--train-pairs', type=int, default=100)
    parser.add_argument('--test-pairs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--full', action='store_true',
                        help='Use the official full LLVIP train/test split.')
    args = parser.parse_args()

    search_roots = args.search_root or ['/content/drive/MyDrive']
    hits = find_llvip(search_roots)
    if not hits:
        raise SystemExit(
            'LLVIP was not found under: {}. Put LLVIP.zip or the extracted LLVIP folder '
            'on Google Drive and rerun. This script does not download LLVIP.'.format(search_roots)
        )

    info = hits[0]
    if info['kind'] == 'folder':
        train_names, train_vis_only, train_ir_only = paired_names(info['vis_train'], info['ir_train'])
        test_names, test_vis_only, test_ir_only = paired_names(info['vis_test'], info['ir_test'])
        print('LLVIP root:', info['root'])
        print('source: extracted folder')
        print('train visible dir:', info['vis_train'], 'count:', len(list_images(info['vis_train'])))
        print('train infrared dir:', info['ir_train'], 'count:', len(list_images(info['ir_train'])))
        print('test visible dir:', info['vis_test'], 'count:', len(list_images(info['vis_test'])))
        print('test infrared dir:', info['ir_test'], 'count:', len(list_images(info['ir_test'])))
    else:
        train_names, train_vis_only, train_ir_only = paired_from_maps(info['vis_train'], info['ir_train'])
        test_names, test_vis_only, test_ir_only = paired_from_maps(info['vis_test'], info['ir_test'])
        print('LLVIP zip:', info['root'])
        print('source: zip, extract subset only')
        print('train visible count:', len(info['vis_train']))
        print('train infrared count:', len(info['ir_train']))
        print('test visible count:', len(info['vis_test']))
        print('test infrared count:', len(info['ir_test']))

    print('paired train:', len(train_names), 'paired test:', len(test_names))
    if train_vis_only or train_ir_only or test_vis_only or test_ir_only:
        print('unpaired train vis/ir:', len(train_vis_only), len(train_ir_only))
        print('unpaired test vis/ir:', len(test_vis_only), len(test_ir_only))

    if not train_names or not test_names:
        raise SystemExit('Found LLVIP, but paired filenames are missing.')

    if args.full:
        train_subset = train_names[:]
        test_subset = test_names[:]
        print('using full official split')
    else:
        rng = random.Random(args.seed)
        train_subset = train_names[:]
        test_subset = test_names[:]
        rng.shuffle(train_subset)
        rng.shuffle(test_subset)
        train_subset = sorted(train_subset[: min(args.train_pairs, len(train_subset))])
        test_subset = sorted(test_subset[: min(args.test_pairs, len(test_subset))])

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    if info['kind'] == 'folder':
        copy_pairs(train_subset, info['vis_train'], info['ir_train'], out_dir / 'train')
        copy_pairs(test_subset, info['vis_test'], info['ir_test'], out_dir / 'test')
    else:
        extract_pairs(info['root'], train_subset, info['vis_train'], info['ir_train'], out_dir / 'train')
        extract_pairs(info['root'], test_subset, info['vis_test'], info['ir_test'], out_dir / 'test')

    print('prepared train pairs:', len(train_subset))
    print('prepared test pairs:', len(test_subset))
    print('output dir:', out_dir)
    print('original LLVIP files were not modified')


if __name__ == '__main__':
    main()
