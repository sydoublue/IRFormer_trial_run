"""Find LLVIP on Google Drive and build a small paired subset.

Original files are only read. The subset is written to a separate folder.
"""

import argparse
import os
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def is_image(path):
    return Path(path).suffix.lower() in IMAGE_EXTS


def list_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted([p.name for p in folder.iterdir() if p.is_file() and is_image(p)])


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
                'root': str(root),
                'vis_train': str(vis_train),
                'ir_train': str(ir_train),
                'vis_test': str(vis_test),
                'ir_test': str(ir_test),
            }
    return None


def find_llvip(search_roots):
    hits = []
    seen = set()
    common_rel = [
        'LLVIP', 'llvip', 'datasets/LLVIP', 'data/LLVIP',
        'ELEC4848/LLVIP', 'ELEC4848_IRFormer_trial/LLVIP',
    ]
    for search_root in search_roots:
        search_root = Path(search_root)
        if not search_root.exists():
            continue
        candidates = [search_root]
        for rel in common_rel:
            candidates.append(search_root / rel)
        for candidate in candidates:
            found = looks_like_llvip(candidate)
            if found and found['root'] not in seen:
                hits.append(found)
                seen.add(found['root'])
        for dirpath, dirnames, _ in os.walk(search_root):
            base = os.path.basename(dirpath).lower()
            if base in {'.git', 'node_modules', '__pycache__'}:
                dirnames[:] = []
                continue
            if 'llvip' not in base:
                continue
            found = looks_like_llvip(dirpath)
            if found and found['root'] not in seen:
                hits.append(found)
                seen.add(found['root'])
            for child in list(dirnames):
                found = looks_like_llvip(Path(dirpath) / child)
                if found and found['root'] not in seen:
                    hits.append(found)
                    seen.add(found['root'])
    return hits


def copy_pairs(names, vis_dir, ir_dir, out_split):
    vis_out = Path(out_split) / 'vis'
    ir_out = Path(out_split) / 'ir'
    vis_out.mkdir(parents=True, exist_ok=True)
    ir_out.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy2(Path(vis_dir) / name, vis_out / name)
        shutil.copy2(Path(ir_dir) / name, ir_out / name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--search-root', action='append', default=[])
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--train-pairs', type=int, default=100)
    parser.add_argument('--test-pairs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=3407)
    args = parser.parse_args()

    search_roots = args.search_root or ['/content/drive/MyDrive']
    hits = find_llvip(search_roots)
    if not hits:
        raise SystemExit(
            'LLVIP was not found under: {}. Put the dataset on Google Drive and rerun. '
            'This script does not download LLVIP.'.format(search_roots)
        )

    info = hits[0]
    train_names, train_vis_only, train_ir_only = paired_names(info['vis_train'], info['ir_train'])
    test_names, test_vis_only, test_ir_only = paired_names(info['vis_test'], info['ir_test'])

    print('LLVIP root:', info['root'])
    print('train visible dir:', info['vis_train'], 'count:', len(list_images(info['vis_train'])))
    print('train infrared dir:', info['ir_train'], 'count:', len(list_images(info['ir_train'])))
    print('test visible dir:', info['vis_test'], 'count:', len(list_images(info['vis_test'])))
    print('test infrared dir:', info['ir_test'], 'count:', len(list_images(info['ir_test'])))
    print('paired train:', len(train_names), 'paired test:', len(test_names))
    if train_vis_only or train_ir_only or test_vis_only or test_ir_only:
        print('unpaired train vis/ir:', len(train_vis_only), len(train_ir_only))
        print('unpaired test vis/ir:', len(test_vis_only), len(test_ir_only))

    if not train_names or not test_names:
        raise SystemExit('Found LLVIP folders, but paired filenames are missing.')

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
    copy_pairs(train_subset, info['vis_train'], info['ir_train'], out_dir / 'train')
    copy_pairs(test_subset, info['vis_test'], info['ir_test'], out_dir / 'test')

    print('subset train pairs:', len(train_subset))
    print('subset test pairs:', len(test_subset))
    print('subset dir:', out_dir)
    print('original LLVIP files were not modified')


if __name__ == '__main__':
    main()
