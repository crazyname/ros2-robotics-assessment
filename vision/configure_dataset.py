"""Regenerate a machine-local YOLO configuration from an existing collection."""
import argparse
import csv
from pathlib import Path

import yaml


def configure(root, output):
    root = root.resolve()
    splits = ('train', 'val', 'test')
    with (root / 'manifest.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if {r['split'] for r in rows} != set(splits):
        raise ValueError('Expected train, val and test in the manifest')
    for row in rows:
        path = Path(row['image'])
        if path.parent != Path('images') / row['split']:
            raise ValueError(f'Unexpected image path: {path}')
        for file in (root / path, root / 'labels' / row['split'] / path.with_suffix('.txt').name):
            if not file.is_file():
                raise FileNotFoundError(file)
    config = {'path': str(root), **{s: f'images/{s}' for s in splits},
              'names': dict(enumerate(('food', 'tool', 'instrument', 'medicine')))}
    with output.open('x', encoding='utf-8') as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    print(f'{len(rows)} images and labels verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    configure(args.dataset, args.output)
