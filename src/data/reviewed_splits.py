"""Derive evaluation-only manifests after content review; preserve training and originals."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized(path):
    return str(path).replace('\\', '/')


def signature(pair):
    return tuple(sorted((pair[side + '_split'], normalized(pair[side])) for side in ('left', 'right')))


def build_reviewed(manifest_dir, audit_path, review_path, output):
    manifest_dir, output = Path(manifest_dir), Path(output)
    if output.exists():
        raise FileExistsError('Reviewed manifests already exist; no overwrite')
    audit = json.loads(Path(audit_path).read_text(encoding='utf-8'))
    review = json.loads(Path(review_path).read_text(encoding='utf-8'))
    if checksum(audit_path) != review['audit_sha256']:
        raise ValueError('Review belongs to another audit')
    pairs = list(audit['near_candidates_first_1000'])
    if len(pairs) != audit['near_candidate_count']:
        raise ValueError('Truncated candidate list cannot authorize a complete review')
    for group in audit['cross_split_exact']['decoded_rgb']:
        for left, right in itertools.combinations(group, 2):
            pairs.append({'left': left['path'], 'left_split': left['split'],
                          'right': right['path'], 'right_split': right['split']})
    decisions = {signature(item): item for item in review['decisions']}
    if len(decisions) != len(review['decisions']) or set(decisions) != {signature(p) for p in pairs}:
        raise ValueError('Every audited pair must have exactly one review decision')
    rows, memberships, removed = {}, {}, {'train': {}, 'validation': {}, 'test': {}}
    for split in removed:
        path = manifest_dir / f'{split}.csv'
        if checksum(path) != audit['manifest_sha256'][split]:
            raise ValueError('Manifest changed since the reviewed audit')
        with path.open(newline='', encoding='utf-8') as stream:
            rows[split] = list(csv.DictReader(stream))
        memberships[split] = {normalized(row['image_path']) for row in rows[split]}
    priority = {'train': 0, 'validation': 1, 'test': 2}
    for item in decisions.values():
        for side in ('left', 'right'):
            if normalized(item[side]) not in memberships[item[side + '_split']]:
                raise ValueError('Reviewed path is absent from the claimed partition')
        if item['decision'] == 'distinct_images':
            continue
        if item['decision'] != 'duplicate_or_same_scene':
            raise ValueError('Unknown content-review decision')
        left, right = item['left_split'], item['right_split']
        if left == right:
            raise ValueError('Expected cross-partition pairs')
        side = 'left' if priority[left] > priority[right] else 'right'
        removed[item[side + '_split']][normalized(item[side])] = item['reason']
    assert not removed['train']
    output.mkdir(parents=True, exist_ok=False)
    counts = {}
    for split, items in rows.items():
        kept = [row for row in items if normalized(row['image_path']) not in removed[split]]
        counts[split] = len(kept)
        with (output / f'{split}.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['image_path']); writer.writeheader(); writer.writerows(kept)
    with (output / 'excluded.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream); writer.writerow(['split', 'image_path', 'reason'])
        for split, items in removed.items():
            writer.writerows((split, path, reason) for path, reason in items.items())
    result = {'counts': counts, 'excluded': {split: len(items) for split, items in removed.items()},
              'source_manifest_sha256': audit['manifest_sha256'], 'audit_sha256': checksum(audit_path),
              'review_sha256': checksum(review_path),
              'manifest_sha256': {split: checksum(output / f'{split}.csv') for split in rows},
              'policy': 'Evaluation-only post-hoc content filtering, before observing test scores. '
                        'Training unchanged. Test is a filtered subset, not the complete official 5000-image benchmark.',
              'limitations': 'Existing selection used original validation. Review covers audited candidates only; '
                             'dHash radius 1 is not an exhaustive near-duplicate search.'}
    (output / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifests', default='data/processed/manifests')
    p.add_argument('--audit', default='reports/audit/duplicates_complete/summary.json')
    p.add_argument('--review', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    build_reviewed(a.manifests, a.audit, a.review, a.output)
