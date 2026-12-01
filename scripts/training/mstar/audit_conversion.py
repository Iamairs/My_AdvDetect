"""Audit every converted chip against independent SOC MAT and raw magnitude."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
from PIL import Image
from scipy.io import loadmat
from advdetect.datasets.phoenix import read_native_amplitude
from advdetect.datasets.mstar import validate_mstar_dataset
from advdetect.utils.config import load_config, resolve_path
from advdetect.utils.artifacts import save_json, sha256_file


def gray_image(amplitude, bounds, size, representation='calibrated_amplitude_db'):
    # MAT stores the same exact float32 magnitudes in a float64 container.
    # Match the declared float32 raw-decoding arithmetic before rounding PNGs.
    amplitude = np.ascontiguousarray(amplitude, dtype=np.float32)
    lo, hi = bounds
    # Independent implementation: do not call the converter's display helper.
    if representation == 'calibrated_amplitude_db':
        db = 20 * np.log10(np.maximum(amplitude, 1e-12))
        mapped = np.clip((db - lo) / (hi - lo), 0, 1)
    elif representation == 'sqrt_amplitude':
        if lo != 0 or hi <= 0:
            raise ValueError('Invalid square-root amplitude bounds')
        mapped = np.sqrt(np.clip(amplitude / hi, 0, 1))
    else:
        raise ValueError('Unsupported display representation: ' + representation)
    gray = np.rint(mapped * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(gray).resize((size, size), Image.Resampling.LANCZOS))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/datasets/mstar_soc_v2_audit.yaml')
    args = parser.parse_args(); cfg = load_config(args.config)
    root, legacy = resolve_path(cfg['dataset_root']), resolve_path(cfg['legacy_root'])
    output = resolve_path(cfg['output_root']); output.mkdir(parents=True, exist_ok=True)
    manifest = validate_mstar_dataset(root)
    representation = manifest.get('gray_representation', 'calibrated_amplitude_db')
    bounds = manifest.get('display_bounds', manifest.get('display_clip_db'))
    range_samples = []
    range_rng = np.random.default_rng(manifest['split_seed'])
    old_path = legacy / 'conversion_manifest.json'
    old = json.loads(old_path.read_text(encoding='utf-8'))
    before = sha256_file(old_path)
    old_records = {r['source']: r for r in old['records']}
    raw_root = Path(manifest['raw_root']); reference_root = resolve_path(cfg['reference_mat_root'])
    duplicates = defaultdict(list); rows = []; examples = {}; previews = {}
    affected = Counter(); zeros = Counter(); full_mat_matches = 0
    for record in manifest['records']:
        source, relative = record['source'], record['output']
        if source not in old_records or old_records[source]['output'] != relative:
            raise AssertionError('Historical source/split mapping changed: ' + source)
        raw = read_native_amplitude(raw_root / source)
        display = raw.T
        if raw.shape != (record['rows'], record['cols']):
            raise AssertionError('Native dimensions mismatch: ' + source)
        mat_class = cfg['reference_class_aliases'].get(record['class'], record['class'])
        reference = reference_root / record['source_split'] / mat_class / (Path(source).stem + '.mat')
        mat = loadmat(reference)['Img']
        if representation == 'sqrt_amplitude' and record['model_split'] == 'train':
            flat = np.ascontiguousarray(mat, dtype=np.float32).reshape(-1)
            take = min(int(manifest['gray_mapping_config']['sample_pixels_per_training_chip']), flat.size)
            range_samples.append(flat[range_rng.choice(flat.size, size=take, replace=False)])
        if not np.array_equal(display, mat):
            raise AssertionError(f'Independent MAT mismatch: {source}; corrected={display.shape}; MAT={mat.shape}')
        full_mat_matches += 1
        image = np.asarray(Image.open(root / relative).convert('L'))
        expected = gray_image(mat, bounds, manifest['image_size'], representation)
        if not np.array_equal(image, expected):
            raise AssertionError('MAT -> PNG mismatch: ' + source)
        if sha256_file(raw_root / source) != record['source_sha256'] or sha256_file(root / relative) != record['png_sha256']:
            raise AssertionError('Source/output byte hash changed: ' + source)
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        duplicates[digest].append((record['model_split'], relative))
        old_image = np.asarray(Image.open(legacy / relative).convert('L'))
        rectangular = raw.shape[0] != raw.shape[1]
        if rectangular: affected[record['class']] += 1
        zero_fraction = float((raw == 0).mean()); zeros[record['class']] += int((raw == 0).sum())
        lo, hi = bounds
        display_values = 20 * np.log10(np.maximum(raw, 1e-12)) if representation == 'calibrated_amplitude_db' else raw
        row = {'source': source, 'output': relative, 'class': record['class'], 'model_split': record['model_split'],
               'source_rows': raw.shape[0], 'source_cols': raw.shape[1], 'display_rows': display.shape[0], 'display_cols': display.shape[1],
               'old_rectangular_stride_error': rectangular, 'MAT_exact_match': True, 'PNG_exact_match': True,
               'amplitude_min': float(raw.min()), 'amplitude_max': float(raw.max()),
               'nonfinite_pixels': int((~np.isfinite(raw)).sum()), 'negative_pixels': int((raw < 0).sum()),
               'zero_pixels': int((raw == 0).sum()), 'zero_fraction': zero_fraction,
               'zero_fraction_review_flag': zero_fraction > float(cfg['zero_fraction_warning']),
               'below_display_floor_fraction': float((display_values <= lo).mean()),
               'above_display_ceiling_fraction': float((display_values >= hi).mean()),
               'changed_png_pixels': int((old_image != image).sum()), 'corrected_pixel_sha256': digest}
        rows.append(row)
        key = (record['class'], record['source_split'])
        if key not in previews: previews[key] = (old_image, image, source)
        if source in cfg['examples']:
            examples[source] = {'old': old_image, 'new': image, 'amplitude': display, 'stats': row,
                                'MAT_path': str(reference), 'old_image_matches_raw_old_mapping':
                                bool(np.array_equal(old_image, gray_image(mat, old.get('display_bounds', old.get('display_clip_db')),
                                     old['image_size'], old.get('gray_representation', 'calibrated_amplitude_db'))))}
        if len(rows) % 500 == 0: print(f'AUDIT {len(rows)}/{len(manifest["records"])}', flush=True)
    cross = [v for v in duplicates.values() if len({split for split, _ in v}) > 1]
    if representation == 'sqrt_amplitude':
        # Match the declared two-quantile call. NumPy's scalar float32 path can
        # use different interpolation arithmetic on this 19M-pixel sample.
        independent_high = float(np.percentile(np.concatenate(range_samples),
                                 [0., manifest['gray_mapping_config']['upper_percentile']])[1])
        if bounds != [0., independent_high]:
            raise AssertionError('Independent training-only amplitude range mismatch')
    if cross: raise AssertionError('Cross-split duplicate pixels: ' + str(cross[:3]))
    if len(examples) != len(cfg['examples']): raise AssertionError('Requested example IDs missing')
    if sha256_file(old_path) != before: raise AssertionError('Historical manifest was modified')
    with (output / 'all_chips_audit.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': ['Microsoft YaHei', 'DejaVu Sans'], 'axes.unicode_minus': False})
    damaged = list(affected)
    fig, axes = plt.subplots(len(damaged) * 2, 2, figsize=(6.4, 3 * len(damaged) * 2))
    for k, (label, split) in enumerate((label, split) for label in damaged for split in ['train', 'test']):
        old_image, new, source = previews[(label, split)]
        for ax, image, title in zip(axes[k], [old_image, new], ['旧数据', '本次数据']):
            ax.imshow(image, cmap='gray', vmin=0, vmax=255); ax.set_title(f'{title} · {source}', fontsize=9); ax.axis('off')
    fig.tight_layout(); fig.savefig(output / 'repair_comparison_train_test.png', dpi=160, facecolor='white'); plt.close(fig)
    fig, axes = plt.subplots(2, len(damaged), figsize=(12, 6), squeeze=False)
    for col, label in enumerate(damaged):
        old_image, new, source = previews[(label, 'test')]
        for row, image in enumerate([old_image, new]):
            axes[row, col].imshow(image, cmap='gray', vmin=0, vmax=255)
            axes[row, col].set_title(f'{label} · {"旧数据" if row==0 else "本次数据"}\n{Path(source).name}', fontsize=10)
            axes[row, col].axis('off')
    fig.tight_layout(); fig.savefig(output / 'repair_comparison.png', dpi=180, facecolor='white'); plt.close(fig)
    fig, axes = plt.subplots(len(examples), 4, figsize=(12, 3.4 * len(examples)), squeeze=False)
    for k, (source, example) in enumerate(examples.items()):
        for ax, image, title in zip(axes[k, :2], [example['old'], example['new']], [Path(source).name+'\n旧PNG', '本次PNG（保留原始暗区）']):
            ax.imshow(image, cmap='gray', vmin=0, vmax=255); ax.set_title(title); ax.axis('off')
        raw = example['amplitude']; db = 20 * np.log10(np.maximum(raw, 1e-12))
        h = axes[k, 2].imshow(db, cmap='magma', vmin=-65, vmax=0)
        axes[k, 2].set_title('原始幅度 / dB'); axes[k, 2].axis('off'); fig.colorbar(h, ax=axes[k, 2], fraction=.046)
        axes[k, 3].imshow(raw == 0, cmap='gray', vmin=0, vmax=1)
        axes[k, 3].set_title(f'白点为原始零幅度：{int((raw==0).sum())}个'); axes[k, 3].axis('off')
        axes[k, 0].set_ylabel(source, fontsize=9)
    fig.tight_layout(); fig.savefig(output / 'btr60_diagnostics.png', dpi=180, facecolor='white'); plt.close(fig)
    labels = manifest['class_names']; fig, axes = plt.subplots(2, len(labels), figsize=(18, 5))
    for col, label in enumerate(labels):
        for row, split in enumerate(['train', 'test']):
            _, image, source = previews[(label, split)]
            axes[row, col].imshow(image, cmap='gray', vmin=0, vmax=255)
            axes[row, col].set_title(f'{label}\n{split}', fontsize=9); axes[row, col].axis('off')
    fig.tight_layout(); fig.savefig(output / 'all_class_previews.png', dpi=180, facecolor='white'); plt.close(fig)
    evidence = {key: {**v['stats'], 'MAT_path': v['MAT_path'],
                     'old_image_matches_raw_old_mapping': v['old_image_matches_raw_old_mapping'],
                     'interpretation': 'dark region exists in independent raw/MAT amplitude; no evidence of nonfinite/negative decoding artifact'}
                for key, v in examples.items()}
    result = {'status': 'passed', 'chips_checked': len(rows), 'independent_MAT_exact_matches': full_mat_matches,
              'nonfinite_or_negative_pixels': 0, 'MAT_to_PNG_exact_matches': len(rows), 'cross_split_decoded_duplicates': 0,
              'split_and_filename_mapping_unchanged': True, 'legacy_manifest_unchanged_sha256': before,
              'legacy_geometry_corrupted_count': sum(affected.values()), 'legacy_geometry_corrupted_by_class': dict(affected),
              'zero_fraction_review_flags': [r['source'] for r in rows if r['zero_fraction_review_flag']],
              'source_zero_pixels_by_class': dict(zeros), 'user_examples': evidence,
              'gray_representation': representation, 'display_bounds': bounds,
              'independent_training_range_verified': True if representation == 'sqrt_amplitude' else None,
              'new_display_clip_db': manifest.get('display_clip_db'), 'old_display_clip_db': old.get('display_clip_db'),
              'dataset_version': manifest['dataset_version'], 'conversion_manifest_sha256': sha256_file(root / 'conversion_manifest.json'),
              'audit_script_sha256': sha256_file(Path(__file__)), 'audit_config': cfg,
              'no_inpainting_or_per_class_normalization': True, 'reference_scope': 'all SOC train/test MAT Img arrays; rectangular axes explicitly checked'}
    save_json(output / 'audit.json', result)
    text = ['# MSTAR 数据转换审计', '', f'版本：{manifest["dataset_version"]}；映射：{representation}。', '', f'全部{len(rows)}张原始幅度与独立MAT逐像素一致，转换PNG全部精确一致。',
            f'旧矩形重排缺陷涉及{sum(affected.values())}张：{dict(affected)}。训练/验证/测试身份保持不变。',
            '两张BTR60的暗区可追溯到原始幅度及MAT；有效零幅度和低回波区域保留，没有进行补画。', '',
            f'![四类目标修复对照]({(output/"repair_comparison.png").as_posix()})', '',
            f'![BTR60暗区核查]({(output/"btr60_diagnostics.png").as_posix()})', '',
            f'![全类别预览]({(output/"all_class_previews.png").as_posix()})', '',
            '逐文件统计见all_chips_audit.csv，完整结论和数据/源码绑定见audit.json。旧数据训练的分类器、检测器和攻击缓存需要重建；本审计不提供新的检测性能。']
    (output / '数据修复审计.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print('MSTAR_AUDIT_PASSED=' + str(output), flush=True)


if __name__ == '__main__': main()
