"""Pinned CLIP input-budget sensitivity; default reads a saved report offline."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np

from .coco import load_manifest, sha256_file
from .encoders import cosine_similarity_matrix
from .evaluate import evaluate_bidirectional, flatten_metrics
from .real_retrieval import MODEL_ID, MODEL_REVISION

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / 'input_budget_results.json'
FROZEN_MANIFEST_SHA256 = 'c2ec67e58e413dc78dad1d11d8fde32f4ab0d580b139d8e350ff90239fd6d028'
CONDITIONS = {
    'native_224': {'side': 224, 'detail_side': 224},
    'reduced_160': {'side': 160, 'detail_side': 160},
    'reduced_96': {'side': 96, 'detail_side': 96},
    'detail_96_at_224': {'side': 224, 'detail_side': 96},
}


def visual_positions(side, patch_size=32):
    if any(type(x) is not int or x <= 0 for x in (side, patch_size)) or side % patch_size:
        raise ValueError('positive integer side divisible by patch size required')
    return (side // patch_size)**2 + 1  # Includes the class position.


def array_sha(values):
    values = np.ascontiguousarray(values)
    h = hashlib.sha256(str((values.dtype.str, values.shape)).encode())
    h.update(values.tobytes())
    return h.hexdigest()


def latency_summary(seconds):
    values = np.asarray(seconds, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('positive finite call times required')
    return {'calls': len(values), 'median_seconds': statistics.median(values),
            'p95_seconds': float(np.percentile(values, 95)), 'total_seconds': float(values.sum())}


def prepare_pixels(canonical, condition):
    """Same canonical normalized crop; resize before the actual vision forward."""
    import torch.nn.functional as F
    if condition not in CONDITIONS or tuple(canonical.shape[1:]) != (3, 224, 224):
        raise ValueError('known condition and canonical NCHW 224 crop required')
    cfg = CONDITIONS[condition]
    pixels = canonical
    if cfg['detail_side'] != 224:
        pixels = F.interpolate(pixels, size=(cfg['detail_side'],)*2, mode='bicubic',
                               align_corners=False, antialias=True)
    if cfg['side'] != cfg['detail_side']:
        pixels = F.interpolate(pixels, size=(cfg['side'],)*2, mode='bicubic',
                               align_corners=False, antialias=True)
    return pixels


def read_summary(report):
    if report.get('data_kind') != 'measured_clip_input_budget':
        raise ValueError('measured input-budget report required')
    if set(report['conditions']) != set(CONDITIONS):
        raise ValueError('all preregistered conditions required')
    result = {}
    for name, record in report['conditions'].items():
        expected = visual_positions(CONDITIONS[name]['side'])
        if record['observed_positions'] != expected:
            raise ValueError('observed and configured positions differ')
        if len(record['call_seconds']) != 150 or record['independent_images'] != 50:
            raise ValueError('expected 50 images x 3 measured passes')
        timing = latency_summary(record['call_seconds'])
        if timing != record['latency']:
            raise ValueError('saved latency summary differs from calls')
        result[name] = {'positions_including_cls': expected, 'latency': timing,
                        'metrics': record['metrics'], 'memory_after_measure': record['memory_after_measure']}
    return result


def combine_reports(paths):
    reports = [json.loads(Path(p).read_text()) for p in paths]
    by_name = {r['condition']: r for r in reports}
    if len(by_name) != len(reports) or set(by_name) != set(CONDITIONS):
        raise ValueError('exactly one report per registered condition required')
    first = by_name['native_224']
    for name, record in by_name.items():
        for field in ('manifest_sha256', 'implementation_sha256', 'model', 'environment', 'image_ids', 'text_features_sha256',
                      'canonical_pixels_sha256', 'contract'):
            if record[field] != first[field]:
                raise ValueError(f'incompatible report: {name} {field}')
        for field in ('cpu_model', 'platform', 'process_affinity'):
            if record['host'][field] != first['host'][field]:
                raise ValueError(f'host mismatch: {field}')
    result = {'data_kind': 'measured_clip_input_budget',
              'model': first['model'], 'environment': first['environment'],
              'manifest_sha256': first['manifest_sha256'], 'image_ids': first['image_ids'],
              'contract': first['contract'],
              'conditions': {name: by_name[name] for name in CONDITIONS},
              'source_reports_sha256': {name: sha256_file(p) for name, p in
                                       ((json.loads(Path(p).read_text())['condition'], p) for p in paths)}}
    read_summary(result)
    return result


def run_condition(args):
    # The benchmark is intentionally explicit; no downloads in this entry point.
    if args.condition not in CONDITIONS or args.model_path is None or args.model_path.name != MODEL_REVISION:
        raise ValueError('choose a registered condition and pinned local snapshot')
    if args.output_dir is None or args.output_dir.exists():
        raise ValueError('use a new output directory; existing results are never overwritten')
    if sha256_file(args.manifest) != FROZEN_MANIFEST_SHA256:
        raise ValueError('use the original frozen COCO gallery, not a newly selected subset')
    manifest, paths, captions, relevance = load_manifest(args.manifest, args.images_dir)
    if len(paths) != 50 or len(captions) != 250:
        raise ValueError('this preregistered diagnostic uses the original 50/250 gallery')
    from .workstation_benchmark import process_memory, system_metadata
    host = system_metadata()
    before_import = process_memory()
    import platform
    import torch
    import transformers
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    model = CLIPModel.from_pretrained(args.model_path, local_files_only=True,
        use_safetensors=True, dtype=torch.float32, attn_implementation='eager').eval()
    processor = CLIPProcessor.from_pretrained(args.model_path, local_files_only=True, use_fast=False)
    if model.config.vision_config.patch_size != 32 or model.config.vision_config.image_size != 224:
        raise ValueError('expected ViT-B/32 with native side 224')
    memory_after_load = process_memory()
    start = time.perf_counter()
    canonical = []
    for path in paths:
        with Image.open(path) as image:
            canonical.append(processor(images=image.convert('RGB'), return_tensors='pt')['pixel_values'])
    canonical = torch.cat(canonical)
    pixels = prepare_pixels(canonical, args.condition)
    preprocessing_seconds = time.perf_counter() - start
    side = CONDITIONS[args.condition]['side']
    positions = visual_positions(side)
    interpolate = side != 224
    text_features = []
    with torch.inference_mode():
        for offset in range(0, len(captions), 8):
            inputs = processor(text=captions[offset:offset+8], padding=True, truncation=False, return_tensors='pt')
            if inputs['input_ids'].shape[1] > model.config.text_config.max_position_embeddings:
                raise ValueError('do not silently truncate captions')
            output = model.get_text_features(**inputs)
            output = getattr(output, 'pooler_output', output)
            text_features.append(output.cpu().numpy().copy())
    text_features = np.concatenate(text_features)
    observed = []
    def capture_shape(module, inputs, output):
        observed.append(tuple(output.shape))
    handle = model.vision_model.embeddings.register_forward_hook(capture_shape)
    def image_forward(index):
        start_count = len(observed)
        output = model.get_image_features(pixel_values=pixels[index:index+1],
                                         interpolate_pos_encoding=interpolate)
        if len(observed) != start_count+1 or observed[-1] != (1, positions, model.config.vision_config.hidden_size):
            raise ValueError('actual vision embedding shape differs from configured budget')
        return getattr(output, 'pooler_output', output)
    records, features = [], []
    max_repeated_difference = 0.0
    with torch.inference_mode():
        for _ in range(2):
            image_forward(0)
        after_warmup = process_memory()
        for repetition in range(3):
            for index in range(len(paths)):
                start = time.perf_counter()
                feature = image_forward(index)
                seconds = time.perf_counter() - start
                vector = feature.cpu().numpy().copy()
                if vector.shape != (1, model.config.projection_dim) or not np.isfinite(vector).all():
                    raise ValueError('invalid projected image features')
                if repetition == 0:
                    features.append(vector)
                else:
                    max_repeated_difference = max(max_repeated_difference,
                        float(np.max(np.abs(vector-features[index]))))
                records.append({'image_id': manifest['images'][index]['id'], 'repeat': repetition,
                                'seconds': seconds})
            print(args.condition, 'completed measured pass', repetition+1, flush=True)
    after_measure = process_memory()
    handle.remove()
    features = np.concatenate(features)
    scores = cosine_similarity_matrix(features, text_features)
    ranked = evaluate_bidirectional(scores, relevance)
    args.output_dir.mkdir(parents=True)
    feature_path = args.output_dir/'features.npz'
    np.savez_compressed(feature_path, images=features, texts=text_features, scores=scores, relevance=relevance)
    call_seconds = [row['seconds'] for row in records]
    report = {
        'condition': args.condition, 'data_kind': 'measured_clip_input_budget_condition',
        'implementation_sha256': sha256_file(Path(__file__)),
        'manifest_sha256': sha256_file(args.manifest), 'annotation_sha256': manifest['annotation_sha256'],
        'image_ids': [r['id'] for r in manifest['images']], 'independent_images': len(paths),
        'caption_count': len(captions), 'model': {'id': MODEL_ID, 'revision': MODEL_REVISION,
          'weights_sha256': sha256_file(args.model_path/'model.safetensors'),
          'config_sha256': sha256_file(args.model_path/'config.json'),
          'processor_sha256': sha256_file(args.model_path/'preprocessor_config.json'),
          'device': 'cpu', 'dtype': 'float32', 'attention': 'eager'},
        'environment': {'python': platform.python_version(), 'numpy': np.__version__,
          'torch': torch.__version__, 'transformers': transformers.__version__,
          'pillow': Image.__version__, 'threads': torch.get_num_threads(),
          'interop_threads': torch.get_num_interop_threads()},
        'host': host,
        'contract': {'conditions': CONDITIONS, 'seed': 42, 'warmup_calls': 2, 'measured_passes': 3,
          'batch_size': 1, 'text_batch_size': 8, 'preprocessing':
          'same checkpoint RGB resize/center crop/normalize at 224; normalized tensor bicubic antialias resize',
          'timing': 'vision get_image_features and shape hook only; excludes preprocessing, text encoding, load, metrics and IO',
          'memory': 'Linux process RSS; VmHWM is lifetime peak, not request peak or VRAM',
          'evaluation': 'all frozen 50/250 gallery captions; no training, selection or adoption threshold',
          'limits': 'lower resolution also interpolates pretrained positions; no LLM context or generation measured'},
        'observed_positions': positions, 'shape_hook_calls': len(observed),
        'input_shape': list(pixels.shape[1:]), 'input_tensor_bytes_per_image': pixels[0].numel()*pixels.element_size(),
        'canonical_pixels_sha256': array_sha(canonical.numpy()), 'pixels_sha256': array_sha(pixels.numpy()),
        'text_features_sha256': array_sha(text_features), 'features_sha256': sha256_file(feature_path),
        'preprocessing_seconds': preprocessing_seconds, 'interpolate_pos_encoding': interpolate,
        'max_repeated_feature_difference': max_repeated_difference, 'metrics': flatten_metrics(ranked),
        'first_relevant_ranks': {name: row.first_relevant_ranks.tolist() for name, row in ranked.items()},
        'memory_before_model_import': before_import, 'memory_after_load': memory_after_load,
        'memory_after_warmup': after_warmup, 'memory_after_measure': after_measure,
        'calls': records, 'call_seconds': call_seconds, 'latency': latency_summary(call_seconds),
    }
    (args.output_dir/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'condition': args.condition, 'positions': positions, 'latency': report['latency'],
                      'metrics': report['metrics']}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-model', action='store_true')
    parser.add_argument('--condition', choices=CONDITIONS)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--manifest', type=Path, default=HERE/'outputs/coco_manifest.json')
    parser.add_argument('--images-dir', type=Path, default=HERE.parents[1]/'data/external/coco/val2017')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--report', type=Path, default=REFERENCE)
    args = parser.parse_args()
    if args.run_model:
        run_condition(args)
    else:
        print(json.dumps(read_summary(json.loads(args.report.read_text())), indent=2))


if __name__ == '__main__':
    main()
