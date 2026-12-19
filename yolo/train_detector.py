"""Fine-tune the three R550 classes and evaluate the held-out test set."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--epochs', type=int, default=32)
    parser.add_argument('--imgsz', type=int, default=512)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--no-amp', action='store_true')
    args = parser.parse_args()

    os.environ['OMP_NUM_THREADS'] = str(args.threads)
    os.environ['MKL_NUM_THREADS'] = str(args.threads)
    import torch
    import yaml
    from ultralytics import YOLO

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = yaml.safe_load(args.data.read_text(encoding='utf-8'))
    data['path'] = str(args.data.resolve().parent)
    absolute_data = output / 'runtime_data.yaml'
    absolute_data.write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
    actual_device = args.device if args.device != 'cpu' else 'cpu'
    print('Data, classes, device:', data['path'], data['names'], actual_device, flush=True)

    detector = YOLO(str(args.model.resolve()))
    detector.train(
        data=str(absolute_data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=actual_device, workers=0, project=str(output), name='train', exist_ok=True,
        freeze=8, seed=42, patience=12, optimizer='AdamW', lr0=0.001, lrf=0.1,
        mosaic=0.45, close_mosaic=8, degrees=8, scale=0.40, translate=0.12,
        fliplr=0.5, hsv_s=0.45, hsv_v=0.30,
        amp=actual_device != 'cpu' and not args.no_amp, verbose=True,
    )
    best = output / 'train' / 'weights' / 'best.pt'
    trained = YOLO(str(best))
    metrics = trained.val(
        data=str(absolute_data), split='test', batch=args.batch, imgsz=args.imgsz, device=actual_device,
        workers=0, project=str(output), name='heldout', exist_ok=True, plots=True, verbose=True,
    )
    per_class = {}
    for index, cls in enumerate(metrics.box.ap_class_index):
        p, r, ap50, ap = metrics.box.class_result(index)
        per_class[trained.names[int(cls)]] = dict(precision=float(p), recall=float(r), map50=float(ap50), map50_95=float(ap))
    summary = {
        'weights': str(best), 'device': actual_device, 'imgsz': args.imgsz, 'epochs_requested': args.epochs,
        'overall': {'precision': float(metrics.box.mp), 'recall': float(metrics.box.mr),
                    'map50': float(metrics.box.map50), 'map50_95': float(metrics.box.map)},
        'per_class': per_class, 'names': trained.names,
    }
    (output / 'test_metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
