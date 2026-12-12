import argparse
from ultralytics import settings

settings.update({
    'wandb': False,
    'clearml': False,
    'mlflow': False,
    'comet': False,
    'dvc': False,
    'neptune': False,
    'raytune': False,
})


from ultralytics.models.rtdetr.quadtree_train import QuadtreeRTDETR


def main():
    parser = argparse.ArgumentParser(description='Train Quadtree RT-DETR on cached SeaDronesSee tokens.')
    parser.add_argument('--model', type=str, default='ultralytics/cfg/models/RTDETR/rtdetr-quadtree.yaml')
    parser.add_argument('--data', type=str, default='ultralytics/cfg/datasets/seadronessee_cache.yaml')
    parser.add_argument('--epochs', type=int, default=72)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--lr0', type=float, default=2e-4)
    parser.add_argument('--lrf', type=float, default=0.01)
    parser.add_argument('--warmup-iters', type=int, default=1000, help='Note: warmup_epochs in this repo is iterations')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='0')
    parser.add_argument('--cache', type=str, default='False', help="Set 'ram' to cache all .pt files in RAM (~4.5GB)")
    parser.add_argument('--flipud', type=float, default=0.0, help='Vertical flip prob (0.2-0.5 useful for nadir UAV)')
    parser.add_argument('--project', type=str, default='runs/quadtree_rtdetr')
    parser.add_argument('--name', type=str, default='exp')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()

    model = QuadtreeRTDETR(args.model)
    cache_arg = False if args.cache.lower() == 'false' else args.cache

    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=640,                  # used only as coordinate normalization scale inside RTDETRValidator
        optimizer='AdamW',
        lr0=args.lr0,
        lrf=args.lrf,
        cos_lr=True,
        weight_decay=1e-4,
        warmup_epochs=args.warmup_iters,
        amp=False,                  # keep False (recommended for RT-DETR Hungarian matching stability)
        workers=args.workers,
        device=args.device,
        cache=cache_arg,
        fliplr=0.5,
        flipud=args.flipud,
        project=args.project,
        name=args.name,
        resume=args.resume,
    )


if __name__ == '__main__':
    main()
