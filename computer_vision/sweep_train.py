import argparse
from ultralytics import YOLO
import wandb

parser = argparse.ArgumentParser()
parser.add_argument('--batch', type=int, default=16)
parser.add_argument('--epochs', type=int, default=10)
parser.add_argument('--lr0', type=float, default=0.01)
parser.add_argument('--momentum', type=float, default=0.9)
parser.add_argument('--weight_decay', type=float, default=0.005)
args = parser.parse_args()

# Initialize W&B
wandb.init(project="carla_yolo")

# Train the model
model = YOLO("yolov8m.pt")
results = model.train(
    data="./carla.yaml",
    epochs=args.epochs,
    imgsz=640,
    batch=args.batch,
    lr0=args.lr0,
    momentum=args.momentum,
    weight_decay=args.weight_decay,
    name="yolov8_sweep",
    project="carla_yolo",
)

# Finish W&B
wandb.finish()
