from ultralytics import YOLO

# ใช้โมเดล YOLO ที่เล็กสุด (หรือใช้ yolov8s.pt, yolov8m.pt ตามต้องการ)
model = YOLO("yolov8n.pt")

# เทรนโมเดล
model.train(
    data="dataset/data.yaml",
    epochs=120,
    patience=20,
    batch=4,
    imgsz=(608, 160),
    project="runs/train",
    name="number-digit-model-2.0",
    augment=True, 
)