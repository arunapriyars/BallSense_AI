# 🏐 Custom Fine-Tuning Plan: Blue/Yellow Volleyball Detection with YOLOv8n

> [!NOTE]
> **Why Fine-Tune?**
> COCO Class `32` (`sports ball`) is trained on generic balls (baseballs, soccer balls, basketballs). A specific multi-colored ball (e.g. blue/yellow volleyball) in indoor/dim lighting can experience confidence drop-outs under standard COCO weights. Fine-tuning YOLOv8n on a small targeted dataset achieves **95%+ detection stability** and **> 0.85 confidence scores**.

---

## 1. Dataset Collection Strategy (~150 – 300 Images)

To ensure high accuracy across real hackathon demonstration environments, capture:

- **Varied Lighting**: Bright indoor, dim lighting, backlit, shadow conditions (50 images).
- **Distances**: Close-up (0.5m), mid-range (2m), far field (5m+) (50 images).
- **Motion Blur**: Fast movement, spinning, rolling on floor (50 images).
- **Background Contrast**: Held in hands, against wooden floor, against bright walls, partially occluded (50 images).
- **Camera Angles**: Frontal, top-down, side angle views (50 images).

---

## 2. Annotation & Labeling Workflow

- **Tools**: [Roboflow](https://roboflow.com/) (Recommended for rapid web annotation) or [Label Studio](https://labelstud.io/).
- **Class Label**: `volleyball` (Single class index `0`).
- **Bounding Box Rule**: Draw tight bounding boxes around the full outer perimeter of the ball.
- **Estimated Labeling Time**: 
  - ~20 - 30 seconds per image.
  - **Total Labeling Time for 250 images**: **1.5 to 2.5 hours**.

---

## 3. Dataset Split & Structure

```
volleyball_dataset/
│
├── dataset.yaml        # Dataset config file
├── train/
│   ├── images/         # 175 images (70%)
│   └── labels/         # 175 YOLO text files (.txt)
├── val/
│   ├── images/         # 50 images (20%)
│   └── labels/         # 50 YOLO text files (.txt)
└── test/
    ├── images/         # 25 images (10%)
    └── labels/         # 25 YOLO text files (.txt)
```

### Example `dataset.yaml` File:
```yaml
path: ./volleyball_dataset
train: train/images
val: val/images
test: test/images

nc: 1
names: ['volleyball']
```

---

## 4. Training Command (Ultralytics YOLOv8)

Run training on free Google Colab T4 GPU or local CPU:

```bash
# Install ultralytics if needed
pip install ultralytics

# Execute fine-tuning training command
yolo detect train \
  data=volleyball_dataset/dataset.yaml \
  model=yolov8n.pt \
  epochs=50 \
  imgsz=416 \
  batch=16 \
  name=volleyball_yolov8n
```

---

## 5. Estimated Training Time & Resource Costs

| Training Environment | Estimated Training Time (50 Epochs) | Cost |
| :--- | :--- | :--- |
| **Google Colab (Free T4 GPU)** | **10 - 15 minutes** | **Free** |
| **Local Laptop GPU (NVIDIA RTX)** | **5 - 8 minutes** | **Free** |
| **Local CPU (Intel i3 / i5)** | **1.5 - 2.5 hours** | **Free** |

---

## 6. Integration into BallSense AI

Once training completes, copy the generated `best.pt` file into `BallSense_AI/`:

```python
# In detector.py:
self.model = YOLO("best.pt")
# Target class becomes 0 ('volleyball') instead of 32
```

This single swap replaces the generic COCO detector with a custom high-precision blue/yellow volleyball detector while maintaining the rest of the CPU-optimized pipeline!
