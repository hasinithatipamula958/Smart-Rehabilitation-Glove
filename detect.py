from ultralytics import YOLO

# 1. Load the pre-trained YOLOv8 model 
# (Downloads 'yolov8n.pt' automatically from GitHub on the very first run)
model = YOLO("yolov8n.pt")

# 2. Run object detection on 'input.jpg'
results = model("input.jpg")

# 3. Process the results and calculate target grip aperture width for your Smart Rehab Glove
for result in results:
    boxes = result.boxes
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        width = x2 - x1
        height = y2 - y1
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        
        print(f"Detected: {label} | Width: {width:.1f}px | Height: {height:.1f}px")

    # 4. Save the output image with drawn bounding boxes
    result.save("output.jpg")

print("\nSuccess! Saved result as 'output.jpg'.")
