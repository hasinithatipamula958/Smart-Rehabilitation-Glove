import cv2
import numpy as np
from ultralytics import YOLO

def run_live_rehab_vision(camera_id=0, focal_length=600.0, target_dist_mm=250.0):
    """
    Live Vision Pipeline for Smart Rehab Glove.
    Calculates spatial bounding box dimensions and pinhole camera projections (W_mm)
    to pre-shape finger joint setpoints before physical contact.
    """
    print("Initializing Vision System...")
    # Load model checkpoint
    model = YOLO("yolov8n.pt")

    # Connect to camera stream
    cap = cv2.VideoCapture(camera_id)
    
    # Enforce standard resolution (640x480) for high real-time FPS
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print(f"Error: Unable to access camera device index {camera_id}.")
        return

    print("Camera stream active! Click on the popup display window and press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame from video source.")
            break

        h_orig, w_orig, _ = frame.shape

        # Run direct prediction per frame (conf=0.35 ignores background noise, iou=0.45 eliminates duplicate boxes)
        results = model.predict(frame, conf=0.35, iou=0.45, verbose=False)

        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Extract normalized bounding box coordinates [x1, y1, x2, y2]
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                # Spatial pixel dimensions
                w_pixel = max(1.0, float(x2 - x1))
                h_pixel = max(1.0, float(y2 - y1))
                
                cls_id = int(box.cls[0])
                label = model.names[cls_id]

                # Physical Aperture Projection via Pinhole Geometry: W_mm = (W_pixel * Distance_mm) / Focal_Length
                w_mm = (w_pixel * target_dist_mm) / focal_length

                # Output parameters to terminal for motor controller serial forwarding
                print(f"Target: {label:12s} | W_pixel: {w_pixel:5.1f}px | Physical Aperture: {w_mm:5.1f}mm")

            # Draw bounding boxes and labels onto frame
            frame = result.plot()

        # Render display window
        cv2.imshow("Smart Rehab Glove - CNN Spatial Tracking Feed", frame)

        # Non-blocking keypress check for exit command
        # NOTE: Ensure the active video GUI window (not the terminal editor) is clicked before pressing 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Termination signal received. Closing video stream...")
            break

    # Release video capture hardware and safely close display windows
    cap.release()
    cv2.destroyAllWindows()
    print("Stream cleanly closed.")

if __name__ == "__main__":
    run_live_rehab_vision()