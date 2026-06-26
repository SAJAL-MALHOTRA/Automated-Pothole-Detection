import cv2
import time
import os
from ultralytics import YOLO

# --- CONFIGURATION ---
# Make sure this matches your file name exactly!
model = YOLO('pothole.pt') 
video_path = "test_video.mov"
output_folder = "pothole_reports"

# 1. FORCE CREATE THE FOLDER
if not os.path.exists(output_folder):
    os.makedirs(output_folder)
    print(f"Created folder: {os.path.abspath(output_folder)}")
else:
    print(f" Saving to existing folder: {os.path.abspath(output_folder)}")

cap = cv2.VideoCapture(video_path)
last_report_time = 0 
cooldown_seconds = 2  # Reduced to 2 seconds for testing

print(" STARTING DEBUG MODE...")

while True:
    ret, frame = cap.read()
    if not ret: break

    # 2. DETECT WITH LOW CONFIDENCE (Catch everything)
    results = model(frame, conf=0.15) 
    annotated_frame = results[0].plot()

    # Get the number of potholes detected
    detection_count = len(results[0].boxes)

    if detection_count > 0:
        # Pothole found! Now check cooldown.
        current_time = time.time()
        time_since_last = current_time - last_report_time
        
        if time_since_last > cooldown_seconds:
            print(f" SAVING... (Found {detection_count} potholes)")
            
            # 3. SAVE THE IMAGE
            timestamp = time.strftime("%H-%M-%S")
            filename = f"{output_folder}/evidence_{timestamp}.jpg"
            
            success = cv2.imwrite(filename, frame)
            
            if success:
                print(f"SAVED: {filename}")
                last_report_time = current_time
            else:
                print(f" ERROR: Could not write file to {filename}")
        else:
            # We see it, but we are waiting
            print(f" Cooldown... ({int(cooldown_seconds - time_since_last)}s left)")

    # Show the video
    cv2.imshow('Debug Pothole View', annotated_frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()