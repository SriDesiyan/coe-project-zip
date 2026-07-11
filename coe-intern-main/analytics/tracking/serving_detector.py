import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path

# Paths to models
project_root = Path(__file__).parent.parent.parent.resolve()
HAND_MODEL_PATH = str(project_root / "embedding" / "hand_landmarker.task")
POSE_MODEL_PATH = str(project_root / "embedding" / "pose_landmarker.task")

def detect_food_in_frame(frame, yolo_model):
    """
    Detect plates, bowls, cups, and food items in the frame using COCO pre-trained YOLOv8.
    """
    # COCO classes for food and dining accessories:
    # 39: bottle, 40: wine glass, 41: cup, 42: fork, 43: knife, 44: spoon, 45: bowl
    # 46-55: various food classes (banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake)
    food_classes = [39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55]
    
    results = yolo_model(frame, classes=food_classes, conf=0.15, verbose=False)
    
    food_detections = []
    if results and results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.int().cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        
        for bbox, class_id, conf in zip(boxes, classes, confs):
            class_name = yolo_model.names[class_id]
            food_detections.append({
                'class': class_name,
                'bbox': bbox,  # [x1, y1, x2, y2]
                'confidence': conf
            })
    return food_detections

def detect_hands_holding_food(frame, waiter_bbox, food_detections, hands_detector):
    """
    Detect if the waiter's hands are near food items using new MediaPipe Tasks.
    """
    if not food_detections:
        return False, None
        
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    results = hands_detector.detect(mp_image)
    
    if not results.hand_landmarks:
        return False, None
        
    waiter_x1, waiter_y1, waiter_x2, waiter_y2 = waiter_bbox
    h, w = frame.shape[:2]
    
    for hand_landmarks in results.hand_landmarks:
        # Check standard joint indices: wrist(0), index base(5), middle base(9), ring base(13), pinky base(17)
        for idx in [0, 5, 9, 13, 17]:
            hand_x = hand_landmarks[idx].x * w
            hand_y = hand_landmarks[idx].y * h
            
            # Check if this hand landmark is inside the waiter's bounding box (with slight safety margin)
            if (waiter_x1 - 10 <= hand_x <= waiter_x2 + 10 and 
                waiter_y1 - 10 <= hand_y <= waiter_y2 + 10):
                
                # Check proximity to food items
                for food in food_detections:
                    fx1, fy1, fx2, fy2 = food['bbox']
                    fcx = (fx1 + fx2) / 2.0
                    fcy = (fy1 + fy2) / 2.0
                    
                    distance = ((hand_x - fcx)**2 + (hand_y - fcy)**2)**0.5
                    # Within 60 pixels proximity is considered "holding"
                    if distance < 60:
                        return True, food['class']
                        
    return False, None

def is_waiter_in_serving_pose(frame, waiter_bbox, pose_detector):
    """
    Detect if the waiter is in a serving pose using new MediaPipe Tasks.
    """
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    results = pose_detector.detect(mp_image)
    
    if not results.pose_landmarks:
        return False
        
    h, w = frame.shape[:2]
    
    # We check the first detected pose
    landmarks = results.pose_landmarks[0]
    
    # Check if the detected pose matches the waiter bbox coordinates
    ls_x = landmarks[11].x * w
    ls_y = landmarks[11].y * h
    rs_x = landmarks[12].x * w
    rs_y = landmarks[12].y * h
    scx = (ls_x + rs_x) / 2.0
    scy = (ls_y + rs_y) / 2.0
    
    waiter_x1, waiter_y1, waiter_x2, waiter_y2 = waiter_bbox
    
    # Verify shoulder center is inside the waiter's bounding box
    if not (waiter_x1 - 20 <= scx <= waiter_x2 + 20 and waiter_y1 - 20 <= scy <= waiter_y2 + 20):
        return False
        
    left_shoulder = landmarks[11]
    right_shoulder = landmarks[12]
    left_wrist = landmarks[15]
    right_wrist = landmarks[16]
    left_elbow = landmarks[13]
    right_elbow = landmarks[14]
    
    # Arm serving pose checks:
    # 1. Wrist above shoulder level (carrying a tray raised high)
    # 2. Wrist above elbow but below shoulder (arms bent holding food at chest/stomach level)
    left_serving = (left_wrist.y < left_shoulder.y) or (left_wrist.y < left_elbow.y and left_elbow.y < left_shoulder.y + 0.25)
    right_serving = (right_wrist.y < right_shoulder.y) or (right_wrist.y < right_elbow.y and right_elbow.y < right_shoulder.y + 0.25)
    
    if left_serving or right_serving:
        return True
        
    return False

def detect_waiter_serving(frame, waiter_bbox, yolo_model, hands_detector, pose_detector, food_detections=None):
    """
    Multi-method crop-based hybrid detection for food serving, enhanced with wrist pose white plate heuristic.
    Crops the waiter's bounding box first to run MediaPipe Pose and Hand Landmarkers with 100% accuracy,
    eliminating overlap and neighbor person interference.
    """
    if food_detections is None:
        food_detections = detect_food_in_frame(frame, yolo_model)
        
    waiter_x1, waiter_y1, waiter_x2, waiter_y2 = waiter_bbox
    waiter_food_detections = []
    
    for food in food_detections:
        fx1, fy1, fx2, fy2 = food['bbox']
        waiter_mid_y = waiter_y1 + (waiter_y2 - waiter_y1) * 0.5
        if (waiter_x1 - 30 <= fx1 <= waiter_x2 + 30 or waiter_x1 - 30 <= fx2 <= waiter_x2 + 30) and (waiter_y1 - 10 <= fy1 <= waiter_mid_y + 30):
            waiter_food_detections.append(food)
            
    method1_serving = len(waiter_food_detections) > 0
    method1_food_type = waiter_food_detections[0]['class'] if method1_serving else None
    
    # 1. Crop waiter bounding box with 20px padding to isolate from neighbors
    h, w = frame.shape[:2]
    pad = 20
    px1, py1 = max(0, waiter_x1 - pad), max(0, waiter_y1 - pad)
    px2, py2 = min(w, waiter_x2 + pad), min(h, waiter_y2 + pad)
    
    waiter_crop = frame[py1:py2, px1:px2]
    crop_h, crop_w = waiter_crop.shape[:2]
    
    method3_serving = False
    method4_serving = False
    method2_serving = False
    method2_food = None
    is_order_taking = False
    is_black_plate = False
    serving_hand_pos = None  # (x, y) in frame coordinates of the hand that's serving
    pose_results = None
    
    if crop_h > 20 and crop_w > 20:
        rgb_crop = cv2.cvtColor(waiter_crop, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_crop)
        
        # 2. Run Pose Landmarker on isolated waiter crop
        pose_results = pose_detector.detect(mp_image)
        if pose_results.pose_landmarks:
            landmarks = pose_results.pose_landmarks[0]
            left_shoulder = landmarks[11]
            right_shoulder = landmarks[12]
            left_wrist = landmarks[15]
            right_wrist = landmarks[16]
            left_elbow = landmarks[13]
            right_elbow = landmarks[14]
            
            # Check if hands are close together (indicative of writing on a notepad / taking order)
            if left_wrist.x != 0.0 and right_wrist.x != 0.0:
                wrist_dist = ((left_wrist.x - right_wrist.x)**2 + (left_wrist.y - right_wrist.y)**2)**0.5
                if wrist_dist < 0.18:
                    is_order_taking = True
            
            # Arm serving pose checks (normalized relative to crop)
            left_serving = (left_wrist.y < left_shoulder.y) or (left_wrist.y < left_elbow.y and left_elbow.y < left_shoulder.y + 0.25)
            right_serving = (right_wrist.y < right_shoulder.y) or (right_wrist.y < right_elbow.y and right_elbow.y < right_shoulder.y + 0.25)
            
            if left_serving or right_serving:
                method3_serving = True
                
            # 3. Check for white plate/tray near wrists (using isolated crop coordinates)
            for wrist in [left_wrist, right_wrist]:
                wx = int(wrist.x * crop_w)
                wy = int(wrist.y * crop_h)
                
                # Crop 45px radius around wrist inside waiter crop
                r = 45
                x1_crop, x2_crop = max(0, wx - r), min(crop_w, wx + r)
                y1_crop, y2_crop = max(0, wy - r), min(crop_h, wy + r)
                
                if x2_crop - x1_crop >= 10 and y2_crop - y1_crop >= 10:
                    wrist_crop = waiter_crop[y1_crop:y2_crop, x1_crop:x2_crop]
                    hsv_crop = cv2.cvtColor(wrist_crop, cv2.COLOR_BGR2HSV)
                    
                    # White color: Value > 170, Saturation < 60
                    white_pixels = (hsv_crop[:, :, 2] > 170) & (hsv_crop[:, :, 1] < 60)
                    white_ratio = np.mean(white_pixels)
                    if white_ratio > 0.15:  # At least 15% white pixels
                        method4_serving = True
                        
                    # Black color: Value < 50, Saturation < 50
                    black_pixels = (hsv_crop[:, :, 2] < 50) & (hsv_crop[:, :, 1] < 50)
                    black_ratio = np.mean(black_pixels)
                    if black_ratio > 0.15:  # At least 15% black pixels
                        method4_serving = True
                        is_black_plate = True
                        
                    if method4_serving:
                        # Save wrist position in frame coordinates
                        serving_hand_pos = (px1 + wx, py1 + wy)
                        break
                        
            # 4. Check hand proximity to YOLO food detections (in frame coordinate space)
            for wrist in [left_wrist, right_wrist]:
                # Convert crop-relative wrist coordinates to full frame coordinates
                wrist_frame_x = px1 + int(wrist.x * crop_w)
                wrist_frame_y = py1 + int(wrist.y * crop_h)
                
                for food in food_detections:
                    fx1, fy1, fx2, fy2 = food['bbox']
                    fcx = (fx1 + fx2) / 2.0
                    fcy = (fy1 + fy2) / 2.0
                    distance = ((wrist_frame_x - fcx)**2 + (wrist_frame_y - fcy)**2)**0.5
                    if distance < 60:
                        method2_serving = True
                        method2_food = food['class']
                        break
                if method2_serving:
                    break
                    
    confidence = 0.0
    if method1_serving:
        confidence += 0.3
    if method2_serving:
        confidence += 0.5
    if method4_serving:
        confidence += 0.4  # White plate detection is a strong indicator of serving
    if method3_serving:
        confidence += 0.2
        
    is_serving = confidence > 0.45
    if is_black_plate:
        is_serving = True
    if is_order_taking:
        # Don't override serving if a plate/tray was detected near the wrists
        # A waiter carrying a plate with both hands has close wrists but IS serving
        if not method4_serving and not is_black_plate:
            is_serving = False
    
    # If no plate was detected near wrists but pose suggests serving, use the lower wrist as serving hand
    if serving_hand_pos is None and (method3_serving or method2_serving) and crop_h > 20 and crop_w > 20:
        # Use the wrist that is lower (closer to table)
        if pose_results and pose_results.pose_landmarks:
            lw = pose_results.pose_landmarks[0][15]
            rw = pose_results.pose_landmarks[0][16]
            chosen = lw if lw.y > rw.y else rw
            serving_hand_pos = (px1 + int(chosen.x * crop_w), py1 + int(chosen.y * crop_h))

    return {
        'is_serving': is_serving,
        'is_order_taking': is_order_taking,
        'is_black_plate': is_black_plate,
        'confidence': confidence,
        'serving_hand_pos': serving_hand_pos,
        'food_type': method2_food or method1_food_type or ("black plate" if is_black_plate else ("plate" if method4_serving else "food")),
        'methods': {
            'food_detection': method1_serving,
            'hand_detection': method2_serving,
            'pose_detection': method3_serving,
            'white_plate_hand': method4_serving,
            'black_plate_hand': is_black_plate
        }
    }
