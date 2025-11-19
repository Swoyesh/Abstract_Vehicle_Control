import cv2
from ultralytics import YOLO
import time
from typing import Dict, Any, Optional
import numpy as np
import json

class objectDetectionProcessor:
    def __init__(self, camera_id: int = 0, debug: bool = False):
        self.camera_id = camera_id
        self.debug = debug
        self.model = YOLO("yolov8n.pt")
        
        # Camera settings
        self.FOCAL_LENGTH = 1050
        self.STOP_DISTANCE = 0.2
        self.MAX_DISTANCE = 5.0
        self.MAX_PIXEL_WIDTH = 500
        self.AREA_RATIO_THRESHOLD = 0.25
        self.CENTER_THRESHOLD = 80  
        self.FAR_THRESHOLD = 150
        self.MAX_ATTEMPTS = 10
        self.MIN_CONFIDENCE = 0.3

        # Real-world widths of common objects (in meters)
        self.REAL_WIDTHS = {
            "person": 0.45,
            "man": 0.45,
            "the_man": 0.45, 
            
            # ELECTRONICS
            "laptop": 0.35, "cell phone": 0.075, "phone": 0.075, "keyboard": 0.45,
            "mouse": 0.065, "remote": 0.05, "tv": 1.0, "monitor": 0.50,
            
            # FURNITURE
            "chair": 0.50, "couch": 2.0, "sofa": 2.0, "bed": 1.5,
            "dining table": 1.5, "desk": 1.2, "table": 1.2, "bench": 1.2,
            "cabinet": 0.8, "shelf": 0.8,
            
            # KITCHEN & DINING
            "bottle": 0.07, "wine glass": 0.07, "cup": 0.08, "fork": 0.025,
            "knife": 0.025, "spoon": 0.04, "bowl": 0.15, "wine bottle": 0.075,
            
            # FRUITS & VEGETABLES
            "banana": 0.03, "apple": 0.08, "orange": 0.08, "broccoli": 0.15, "carrot": 0.03,
            
            # BAGS & ACCESSORIES
            "backpack": 0.35, "handbag": 0.30, "suitcase": 0.40, "umbrella": 0.05, "tie": 0.08,
            
            # BOOKS & STATIONERY
            "book": 0.15, "scissors": 0.08,
            
            # SPORTS
            "sports ball": 0.22, "tennis racket": 0.27, "baseball bat": 0.07,
            "baseball glove": 0.20, "skateboard": 0.20, "surfboard": 0.50,
            "frisbee": 0.27, "kite": 0.80,
            
            # VEHICLES
            "car": 1.8, "truck": 2.5, "bus": 2.5, "bicycle": 0.60,
            "motorcycle": 0.80, "motorbike": 0.70, "boat": 2.5,
            
            # ANIMALS
            "bird": 0.15, "cat": 0.25, "dog": 0.40, "horse": 0.60,
            "sheep": 0.40, "cow": 0.80, "elephant": 2.5, "bear": 1.0,
            
            # HOUSEHOLD
            "clock": 0.30, "vase": 0.20, "potted plant": 0.30, "teddy bear": 0.25,
            "hair drier": 0.20, "toothbrush": 0.02,
            
            # APPLIANCES
            "microwave": 0.50, "oven": 0.60, "toaster": 0.25, "sink": 0.50,
            "refrigerator": 0.80, "toilet": 0.40,
            
            # OUTDOOR
            "fire hydrant": 0.30, "stop sign": 0.75, "parking meter": 0.20,
            "traffic light": 0.30,
        }

    def _open_camera(self):
        """Open camera only when needed"""
        cap = cv2.VideoCapture(self.camera_id)
        if cap.isOpened():
            time.sleep(0.5)  # Camera warm-up
        return cap

    def process_tokens(self, parsed_plan: Dict[str, Any]) -> Dict[str, Any]:
        """
        Main function: Process 6-token structure and run object detection if needed
        FIXED: Correctly accesses nested plan structure
        
        Args:
            parsed_plan: Dictionary with structure:
                {
                "plan": [
                    {
                    "action": "...",
                    "direction": "...",
                    "distance": "...",
                    "duration": "...",
                    "speed": "...",
                    "destination": "..."
                    }
                ]
                }
        
        Returns:
            Updated parsed_plan with distance and direction filled (if needed)
        """   
        # Extract the first plan item (assuming single-step plans)
        if 'plan' not in parsed_plan or not parsed_plan['plan']:
            parsed_plan['detection_status'] = "Failed"
            parsed_plan['error'] = "No plan found in parsed_plan"
            return parsed_plan
        
        plan_item = parsed_plan['plan'][0]
        
        destination = plan_item.get("destination", "").lower().strip()
        distance = plan_item.get("distance", "").lower().strip()
        direction = plan_item.get("direction", "").lower().strip()
        
        if self.debug:
            print(f"\n{'='*50}")
            print(f"DEBUG: Processing tokens:")
            print(f"  destination: '{destination}'")
            print(f"  distance: '{distance}'")
            print(f"  direction: '{direction}'")
            print(f"{'='*50}\n")

        needs_detection = self.needs_object_detection(destination, distance, direction)

        if needs_detection == 1:
            if self.debug:
                print(f"🔍 Running object detection for '{destination}'")
            
            detection_result = self.detect_calculate(destination)

            if detection_result['found']:
                # Update the plan item with detected values
                plan_item['distance'] = str(detection_result['distance'])
                plan_item['direction'] = detection_result['direction']
                parsed_plan['detection_status'] = "Success"
                parsed_plan['detection_confidence'] = detection_result['confidence']

                if self.debug:
                    print(f"✅ Destination '{destination}' detected at {detection_result['distance']:.2f}m, direction: {detection_result['direction']}")
            else:
                parsed_plan['detection_status'] = "Failed"
                parsed_plan['error'] = f"Object '{destination}' not detected"

                if self.debug:
                    print(f"❌ Destination '{destination}' not detected after multiple attempts.")

        elif needs_detection == -1:
            parsed_plan['detection_status'] = "Not Required"
            if self.debug:
                print("ℹ️ Object detection not required for this command.")

        elif needs_detection == 0:
            parsed_plan['detection_status'] = "Failed"
            parsed_plan['error'] = f"Object '{destination}' width unknown"

            if self.debug:
                print(f"⚠️ Object '{destination}' width unknown")
                print(f"Available objects: {', '.join(list(self.REAL_WIDTHS.keys())[:15])}")

        return parsed_plan


    def needs_object_detection(self, destination: str, distance: str, direction: str) -> int:
        """
        Determine if object detection is needed based on tokens

        Args:
            destination: Destination token
            distance: Distance token
            direction: Direction token

        Returns:
            1: Detection needed
            -1: Detection not needed (already has values)
            0: Unknown object (no real width data)
        """
        # Normalize destination - remove underscores and convert to lowercase
        dest_normalized = destination.strip().lower().replace('_', ' ')
        
        # Remove common articles
        articles = ['the ', 'a ', 'an ']
        for article in articles:
            if dest_normalized.startswith(article):
                dest_normalized = dest_normalized[len(article):]
        
        # Synonym mapping
        synonym_map = {
            'man': 'person',
            'woman': 'person',
            'guy': 'person',
            'lady': 'person',
            'child': 'person',
            'kid': 'person',
            'boy': 'person',
            'girl': 'person',
            'people': 'person',
            'human': 'person',
            'cellphone': 'cell phone',
            'mobile': 'cell phone',
            'smartphone': 'cell phone',
            'television': 'tv',
            'telly': 'tv',
            'sofa': 'couch',
            'settee': 'couch',
        }
        
        if dest_normalized in synonym_map:
            dest_normalized = synonym_map[dest_normalized]
        
        # Check if we have width data for this object
        if dest_normalized in self.REAL_WIDTHS:
            # Check if distance or direction is missing/placeholder
            if distance in ["", "unknown", "unspecified", "n/a", "<none>"] or \
            direction in ["", "unknown", "unspecified", "n/a", "<none>"]:
                return 1  # Detection needed
            else:
                return -1  # Detection not needed
        
        return 0  # Unknown object
    
    def detect_calculate(self, target_object: str) -> Dict[str, Any]:
        """
        Detect target object and calculate distance & direction
        Uses multi-frame detection for reliability
        
        Args:
            target_object: Name of object to find (e.g., "chair", "bottle")
        
        Returns:
            Dictionary with 'found', 'distance', 'direction', 'confidence'
        """
        cap = self._open_camera()
        
        if not cap.isOpened():
            return self._create_error_result("Unable to open camera")

        try:
            best_detection = None
            max_confidence = 0

            for attempt in range(self.MAX_ATTEMPTS):
                ret, frame = cap.read()
                if not ret:
                    continue

                results = self.model(frame, verbose=False)[0]

                # Only show debug window if explicitly enabled
                if self.debug:
                    annotated_frame = results.plot()
                    cv2.imshow("Object Detection", annotated_frame)
                    cv2.waitKey(100)

                for box in results.boxes:
                    if box.conf[0] < self.MIN_CONFIDENCE:
                        continue

                    cls_id = int(box.cls[0])
                    cls_name = self.model.names[cls_id].lower()
                    confidence = float(box.conf[0])

                    if self.debug:
                        print(f"🔍 Detected: {cls_name}, confidence: {confidence:.2f}")

                    if self._target_match(cls_name, target_object):
                        if confidence > max_confidence:
                            best_detection = {
                                'box': box,
                                'cls_name': cls_name,
                                'confidence': confidence,
                                'frame': frame
                            }
                            max_confidence = confidence

            if best_detection:
                return self._calculate_distance_and_direction(best_detection)
            else:
                return self._create_error_result("Object not found")
        
        finally:
            cap.release()
            if self.debug:
                cv2.destroyAllWindows()
        
    def _target_match(self, detected_class: str, target: str) -> bool:
        """Check if detected class matches target with synonyms"""
        detected_class = detected_class.lower().strip()
        target = target.lower().strip()

        if detected_class == target:
            return True
        
        synonyms = {
            'desk': ['desk', 'table', 'dining table'],
            'chair': ['chair', 'couch', 'sofa'],
            'phone': ['cell phone', 'phone', 'mobile'],
            'tv': ['tv', 'monitor', 'tvmonitor', 'television'],
            'plant': ['potted plant', 'plant'],
            'table': ['table', 'dining table', 'desk']
        }

        for _id, match_name in synonyms.items():
            if detected_class in match_name and target in match_name:
                return True
            
        return False
    
    
    
    def _calculate_direction_enhanced(self, obj_x: int, obj_y: int, 
                                 center_x: int, center_y: int,
                                 distance: float, pixel_width: int, 
                                 frame_w: int, distance_confidence: str) -> str:
        """
        Calculate direction with adaptive thresholds
        FIXED: Always returns a valid movement direction (never 'stop')
        
        Returns:
            Direction string: 'forward', 'left', 'right', 
                            'forward-left', 'forward-right'
        """
        # Adjust thresholds based on distance
        if distance < 0.5:
            center_threshold = 50
            far_threshold = 120
        elif distance < 1.5:
            center_threshold = self.CENTER_THRESHOLD  # 80
            far_threshold = self.FAR_THRESHOLD  # 150
        else:
            center_threshold = 100
            far_threshold = 180
        
        offset = obj_x - center_x
        offset_ratio = offset / center_x if center_x > 0 else 0
        
        # Adjust for vertical offset
        y_offset = obj_y - center_y
        if abs(y_offset) > (center_y * 0.6):  
            center_threshold *= 1.3
        
        # Return actual direction based on horizontal position
        if abs(offset) < center_threshold:
            return 'forward'
        elif offset < -far_threshold:
            # Object is far to the left
            if distance < 1.0:
                return 'left'
            else:
                return 'forward-left'
        elif offset < 0:
            # Object is slightly left
            if abs(offset_ratio) > 0.3:
                return 'left'
            else:
                return 'forward-left'
        elif offset > far_threshold:
            # Object is far to the right
            if distance < 1.0:
                return 'right'
            else:
                return 'forward-right'
        else:
            # Object is slightly right
            if offset_ratio > 0.3:
                return 'right'
            else:
                return 'forward-right'
            
    def _calculate_distance_and_direction(self, detection: Dict) -> Dict[str, Any]:
        """
        Calculate distance and direction with robust error handling
        UPDATED: Returns both direction and a 'too_close' flag
        
        Args:
            detection: Dict with 'box', 'cls_name', 'confidence', 'frame'
        
        Returns:
            Dict with 'found', 'distance', 'direction', 'confidence', 'too_close'
        """
        box = detection['box']
        cls_name = detection['cls_name']
        frame = detection['frame']
        confidence = float(detection['confidence'])
        
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        
        frame_h, frame_w = frame.shape[:2]
        frame_area = frame_h * frame_w
        center_x = frame_w // 2
        center_y = frame_h // 2
        
        obj_center_x = (x1 + x2) // 2
        obj_center_y = (y1 + y2) // 2
        pixel_width = x2 - x1
        pixel_height = y2 - y1
        box_area = pixel_width * pixel_height
        
        real_width = self.REAL_WIDTHS.get(cls_name, 0.3)
        
        distance = None
        distance_confidence = "low"
        
        if 10 < pixel_width < self.MAX_PIXEL_WIDTH: 
            calculated_distance = (real_width * self.FOCAL_LENGTH) / pixel_width
            
            aspect_ratio = pixel_height / pixel_width if pixel_width > 0 else 0
            
            if 0.3 < aspect_ratio < 3.0: 
                distance = calculated_distance
                distance_confidence = "high"
            else:
                distance = calculated_distance * 1.3 
                distance_confidence = "medium"
        
        elif box_area / frame_area > self.AREA_RATIO_THRESHOLD:
            distance = self.STOP_DISTANCE
            distance_confidence = "high"
        
        elif x1 <= 5 or y1 <= 5 or x2 >= (frame_w - 5) or y2 >= (frame_h - 5):
            distance = self.STOP_DISTANCE * 1.2  
            distance_confidence = "medium"
        
        elif pixel_width < 10:
            distance = self.MAX_DISTANCE * 0.8 
            distance_confidence = "low"
        
        else:
            distance = 2.0
            distance_confidence = "low"
        
        if confidence < 0.7:
            distance *= 1.15 
            distance_confidence = "low"
        
        if distance:
            distance = round(min(max(distance, self.STOP_DISTANCE), self.MAX_DISTANCE), 2)
        else:
            distance = 2.0
        
        # Always calculate the actual direction
        direction = self._calculate_direction_enhanced(
            obj_center_x, obj_center_y, 
            center_x, center_y,
            distance, pixel_width, frame_w,
            distance_confidence
        )
        
        # Add a flag to indicate if object is too close
        too_close = distance <= self.STOP_DISTANCE or pixel_width > (frame_w * 0.4)
        
        return {
            'found': True,
            'distance': distance,
            'direction': direction,  # Always a valid direction now
            'confidence': confidence,
            'distance_confidence': distance_confidence,
            'pixel_width': pixel_width,
            'too_close': too_close  # New field to indicate stopping condition
        }
    
    def _create_error_result(self, error_msg: str) -> Dict[str, Any]:
        """Create comprehensive error result"""
        return {
            'found': False,
            'distance': None,
            'direction': None,
            'confidence': 0.0,
            'error': error_msg,
            'timestamp': time.time()
        }
    
    def close(self):
        """Cleanup resources"""
        cv2.destroyAllWindows()
        if self.debug:
            print("✅ Camera resources cleaned up")