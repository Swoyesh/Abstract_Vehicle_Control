import cv2
import numpy as np
from ultralytics import YOLO
import math

class ToyCarVision:
    def __init__(self, camera_index=0):
        """Simple distance estimation system for toy car"""
        
        # Load lightweight YOLO model for better performance
        self.model = YOLO("yolov8n.pt")  # Nano model for speed
        
        # Camera setup
        self.cap = cv2.VideoCapture(camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # Lower resolution for speed
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Calibration parameters (you'll need to calibrate these)
        self.focal_length = 800  # Start with this, then calibrate
        self.is_calibrated = False
        
        # Real-world object dimensions (in meters) - most important for accuracy
        self.object_dimensions = {
            'person': {'width': 0.45, 'height': 1.7},
            'bottle': {'width': 0.065, 'height': 0.25},
            'cup': {'width': 0.08, 'height': 0.12},
            'cell phone': {'width': 0.075, 'height': 0.15},
            'book': {'width': 0.15, 'height': 0.23},
            'laptop': {'width': 0.35, 'height': 0.25},
            'chair': {'width': 0.45, 'height': 0.85},
            'car': {'width': 1.8, 'height': 1.5},
            'bicycle': {'width': 0.6, 'height': 1.1},
            'backpack': {'width': 0.35, 'height': 0.5},
            'handbag': {'width': 0.3, 'height': 0.2},
            'banana': {'width': 0.03, 'height': 0.18},
            'apple': {'width': 0.08, 'height': 0.08},
            'orange': {'width': 0.08, 'height': 0.08}
        }
        
        # Safety and filtering parameters
        self.min_distance = 0.1   # 10cm minimum
        self.max_distance = 5.0   # 5m maximum
        self.confidence_threshold = 0.5
        
    def calibrate_camera(self, object_name, measured_distance_meters):
        """
        One-time calibration using a known object at known distance
        
        Args:
            object_name: Name of object (e.g., 'bottle', 'person')
            measured_distance_meters: Actual measured distance to object
        """
        print(f"Calibrating with {object_name} at {measured_distance_meters}m...")
        print("Make sure the object is clearly visible and press SPACE when ready")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue
                
            results = self.model(frame, verbose=False)
            
            # Look for the calibration object
            best_detection = None
            best_conf = 0
            
            for box in results[0].boxes:
                if box.conf[0] > self.confidence_threshold:
                    class_id = int(box.cls[0])
                    class_name = self.model.names[class_id].lower()
                    
                    if class_name == object_name.lower() and box.conf[0] > best_conf:
                        best_detection = box
                        best_conf = box.conf[0]
            
            if best_detection is not None:
                # Draw the detection
                x1, y1, x2, y2 = map(int, best_detection.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{object_name} detected", (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                pixel_width = x2 - x1
                real_width = self.object_dimensions[object_name.lower()]['width']
                
                # Calculate focal length
                self.focal_length = (pixel_width * measured_distance_meters) / real_width
                
                cv2.putText(frame, f"Press SPACE to calibrate", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(frame, f"Pixel width: {pixel_width}, Real width: {real_width}m", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            else:
                cv2.putText(frame, f"Looking for {object_name}...", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow('Calibration', frame)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' ') and best_detection is not None:
                self.is_calibrated = True
                print(f"Calibration complete! Focal length: {self.focal_length:.1f}")
                cv2.destroyWindow('Calibration')
                break
            elif key == ord('q'):
                cv2.destroyWindow('Calibration')
                break
    
    def estimate_distance(self, box, class_name):
        """Estimate distance to detected object"""
        if not self.is_calibrated:
            return None
            
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        pixel_width = x2 - x1
        pixel_height = y2 - y1
        
        if class_name not in self.object_dimensions:
            return None
        
        # Use width for distance estimation (more reliable than height)
        real_width = self.object_dimensions[class_name]['width']
        
        # Basic distance formula
        if pixel_width > 0:
            distance = (real_width * self.focal_length) / pixel_width
            
            # Apply limits and filters
            distance = max(self.min_distance, min(distance, self.max_distance))
            
            # Additional validation: check aspect ratio
            real_height = self.object_dimensions[class_name]['height']
            expected_aspect = real_height / real_width
            actual_aspect = pixel_height / pixel_width
            
            # If aspect ratio is way off, the detection might be partial/occluded
            if abs(expected_aspect - actual_aspect) / expected_aspect > 0.5:
                # Object might be partially visible, less reliable
                distance *= 1.2  # Add some uncertainty margin
            
            return round(distance, 2)
        
        return None
    
    def get_navigation_command(self, detections, frame_width):
        """Generate simple navigation commands for toy car"""
        center_x = frame_width // 2
        commands = []
        
        closest_distance = float('inf')
        closest_object = None
        
        for detection in detections:
            distance = detection['distance']
            bbox = detection['bbox']
            object_center_x = (bbox[0] + bbox[2]) // 2
            
            if distance and distance < closest_distance:
                closest_distance = distance
                closest_object = {
                    'distance': distance,
                    'center_x': object_center_x,
                    'class': detection['class']
                }
        
        if closest_object:
            # Safety first: stop if too close
            if closest_object['distance'] < 0.3:  # 30cm
                return "STOP - Too close!"
            
            # Steering based on object position
            offset = closest_object['center_x'] - center_x
            if abs(offset) < 50:  # Dead zone
                return f"FORWARD - Clear ahead ({closest_object['distance']:.1f}m)"
            elif offset < -50:
                return f"TURN LEFT - Avoid {closest_object['class']}"
            else:
                return f"TURN RIGHT - Avoid {closest_object['class']}"
        
        return "FORWARD - Path clear"
    
    def run(self):
        """Main loop for toy car vision system"""
        if not self.is_calibrated:
            print("Camera not calibrated!")
            print("Available objects for calibration:")
            for obj in self.object_dimensions.keys():
                print(f"  - {obj}")
            
            obj_name = input("Enter object name for calibration: ").strip()
            distance = float(input(f"Enter actual distance to {obj_name} (in meters): "))
            
            self.calibrate_camera(obj_name, distance)
        
        if not self.is_calibrated:
            print("Calibration failed. Exiting...")
            return
        
        print("\n🚗 Toy Car Vision System Started!")
        print("Press 'q' to quit, 's' to save frame")
        
        frame_count = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to read frame")
                break
            
            # Run YOLO detection
            results = self.model(frame, verbose=False)
            
            detections = []
            
            # Process detections
            for box in results[0].boxes:
                if box.conf[0] > self.confidence_threshold:
                    class_id = int(box.cls[0])
                    class_name = self.model.names[class_id].lower()
                    confidence = box.conf[0]
                    
                    # Estimate distance
                    distance = self.estimate_distance(box, class_name)
                    
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    # Choose color based on distance
                    if distance:
                        if distance < 0.5:
                            color = (0, 0, 255)  # Red - close
                        elif distance < 1.5:
                            color = (0, 165, 255)  # Orange - medium
                        else:
                            color = (0, 255, 0)  # Green - far
                    else:
                        color = (255, 255, 255)  # White - unknown
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw labels
                    label = f"{class_name} ({confidence:.2f})"
                    if distance:
                        label += f" | {distance}m"
                    
                    cv2.putText(frame, label, (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    detections.append({
                        'class': class_name,
                        'confidence': confidence,
                        'distance': distance,
                        'bbox': (x1, y1, x2, y2)
                    })
            
            # Get navigation command
            nav_command = self.get_navigation_command(detections, frame.shape[1])
            
            # Display navigation command
            cv2.putText(frame, nav_command, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Draw center line
            center_x = frame.shape[1] // 2
            cv2.line(frame, (center_x, 0), (center_x, frame.shape[0]), (255, 0, 0), 1)
            
            # Show status
            status = f"Focal Length: {self.focal_length:.1f} | Objects: {len(detections)}"
            cv2.putText(frame, status, (10, frame.shape[0]-20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Toy Car Vision', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"toy_car_frame_{frame_count:04d}.jpg"
                cv2.imwrite(filename, frame)
                print(f"Saved {filename}")
                frame_count += 1
        
        self.cap.release()
        cv2.destroyAllWindows()

# Usage
if __name__ == "__main__":
    toy_car = ToyCarVision(camera_index=0)  # Use 0 for default camera
    toy_car.run()