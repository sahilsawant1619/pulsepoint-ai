import cv2
import mediapipe as mp
import numpy as np
from moviepy.editor import VideoFileClip
import tempfile
import os

class FaceTracker:
    def __init__(self):
        """Initialize MediaPipe Face Detection"""
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=1,  # 1 for close-range faces (better for videos)
            min_detection_confidence=0.7
        )
        self.mp_drawing = mp.solutions.drawing_utils
    
    def extract_frame(self, video_path, time_sec):
        """Extract single frame at specific time"""
        try:
            with VideoFileClip(video_path) as video:
                # Get frame at time_sec
                frame = video.get_frame(time_sec)
                # Convert from RGB to BGR for OpenCV
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                return frame_bgr
        except Exception as e:
            print(f"Error extracting frame at {time_sec}s: {e}")
            return None
    
    def detect_faces_in_frame(self, frame):
        """Detect faces in a single frame"""
        if frame is None:
            return []
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame
        results = self.face_detection.process(frame_rgb)
        
        face_boxes = []
        
        if results.detections:
            height, width, _ = frame.shape
            
            for detection in results.detections:
                # Get bounding box
                bboxC = detection.location_data.relative_bounding_box
                
                # Convert to pixel coordinates
                x = int(bboxC.xmin * width)
                y = int(bboxC.ymin * height)
                w = int(bboxC.width * width)
                h = int(bboxC.height * height)
                
                # Ensure coordinates are within frame
                x = max(0, x)
                y = max(0, y)
                w = min(width - x, w)
                h = min(height - y, h)
                
                if w > 0 and h > 0:  # Valid face detection
                    confidence = detection.score[0]
                    face_boxes.append({
                        "x": x,
                        "y": y,
                        "width": w,
                        "height": h,
                        "confidence": confidence,
                        "center_x": x + w/2,
                        "center_y": y + h/2
                    })
        
        return face_boxes
    
    def track_faces_in_segment(self, video_path, start_time, duration, sample_rate=1.0):
        """Track faces in a video segment by sampling frames"""
        print(f"Tracking faces from {start_time}s for {duration}s")
        
        try:
            with VideoFileClip(video_path) as video:
                end_time = start_time + duration
                times = np.arange(start_time, end_time, sample_rate)
                
                face_tracks = {}
                
                for t in times:
                    # Extract frame
                    frame = video.get_frame(t)
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    
                    # Detect faces
                    faces = self.detect_faces_in_frame(frame_bgr)
                    
                    # Store results
                    face_tracks[t] = faces
                    
                    # Print progress
                    if len(times) > 10 and int(t) % int(duration/10) == 0:
                        print(f"  Progress: {t-start_time:.1f}/{duration}s - Found {len(faces)} faces")
                
                return face_tracks
                
        except Exception as e:
            print(f"Error tracking faces: {e}")
            return {}
    
    def get_main_face_trajectory(self, face_tracks):
        """Identify main speaker face and track its position"""
        if not face_tracks:
            return None
        
        # Collect all face detections
        all_faces = []
        for time, faces in face_tracks.items():
            for face in faces:
                face["time"] = time
                all_faces.append(face)
        
        if not all_faces:
            return None
        
        # Find most frequent face (largest average confidence)
        # Simple clustering by position
        trajectories = []
        
        for face in all_faces:
            # Try to match with existing trajectory
            matched = False
            for traj in trajectories:
                last_face = traj[-1]
                # Check if same face (similar position and time proximity)
                time_diff = abs(face["time"] - last_face["time"])
                pos_diff = abs(face["center_x"] - last_face["center_x"]) + abs(face["center_y"] - last_face["center_y"])
                
                if time_diff < 2.0 and pos_diff < 100:  # Likely same face
                    traj.append(face)
                    matched = True
                    break
            
            if not matched:
                trajectories.append([face])
        
        # Find the longest trajectory (main speaker)
        if not trajectories:
            return None
        
        main_trajectory = max(trajectories, key=len)
        
        # Calculate average position
        avg_x = np.mean([f["center_x"] for f in main_trajectory])
        avg_y = np.mean([f["center_y"] for f in main_trajectory])
        
        return {
            "trajectory": main_trajectory,
            "average_x": avg_x,
            "average_y": avg_y,
            "confidence": len(main_trajectory) / len(all_faces) if all_faces else 0
        }
    
    def get_crop_region(self, face_info, original_width, original_height, target_aspect=9/16):
        """Calculate crop region to keep face centered in target aspect ratio"""
        if not face_info:
            # Default center crop if no face detected
            return self._default_crop(original_width, original_height, target_aspect)
        
        # Get average face position
        face_x = face_info["average_x"]
        face_y = face_info["average_y"]
        
        # Target dimensions for 9:16
        target_height = original_height
        target_width = int(target_height * target_aspect)
        
        if target_width > original_width:
            target_width = original_width
            target_height = int(target_width / target_aspect)
        
        # Calculate crop region centered on face
        # Keep face within central 60% of crop region
        crop_x = face_x - target_width * 0.5
        crop_y = face_y - target_height * 0.5
        
        # Adjust to keep within bounds
        crop_x = max(0, min(crop_x, original_width - target_width))
        crop_y = max(0, min(crop_y, original_height - target_height))
        
        # Ensure integer coordinates
        crop_x, crop_y = int(crop_x), int(crop_y)
        
        return {
            "x": crop_x,
            "y": crop_y,
            "width": target_width,
            "height": target_height,
            "face_detected": True
        }
    
    def _default_crop(self, original_width, original_height, target_aspect):
        """Default center crop when no face detected"""
        target_height = original_height
        target_width = int(target_height * target_aspect)
        
        if target_width > original_width:
            target_width = original_width
            target_height = int(target_width / target_aspect)
        
        crop_x = (original_width - target_width) // 2
        crop_y = (original_height - target_height) // 2
        
        return {
            "x": crop_x,
            "y": crop_y,
            "width": target_width,
            "height": target_height,
            "face_detected": False
        }

# Quick test
if __name__ == "__main__":
    tracker = FaceTracker()
    
    test_video = "data/input_videos/test.mp4"
    if os.path.exists(test_video):
        # Test single frame
        test_frame = tracker.extract_frame(test_video, 5.0)  # 5 seconds in
        if test_frame is not None:
            faces = tracker.detect_faces_in_frame(test_frame)
            print(f"Found {len(faces)} faces in test frame")
            
            # Test tracking
            face_tracks = tracker.track_faces_in_segment(test_video, 0, 10, sample_rate=0.5)
            print(f"Tracked faces at {len(face_tracks)} time points")
            
            if face_tracks:
                main_face = tracker.get_main_face_trajectory(face_tracks)
                if main_face:
                    print(f"Main face trajectory has {len(main_face['trajectory'])} detections")
    else:
        print(f"Test video not found at {test_video}")