import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from audio_analyzer import AudioAnalyzer
from transcriber import Transcriber
from face_tracker import FaceTracker
from clip_selector import ClipSelector
from video_processor import VideoProcessor
import config

print("=== PulsePoint AI Integration Test ===\n")

# Test 1: Check imports
print("1. ✓ All modules imported successfully")

# Test 2: Check directories
print(f"2. ✓ Input directory: {config.INPUT_DIR}")
print(f"   ✓ Output directory: {config.OUTPUT_DIR}")
print(f"   ✓ Temp directory: {config.TEMP_DIR}")

# Test 3: Check for sample video
sample_videos = [f for f in os.listdir(config.INPUT_DIR) if f.endswith(('.mp4', '.mov', '.avi'))]
if sample_videos:
    print(f"3. ✓ Found {len(sample_videos)} video(s) in input folder")
    print(f"   Sample: {sample_videos[0]}")
else:
    print("3. ⚠️ No videos found in input folder")
    print("   Please add a video to data/input_videos/")

# Test 4: Initialize components
try:
    analyzer = AudioAnalyzer()
    transcriber = Transcriber(model_size=config.WHISPER_MODEL)
    face_tracker = FaceTracker()
    selector = ClipSelector()
    processor = VideoProcessor()
    print("4. ✓ All components initialized")
except Exception as e:
    print(f"4. ✗ Error initializing: {e}")

print("\n=== Test Complete ===")
print("\nTo run the app, execute:")
print("streamlit run streamlit_app.py")