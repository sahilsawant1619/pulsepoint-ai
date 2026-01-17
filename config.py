import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "data", "input_videos")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output_shorts")
TEMP_DIR = os.path.join(BASE_DIR, "data", "temp")

# Create directories if they don't exist
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

# Video settings
TARGET_DURATION = 45  # Target short duration in seconds
MIN_DURATION = 30
MAX_DURATION = 60
TARGET_ASPECT_RATIO = 9/16  # Vertical (9:16)

# Audio analysis
AUDIO_THRESHOLD = 0.7  # For peak detection
SAMPLE_RATE = 22050

# Whisper settings
WHISPER_MODEL = "base"  # Options: tiny, base, small, medium, large

# Face detection
FACE_DETECTION_CONFIDENCE = 0.7
FACE_SAMPLE_RATE = 1.0  # Sample every 1 second for face tracking

# Captions
FONT_SIZE = 60
MAX_WORDS_PER_LINE = 4
CAPTION_BACKGROUND_OPACITY = 200

# Output video
OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
OUTPUT_FPS = 24

# App settings
APP_TITLE = "PulsePoint AI - Viral Shorts Generator"
APP_DESCRIPTION = "Transform long videos into engaging short-form content"