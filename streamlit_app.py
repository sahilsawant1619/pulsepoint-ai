import streamlit as st
import os
import time
from datetime import datetime
import sys

# Set ffmpeg path for libraries
os.environ['PATH'] = os.environ.get('PATH', '') + r';C:\ffmpeg\bin'
os.environ['FFMPEG_BINARY'] = r'C:\ffmpeg\bin\ffmpeg.exe'

# Set pydub converter early
try:
    import pydub
    pydub.AudioSegment.converter = r'C:\ffmpeg\bin\ffmpeg.exe'
except ImportError:
    pass

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import config
import config

# Import our modules
from audio_analyzer import AudioAnalyzer
from transcriber import Transcriber
from face_tracker import FaceTracker
from clip_selector import ClipSelector
from video_processor import VideoProcessor

# Temporary placeholders
# class AudioAnalyzer:
#     def analyze_video(self, path, threshold):
#         return []

# Page config
st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="🎬",
    layout="wide"
)

# Initialize session state
if 'processing' not in st.session_state:
    st.session_state.processing = False
if 'output_video' not in st.session_state:
    st.session_state.output_video = None
if 'progress' not in st.session_state:
    st.session_state.progress = 0
if 'clip_info' not in st.session_state:
    st.session_state.clip_info = None
if 'captions' not in st.session_state:
    st.session_state.captions = None
if 'crop_region' not in st.session_state:
    st.session_state.crop_region = None

# App title
st.title(config.APP_TITLE)
st.markdown(f"**{config.APP_DESCRIPTION}**")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    # Target duration
    target_duration = st.slider(
        "Target Duration (seconds)",
        min_value=config.MIN_DURATION,
        max_value=config.MAX_DURATION,
        value=config.TARGET_DURATION
    )
    
    # Audio sensitivity
    audio_threshold = st.slider(
        "Audio Peak Sensitivity",
        min_value=0.1,
        max_value=1.0,
        value=config.AUDIO_THRESHOLD,
        step=0.1,
        help="Higher = more selective, only loudest peaks"
    )
    
    # Whisper model
    whisper_model = st.selectbox(
        "Transcription Model",
        options=["tiny", "base", "small", "medium"],
        index=1,  # base
        help="Larger = more accurate but slower"
    )
    
    # Generate multiple clips
    generate_multiple = st.checkbox(
        "Generate multiple clips",
        value=False,
        help="Generate top 3 clips instead of just the best one"
    )
    
    st.markdown("---")
    st.markdown("### How it works:")
    st.markdown("""
    1. **Upload** a long video (lecture, podcast, talk)
    2. **Analyze** audio for emotional peaks
    3. **Transcribe** speech to text
    4. **Detect** speaker face
    5. **Select** best 30-60 second clip
    6. **Crop** to vertical, add captions
    7. **Download** your viral-ready short!
    """)

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    # File uploader
    st.header("📁 Upload Video")
    uploaded_file = st.file_uploader(
        "Choose a video file",
        type=['mp4', 'mov', 'avi', 'mkv'],
        help="Supported formats: MP4, MOV, AVI, MKV"
    )
    
    if uploaded_file is not None:
        # Display video info
        file_details = {
            "Filename": uploaded_file.name,
            "File size": f"{uploaded_file.size / (1024*1024):.2f} MB"
        }
        st.write(file_details)
        
        # Save uploaded file
        input_path = os.path.join(config.INPUT_DIR, uploaded_file.name)
        with open(input_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Display video preview
        st.video(input_path)
        
        # Process button
        if st.button("🚀 Generate Short Video", type="primary", disabled=st.session_state.processing):
            st.session_state.processing = True
            st.session_state.output_video = None
            st.session_state.clip_info = None
            st.session_state.captions = None
            st.session_state.crop_region = None
            
            try:
                # Create progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Step 1: Initialize components
                status_text.text("Initializing components...")
                analyzer = AudioAnalyzer()
                transcriber = Transcriber(model_size=whisper_model)
                face_tracker = FaceTracker()
                selector = ClipSelector(
                    min_duration=config.MIN_DURATION,
                    max_duration=config.MAX_DURATION,
                    target_duration=target_duration
                )
                processor = VideoProcessor(output_dir=config.OUTPUT_DIR)
                
                progress_bar.progress(10)
                
                # Step 2: Audio analysis
                status_text.text("Analyzing audio for emotional peaks...")
                audio_peaks = analyzer.analyze_video(input_path, threshold=audio_threshold)
                progress_bar.progress(30)
                
                # Step 3: Transcription
                status_text.text("Transcribing speech...")
                transcript = transcriber.transcribe_with_timestamps(input_path)
                progress_bar.progress(50)
                
                # Step 4: Get video duration
                from moviepy.editor import VideoFileClip
                with VideoFileClip(input_path) as video:
                    video_duration = video.duration
                
                # Step 5: Select clip
                status_text.text("Selecting best clip...")
                clip_info = selector.find_best_clip(audio_peaks, transcript, video_duration)
                progress_bar.progress(60)
                
                # Step 6: Face tracking
                status_text.text("Tracking speaker face...")
                face_tracks = face_tracker.track_faces_in_segment(
                    input_path,
                    clip_info["start"],
                    clip_info["duration"],
                    sample_rate=config.FACE_SAMPLE_RATE
                )
                main_face = face_tracker.get_main_face_trajectory(face_tracks)
                
                # Get crop region
                with VideoFileClip(input_path) as video:
                    frame = video.get_frame(0)
                    height, width = frame.shape[:2]
                
                crop_region = face_tracker.get_crop_region(main_face, width, height)
                progress_bar.progress(75)
                
                # Step 7: Prepare captions
                status_text.text("Preparing captions...")
                clip_words = []
                for word in transcript:
                    if clip_info["start"] <= word["start"] <= clip_info["end"]:
                        clip_words.append(word)
                
                captions = transcriber.format_captions(clip_words)
                progress_bar.progress(85)
                
                # Step 8: Process video
                status_text.text("Rendering final short video...")
                output_path = processor.process_clip(input_path, clip_info, captions, crop_region)
                progress_bar.progress(100)
                
                # Update session state
                st.session_state.output_video = output_path
                st.session_state.clip_info = clip_info
                st.session_state.captions = captions
                st.session_state.crop_region = crop_region
                status_text.text("✅ Processing complete!")
                
                # Success message
                st.balloons()
                st.success(f"Short video generated successfully!")
                
            except Exception as e:
                st.error(f"Error during processing: {str(e)}")
                st.session_state.processing = False
            
            st.session_state.processing = False

with col2:
    # Output section
    st.header("🎬 Output")
    
    if st.session_state.output_video is not None and os.path.exists(st.session_state.output_video):
        # Display output video
        st.video(st.session_state.output_video)
        
        # Download button
        with open(st.session_state.output_video, "rb") as file:
            st.download_button(
                label="📥 Download Short Video",
                data=file,
                file_name=os.path.basename(st.session_state.output_video),
                mime="video/mp4"
            )
        
        # Show stats
        st.markdown("### 📊 Clip Statistics")
        col_stat1, col_stat2 = st.columns(2)
        
        with col_stat1:
            st.metric("Duration", f"{st.session_state.clip_info['duration']:.1f}s")
            st.metric("Start Time", f"{st.session_state.clip_info['start']:.1f}s")
        
        with col_stat2:
            st.metric("Captions", f"{len(st.session_state.captions) if st.session_state.captions else 0}")
            st.metric("Face Detected", "✅" if st.session_state.crop_region.get('face_detected', False) else "❌")
        
        # Show captions preview
        if st.session_state.captions:
            with st.expander("📝 View Captions"):
                for i, caption in enumerate(st.session_state.captions[:5]):  # Show first 5
                    st.write(f"**{i+1}.** {caption['text']}")
                    st.caption(f"Time: {caption['start']:.1f}s - {caption['end']:.1f}s")
        
        # Cleanup option
        if st.button("🗑️ Clear Output", type="secondary"):
            st.session_state.output_video = None
            st.session_state.clip_info = None
            st.session_state.captions = None
            st.session_state.crop_region = None
            st.rerun()
    
    elif st.session_state.processing:
        st.info("Processing in progress... Please wait.")
        # Show a spinner
        with st.spinner("Creating your viral short..."):
            time.sleep(1)
    
    else:
        st.info("Upload a video and click 'Generate Short Video' to get started.")
        
        # Sample workflow
        with st.expander("👁️‍🗨️ See sample workflow"):
            st.image("https://via.placeholder.com/300x600/4a86cf/ffffff?text=Sample+Output", 
                    caption="Sample output: 9:16 vertical video with captions")
            st.caption("""
            Expected output features:
            - Vertical 9:16 aspect ratio
            - Speaker face centered
            - Auto-generated captions
            - Optimized for TikTok/Reels/Shorts
            """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>Built with ❤️ for AI Hackathon | PulsePoint AI © 2024</p>
        <p><small>Using MoviePy, Whisper, MediaPipe, and Streamlit</small></p>
    </div>
    """,
    unsafe_allow_html=True
)

# Auto-refresh when processing is done
if st.session_state.processing:
    time.sleep(1)
    st.rerun()