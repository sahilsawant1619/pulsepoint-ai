import librosa
import numpy as np
from pydub import AudioSegment
import tempfile
import os

class AudioAnalyzer:
    def __init__(self, sample_rate=22050):
        self.sample_rate = sample_rate
    
    def extract_audio(self, video_path):
        """Extract audio from video using pydub"""
        try:
            # Create temp file for audio
            temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
            temp_path = temp_audio.name
            temp_audio.close()
            
            # Use pydub to extract audio
            video = AudioSegment.from_file(video_path)
            video.export(temp_path, format="wav")
            
            # Load with librosa
            audio, sr = librosa.load(temp_path, sr=self.sample_rate)
            
            # Cleanup
            os.unlink(temp_path)
            
            return audio, sr
        except Exception as e:
            print(f"Error extracting audio: {e}")
            return None, None
    
    def compute_loudness(self, audio, frame_size=2048, hop_length=512):
        """Compute RMS energy (loudness)"""
        if audio is None:
            return np.array([])
        
        # Compute RMS energy
        rms = librosa.feature.rms(y=audio, frame_length=frame_size, hop_length=hop_length)[0]
        
        # Normalize
        rms_normalized = (rms - rms.min()) / (rms.max() - rms.min() + 1e-8)
        
        return rms_normalized
    
    def detect_peaks(self, loudness, threshold=0.7, min_distance=10):
        """Detect peaks in loudness above threshold"""
        if len(loudness) == 0:
            return []
        
        # Find peaks
        peaks = []
        for i in range(1, len(loudness)-1):
            if (loudness[i] > threshold and 
                loudness[i] > loudness[i-1] and 
                loudness[i] > loudness[i+1]):
                
                # Check minimum distance
                if not peaks or (i - peaks[-1]) >= min_distance:
                    peaks.append(i)
        
        return peaks
    
    def peaks_to_timestamps(self, peaks, hop_length=512, sr=22050):
        """Convert peak indices to timestamps in seconds"""
        timestamps = []
        for peak in peaks:
            # Convert frame index to time
            time_sec = (peak * hop_length) / sr
            timestamps.append(time_sec)
        
        return timestamps
    
    def analyze_video(self, video_path, threshold=0.7):
        """Main function: analyze video and return peak timestamps"""
        print(f"Analyzing audio from: {video_path}")
        
        # Step 1: Extract audio
        audio, sr = self.extract_audio(video_path)
        if audio is None:
            print("Failed to extract audio")
            return []
        
        # Step 2: Compute loudness
        loudness = self.compute_loudness(audio)
        
        # Step 3: Detect peaks
        peaks = self.detect_peaks(loudness, threshold=threshold)
        
        # Step 4: Convert to timestamps
        timestamps = self.peaks_to_timestamps(peaks, sr=sr)
        
        print(f"Found {len(timestamps)} audio peaks at times: {timestamps}")
        return timestamps

# Quick test function
if __name__ == "__main__":
    analyzer = AudioAnalyzer()
    # Test with a sample video (create a test video first)
    test_video = "data/input_videos/test.mp4"  # You'll need to add a video here
    if os.path.exists(test_video):
        peaks = analyzer.analyze_video(test_video)
        print(f"Peak timestamps: {peaks}")
    else:
        print(f"Test video not found at {test_video}")