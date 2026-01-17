import whisper
import torch
import numpy as np
from pydub import AudioSegment
import tempfile
import os
import json

class Transcriber:
    def __init__(self, model_size="base"):
        """Initialize Whisper model.
        Options: tiny, base, small, medium, large
        Use 'base' for speed/accuracy balance in hackathon"""
        print(f"Loading Whisper {model_size} model...")
        self.model = whisper.load_model(model_size)
        print("Model loaded successfully")
    
    def extract_audio_for_whisper(self, video_path):
        """Extract audio in correct format for Whisper"""
        try:
            # Create temp file
            temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
            temp_path = temp_audio.name
            temp_audio.close()
            
            # Convert to mono 16kHz WAV for Whisper
            audio = AudioSegment.from_file(video_path)
            audio = audio.set_channels(1)  # Mono
            audio = audio.set_frame_rate(16000)  # 16kHz
            audio.export(temp_path, format="wav")
            
            return temp_path
        except Exception as e:
            print(f"Error extracting audio: {e}")
            return None
    
    def transcribe_with_timestamps(self, video_path):
        """Transcribe video and get word-level timestamps"""
        print(f"Transcribing: {video_path}")
        
        # Extract audio
        audio_path = self.extract_audio_for_whisper(video_path)
        if not audio_path:
            return []
        
        try:
            # Transcribe with word timestamps
            result = self.model.transcribe(
                audio_path,
                word_timestamps=True,
                language="en",  # Set to your language
                task="transcribe"
            )
            
            # Extract segments with word-level detail
            segments = []
            for segment in result["segments"]:
                if "words" in segment:
                    for word_info in segment["words"]:
                        word_entry = {
                            "word": word_info["word"].strip(),
                            "start": word_info["start"],
                            "end": word_info["end"],
                            "confidence": word_info.get("probability", 0.5)
                        }
                        segments.append(word_entry)
                else:
                    # Fallback to segment-level if no word timestamps
                    words = segment["text"].strip().split()
                    avg_duration = (segment["end"] - segment["start"]) / max(len(words), 1)
                    for i, word in enumerate(words):
                        word_entry = {
                            "word": word,
                            "start": segment["start"] + i * avg_duration,
                            "end": segment["start"] + (i + 1) * avg_duration,
                            "confidence": segment.get("confidence", 0.5)
                        }
                        segments.append(word_entry)
            
            # Save transcription for debugging
            output_path = video_path.replace('.mp4', '_transcript.json')
            with open(output_path, 'w') as f:
                json.dump({
                    "segments": segments,
                    "full_text": result["text"]
                }, f, indent=2)
            
            print(f"Transcription saved to: {output_path}")
            print(f"Transcribed {len(segments)} words")
            
            return segments
            
        except Exception as e:
            print(f"Transcription error: {e}")
            return []
        
        finally:
            # Cleanup temp file
            if os.path.exists(audio_path):
                os.unlink(audio_path)
    
    def get_transcript_around_time(self, transcript, target_time, window_seconds=15):
        """Get transcript segment around a specific time"""
        if not transcript:
            return []
        
        # Find words in time window
        start_time = max(0, target_time - window_seconds)
        end_time = target_time + window_seconds
        
        segment_words = []
        for word in transcript:
            if start_time <= word["start"] <= end_time:
                segment_words.append(word)
        
        return segment_words
    
    def format_captions(self, words, max_words_per_line=4):
        """Format words into caption lines"""
        if not words:
            return []
        
        captions = []
        current_line = []
        current_start = words[0]["start"]
        
        for i, word in enumerate(words):
            current_line.append(word["word"])
            
            # Break line if max words reached or natural pause
            if (len(current_line) >= max_words_per_line or 
                (i < len(words)-1 and words[i+1]["start"] - word["end"] > 0.5)):
                
                caption = {
                    "text": " ".join(current_line),
                    "start": current_start,
                    "end": word["end"]
                }
                captions.append(caption)
                
                # Reset for next line
                current_line = []
                if i < len(words)-1:
                    current_start = words[i+1]["start"]
        
        # Add any remaining words
        if current_line:
            caption = {
                "text": " ".join(current_line),
                "start": current_start,
                "end": words[-1]["end"]
            }
            captions.append(caption)
        
        return captions

# Quick test
if __name__ == "__main__":
    transcriber = Transcriber(model_size="base")
    test_video = "data/input_videos/test.mp4"
    
    if os.path.exists(test_video):
        transcript = transcriber.transcribe_with_timestamps(test_video)
        print(f"First 10 words: {transcript[:10]}")
        
        # Test caption formatting
        if transcript:
            sample_words = transcript[:20]
            captions = transcriber.format_captions(sample_words)
            print(f"Formatted captions: {captions}")
    else:
        print(f"Test video not found at {test_video}")