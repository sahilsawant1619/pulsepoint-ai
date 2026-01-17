import numpy as np
from datetime import timedelta

class ClipSelector:
    def __init__(self, min_duration=30, max_duration=60, target_duration=45):
        """Initialize clip selector with duration constraints"""
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.target_duration = target_duration
    
    def find_best_clip(self, audio_peaks, transcript, video_duration):
        """Find the best clip based on audio peaks and transcript sentiment"""
        if not audio_peaks:
            print("No audio peaks found, using default clip")
            return self._default_clip(video_duration)
        
        # Convert peaks to clip candidates
        candidates = self._create_candidates(audio_peaks, transcript, video_duration)
        
        if not candidates:
            print("No valid candidates, using default clip")
            return self._default_clip(video_duration)
        
        # Score each candidate
        scored_candidates = []
        for candidate in candidates:
            score = self._score_candidate(candidate, transcript)
            scored_candidates.append((score, candidate))
        
        # Sort by score (highest first)
        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        
        # Return best candidate
        best_score, best_candidate = scored_candidates[0]
        
        print(f"Selected clip: {best_candidate['start']:.1f}s to {best_candidate['end']:.1f}s "
              f"(duration: {best_candidate['duration']:.1f}s, score: {best_score:.2f})")
        
        return best_candidate
    
    def _create_candidates(self, audio_peaks, transcript, video_duration):
        """Create clip candidates centered on audio peaks"""
        candidates = []
        
        for peak_time in audio_peaks:
            # Create clips of different durations around peak
            for duration in [self.target_duration - 10, self.target_duration, self.target_duration + 10]:
                if duration < self.min_duration or duration > self.max_duration:
                    continue
                
                # Calculate start and end times
                start_time = peak_time - duration / 2
                end_time = peak_time + duration / 2
                
                # Adjust to fit within video
                if start_time < 0:
                    end_time -= start_time  # Shift right
                    start_time = 0
                elif end_time > video_duration:
                    start_time -= (end_time - video_duration)  # Shift left
                    end_time = video_duration
                
                # Ensure minimum duration after adjustment
                actual_duration = end_time - start_time
                if actual_duration >= self.min_duration:
                    candidates.append({
                        "start": start_time,
                        "end": end_time,
                        "duration": actual_duration,
                        "center": peak_time,
                        "peak_strength": 1.0  # Placeholder
                    })
        
        return candidates
    
    def _score_candidate(self, candidate, transcript):
        """Score a candidate clip based on multiple factors"""
        score = 0.0
        
        # 1. Duration score (prefer target duration)
        duration = candidate["duration"]
        duration_score = 1.0 - abs(duration - self.target_duration) / self.target_duration
        score += duration_score * 0.3
        
        # 2. Audio peak strength (if available)
        if "peak_strength" in candidate:
            score += candidate["peak_strength"] * 0.3
        
        # 3. Transcript content score
        transcript_score = self._score_transcript(candidate, transcript)
        score += transcript_score * 0.4
        
        # 4. Penalize clips near start/end (might be incomplete)
        video_duration = candidate.get("total_duration", 300)  # Default 5 minutes
        position = (candidate["start"] + candidate["end"]) / 2 / video_duration
        position_penalty = abs(position - 0.5) * 0.5  # Prefer middle
        score -= position_penalty * 0.2
        
        return max(0, min(1, score))  # Clamp to [0, 1]
    
    def _score_transcript(self, candidate, transcript):
        """Score based on transcript content in the clip"""
        if not transcript:
            return 0.5  # Neutral score
        
        # Extract words in clip
        clip_words = []
        for word in transcript:
            if candidate["start"] <= word["start"] <= candidate["end"]:
                clip_words.append(word)
        
        if not clip_words:
            return 0.3  # Low score for no speech
        
        # Score based on:
        # 1. Word density (more words = better)
        word_count = len(clip_words)
        word_density = word_count / candidate["duration"]
        density_score = min(1.0, word_density / 3.0)  # Target ~3 words/sec
        
        # 2. Confidence of transcription
        avg_confidence = np.mean([w.get("confidence", 0.5) for w in clip_words])
        
        # 3. Keyword detection (simple version)
        excitement_score = self._detect_excitement_words(clip_words)
        
        # Combine scores
        transcript_score = (density_score * 0.4 + 
                          avg_confidence * 0.3 + 
                          excitement_score * 0.3)
        
        return transcript_score
    
    def _detect_excitement_words(self, words):
        """Simple excitement detection based on keywords"""
        excitement_keywords = [
            "amazing", "wow", "incredible", "awesome", "fantastic",
            "important", "key", "crucial", "essential", "must",
            "discover", "reveal", "breakthrough", "secret", "truth",
            "!", "?",  # Punctuation indicators
        ]
        
        if not words:
            return 0.0
        
        text = " ".join([w["word"].lower() for w in words])
        
        excitement_count = 0
        for keyword in excitement_keywords:
            if keyword in text:
                excitement_count += 1
        
        # Normalize score
        max_keywords = min(5, len(excitement_keywords))
        return min(1.0, excitement_count / max_keywords)
    
    def _default_clip(self, video_duration):
        """Return a default clip if no good candidates found"""
        # Try to get middle portion
        start_time = max(0, video_duration / 2 - self.target_duration / 2)
        end_time = start_time + self.target_duration
        
        # Adjust if near end
        if end_time > video_duration:
            end_time = video_duration
            start_time = max(0, end_time - self.target_duration)
        
        # Ensure minimum duration
        if end_time - start_time < self.min_duration:
            start_time = 0
            end_time = min(self.max_duration, video_duration)
        
        return {
            "start": start_time,
            "end": end_time,
            "duration": end_time - start_time,
            "center": (start_time + end_time) / 2,
            "is_default": True
        }
    
    def format_time(self, seconds):
        """Format seconds to MM:SS"""
        return str(timedelta(seconds=int(seconds)))[2:]  # Remove hours if < 1 hour

# Quick test
if __name__ == "__main__":
    selector = ClipSelector()
    
    # Test data
    test_peaks = [30.5, 89.2, 150.8, 210.3]
    test_transcript = [
        {"word": "Hello", "start": 25.0, "end": 25.5, "confidence": 0.9},
        {"word": "this", "start": 25.5, "end": 25.8, "confidence": 0.8},
        {"word": "is", "start": 25.8, "end": 26.0, "confidence": 0.9},
        {"word": "amazing", "start": 26.0, "end": 26.5, "confidence": 0.95},
        {"word": "wow", "start": 90.0, "end": 90.3, "confidence": 0.9},
    ]
    
    best_clip = selector.find_best_clip(test_peaks, test_transcript, video_duration=300)
    print(f"Best clip: {best_clip}")