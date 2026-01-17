import os
from moviepy.editor import VideoFileClip, TextClip, CompositeVideoClip
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tempfile

class VideoProcessor:
    def __init__(self, output_dir="data/output_shorts"):
        """Initialize video processor"""
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Try to find a font (works on Windows/Mac/Linux)
        self.font_path = self._find_font()
    
    def _find_font(self):
        """Find a system font for captions"""
        font_paths = [
            # Windows
            "C:/Windows/Fonts/Arial.ttf",
            "C:/Windows/Fonts/Arialbd.ttf",
            # Mac
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
            # Linux
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
        ]
        
        for path in font_paths:
            if os.path.exists(path):
                return path
        
        # Fallback: use default
        print("Warning: No font found, using MoviePy default")
        return None
    
    def create_caption_clip(self, text, start_time, end_time, video_width, font_size=60):
        """Create a text caption clip with background"""
        try:
            # Duration for this caption
            duration = end_time - start_time
            
            # Create text clip
            if self.font_path:
                txt_clip = TextClip(
                    text,
                    fontsize=font_size,
                    font=self.font_path,
                    color='white',
                    stroke_color='black',
                    stroke_width=2,
                    method='caption',
                    size=(video_width * 0.9, None)  # 90% of video width
                )
            else:
                txt_clip = TextClip(
                    text,
                    fontsize=font_size,
                    color='white',
                    stroke_color='black',
                    stroke_width=2,
                    method='caption',
                    size=(video_width * 0.9, None)
                )
            
            # Add background rectangle
            txt_clip = self._add_text_background(txt_clip)
            
            # Position at bottom (with some margin)
            txt_clip = txt_clip.set_position(('center', 'bottom-100'))
            txt_clip = txt_clip.set_start(start_time)
            txt_clip = txt_clip.set_duration(duration)
            
            return txt_clip
            
        except Exception as e:
            print(f"Error creating caption: {e}")
            return None
    
    def _add_text_background(self, text_clip):
        """Add semi-transparent background behind text"""
        try:
            # Create a mask from text
            mask = text_clip.mask
            
            # Create background (black with transparency)
            bg = text_clip.fl_image(lambda im: np.dstack([
                np.zeros_like(im[:,:,0]),
                np.zeros_like(im[:,:,1]),
                np.zeros_like(im[:,:,2]),
                (im[:,:,0] > 10) * 200  # Alpha channel
            ]))
            
            # Composite text over background
            return CompositeVideoClip([bg, text_clip])
        except:
            # Fallback: return text without background
            return text_clip
    
    def crop_to_vertical(self, video_clip, crop_region):
        """Crop video to vertical aspect ratio (9:16)"""
        try:
            # Extract crop region
            x, y, width, height = crop_region["x"], crop_region["y"], crop_region["width"], crop_region["height"]
            
            # Crop the clip
            cropped = video_clip.crop(x1=x, y1=y, x2=x+width, y2=y+height)
            
            # Resize to standard vertical dimensions (1080x1920 for 9:16)
            target_width = 1080
            target_height = 1920
            
            # Maintain aspect ratio while fitting
            cropped = cropped.resize(height=target_height)
            
            # If width exceeds target, crop horizontally centered
            if cropped.w > target_width:
                crop_x = (cropped.w - target_width) // 2
                cropped = cropped.crop(x1=crop_x, x2=crop_x + target_width)
            elif cropped.w < target_width:
                # Add black bars if needed (shouldn't happen with our crop logic)
                pass
            
            return cropped
            
        except Exception as e:
            print(f"Error cropping video: {e}")
            return video_clip.resize(height=1920)  # Fallback
    
    def process_clip(self, input_video_path, clip_info, captions, face_crop_region):
        """Main function: process a clip into final short"""
        print(f"Processing clip: {clip_info['start']:.1f}s to {clip_info['end']:.1f}s")
        
        try:
            # Load the video clip
            full_video = VideoFileClip(input_video_path)
            clip = full_video.subclip(clip_info["start"], clip_info["end"])
            
            # Step 1: Crop to vertical
            print("  Cropping to vertical...")
            vertical_clip = self.crop_to_vertical(clip, face_crop_region)
            
            # Step 2: Add captions if available
            if captions:
                print(f"  Adding {len(captions)} captions...")
                caption_clips = []
                
                for caption in captions:
                    # Adjust timing relative to clip start
                    caption_start = caption["start"] - clip_info["start"]
                    caption_end = caption["end"] - clip_info["start"]
                    
                    # Only add if within clip duration
                    if 0 <= caption_start < clip_info["duration"]:
                        caption_clip = self.create_caption_clip(
                            caption["text"],
                            caption_start,
                            min(caption_end, clip_info["duration"]),
                            vertical_clip.w
                        )
                        if caption_clip:
                            caption_clips.append(caption_clip)
                
                # Composite video with captions
                if caption_clips:
                    final_clip = CompositeVideoClip([vertical_clip] + caption_clips)
                else:
                    final_clip = vertical_clip
            else:
                final_clip = vertical_clip
            
            # Step 3: Export
            print("  Exporting final video...")
            
            # Generate output filename
            base_name = os.path.basename(input_video_path).split('.')[0]
            start_str = f"{clip_info['start']:.0f}"
            end_str = f"{clip_info['end']:.0f}"
            output_filename = f"{base_name}_short_{start_str}_{end_str}.mp4"
            output_path = os.path.join(self.output_dir, output_filename)
            
            # Write video file
            final_clip.write_videofile(
                output_path,
                codec='libx264',
                audio_codec='aac',
                temp_audiofile='temp-audio.m4a',
                remove_temp=True,
                fps=24,  # Standard for social media
                preset='fast',  # Faster encoding
                threads=4  # Use multiple cores
            )
            
            # Clean up
            full_video.close()
            clip.close()
            vertical_clip.close()
            final_clip.close()
            
            print(f"  ✓ Video saved to: {output_path}")
            
            return output_path
            
        except Exception as e:
            print(f"Error processing clip: {e}")
            return None
    
    def add_watermark(self, video_path, watermark_text="PulsePoint AI"):
        """Add a simple watermark to the video"""
        try:
            video = VideoFileClip(video_path)
            
            # Create watermark text
            watermark = TextClip(
                watermark_text,
                fontsize=30,
                color='white',
                opacity=0.7
            ).set_position(('right', 'top')).set_duration(video.duration)
            
            # Composite
            final = CompositeVideoClip([video, watermark])
            
            # Save with "_watermarked" suffix
            base, ext = os.path.splitext(video_path)
            output_path = f"{base}_watermarked{ext}"
            
            final.write_videofile(output_path, codec='libx264', audio_codec='aac')
            
            video.close()
            final.close()
            
            return output_path
        except Exception as e:
            print(f"Error adding watermark: {e}")
            return video_path

# Quick test
if __name__ == "__main__":
    processor = VideoProcessor()
    
    # Test with dummy data
    test_captions = [
        {"text": "This is a test caption", "start": 0, "end": 3},
        {"text": "For demonstration purposes", "start": 3, "end": 6}
    ]
    
    test_clip_info = {
        "start": 0,
        "end": 10,
        "duration": 10
    }
    
    test_crop_region = {
        "x": 100,
        "y": 100,
        "width": 500,
        "height": 888
    }
    
    print("VideoProcessor initialized successfully")
    print(f"Output directory: {processor.output_dir}")
    print(f"Font found: {processor.font_path is not None}")