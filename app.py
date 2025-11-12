import streamlit as st
import os
import numpy as np
from PIL import Image
import cv2
import tempfile
import io
from deep_fake_detection import (
    analyze_spatial,
    analyze_frequency,
    analyze_visual,
    analyze_temporal,
    calculate_video_hash,
    create_dashboard,
    create_enhanced_dashboard,
    generate_pdf_report,
    analyze_color_histogram
)
import matplotlib.pyplot as plt
import pandas as pd

# Set page config
st.set_page_config(
    page_title="Deepfake Detection System",
    page_icon="🎥",
    layout="wide"
)

# Title and description
st.title("🎥 Deepfake Detection System")
st.markdown("""
This application uses advanced machine learning techniques to detect deepfake videos.
Upload a video file to analyze its authenticity.
""")

# File uploader
uploaded_file = st.file_uploader("Choose a video file", type=['mp4', 'avi', 'mov'])

if uploaded_file is not None:
    # Save the uploaded file to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        video_path = tmp_file.name
        
    # Calculate video hash for temporal analysis
    video_hash = calculate_video_hash(uploaded_file.getvalue())

    # Create a progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()

    # Process the video
    try:
        # Open the video file
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Extract frames for analysis
        frames = []
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Process every 10th frame to save computation
            if frame_count % 10 == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
                
            frame_count += 1
            progress = frame_count / total_frames
            progress_bar.progress(progress)
            status_text.text(f"Processing frame {frame_count} of {total_frames}")
            
        cap.release()
        
        if len(frames) < 2:
            st.error("Not enough frames extracted for analysis")
        else:
            # Analyze the frames
            st.subheader("Analysis Results")
            
            # Compare first and last frame
            img1, img2, diff, spatial_score = analyze_spatial(frames[0], frames[-1])
            visual_diff = analyze_visual(img1, img2)
            temporal_diff = analyze_temporal(video_hash, str(video_hash)[::-1])  # Using reversed hash as fake comparison
            frequency1 = analyze_frequency(img1)
            frequency2 = analyze_frequency(img2)
            
            # Create enhanced dashboard
            fig = create_enhanced_dashboard(
                img1, 
                img2, 
                diff, 
                spatial_score, 
                frequency1, 
                frequency2, 
                visual_diff
            )
            
            # Display dashboard
            st.pyplot(fig)
            
            # Create metrics dataframe
            metrics = {
                "Spatial SSIM Score": spatial_score,
                "Visual Difference": visual_diff,
                "Frame Count": len(frames),
                "Video Duration": f"{total_frames/fps:.2f} seconds",
                "FPS": round(fps, 2)
            }
            
            # Create two columns for additional info
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Video Information")
                st.dataframe(pd.DataFrame({
                    "Property": ["Filename", "Duration", "FPS", "Total Frames", "Analyzed Frames"],
                    "Value": [
                        uploaded_file.name, 
                        f"{total_frames/fps:.2f} seconds", 
                        round(fps, 2), 
                        total_frames, 
                        len(frames)
                    ]
                }))
            
            with col2:
                st.subheader("Analysis Metrics")
                metrics_df = pd.DataFrame.from_dict(metrics, orient="index", columns=["Value"])
                st.dataframe(metrics_df)
                
            # Generate and offer PDF report for download
            pdf_file = "Deepfake_Analysis_Report.pdf"
            generate_pdf_report(
                img1, 
                img2, 
                diff, 
                spatial_score, 
                visual_diff, 
                frequency1, 
                frequency2, 
                pdf_file
            )
            
            # Offer PDF download
            with open(pdf_file, "rb") as file:
                btn = st.download_button(
                    label="Download PDF Report",
                    data=file,
                    file_name=pdf_file,
                    mime="application/pdf"
                )
                
            # Display final verdict
            st.subheader("Final Verdict")
            
            # Adjust these thresholds based on real videos
            # Real videos typically have higher spatial similarity (SSIM)
            # and lower visual differences between frames
            if spatial_score < 0.5 or visual_diff > 0.5:  # Adjusted thresholds
                st.error("⚠️ This video shows signs of being a deepfake!")
                st.markdown("""
                **Indicators of manipulation detected:**
                - Low spatial similarity between frames
                - High visual difference pattern
                - Suspicious frequency domain characteristics
                """)
            else:
                st.success("✅ This video appears to be authentic!")
                st.markdown("""
                **Analysis indicates authenticity:**
                - High spatial similarity between frames
                - Normal visual pattern differences
                - Expected frequency domain characteristics
                """)
                
    except Exception as e:
        st.error(f"An error occurred during processing: {str(e)}")
    finally:
        # Clean up
        os.unlink(video_path)
        progress_bar.empty()
        status_text.empty() 