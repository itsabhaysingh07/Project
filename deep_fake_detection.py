import os
import numpy as np
from PIL import Image
import cv2
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
import pandas as pd
import io
from fpdf import FPDF
from hashlib import sha256

# Function to analyze spatial anomalies (SSIM)
def analyze_spatial(img1, img2):
    """
    Analyze spatial similarities between two images using SSIM
    """
    # Ensure both images are numpy arrays and have the same size
    if isinstance(img1, str):
        img1 = np.array(Image.open(img1).resize((128, 128)))
    elif isinstance(img1, np.ndarray):
        if img1.shape[:2] != (128, 128):
            img1 = np.array(Image.fromarray(img1).resize((128, 128)))
    else:
        img1 = np.array(img1.resize((128, 128)))
        
    if isinstance(img2, str):
        img2 = np.array(Image.open(img2).resize((128, 128)))
    elif isinstance(img2, np.ndarray):
        if img2.shape[:2] != (128, 128):
            img2 = np.array(Image.fromarray(img2).resize((128, 128)))
    else:
        img2 = np.array(img2.resize((128, 128)))

    # SSIM and heatmap
    score, diff = ssim(img1, img2, win_size=7, multichannel=True, full=True, channel_axis=-1)
    diff = (diff * 255).astype("uint8")
    return img1, img2, diff, round(score, 4)

# Function to analyze frequency anomalies
def analyze_frequency(img):
    """
    Analyze frequency domain of an image for anomalies
    """
    if isinstance(img, str):
        img = np.array(Image.open(img).resize((128, 128)))
    
    if len(img.shape) == 3:
        gray = np.mean(img, axis=-1)
    else:
        gray = img
        
    f_transform = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
    return magnitude_spectrum

# Function to analyze visual anomalies (pixel differences)
def analyze_visual(img1, img2):
    """
    Calculate pixel-level differences between two images
    """
    if isinstance(img1, str):
        img1 = np.array(Image.open(img1).resize((128, 128)))
    elif isinstance(img1, np.ndarray):
        if img1.shape[:2] != (128, 128):
            img1 = np.array(Image.fromarray(img1).resize((128, 128)))
    else:
        img1 = np.array(img1.resize((128, 128)))
        
    if isinstance(img2, str):
        img2 = np.array(Image.open(img2).resize((128, 128)))
    elif isinstance(img2, np.ndarray):
        if img2.shape[:2] != (128, 128):
            img2 = np.array(Image.fromarray(img2).resize((128, 128)))
    else:
        img2 = np.array(img2.resize((128, 128)))
    
    pixel_diff = np.sum(np.abs(img1.astype(int) - img2.astype(int))) / img1.size
    return round(pixel_diff, 4)

# Function to analyze temporal anomalies
def analyze_temporal(video_hash1, video_hash2):
    """
    Calculate temporal anomalies between two video hashes
    """
    # Example: Mock data for demonstration
    temporal_diff = abs(hash(video_hash1) - hash(video_hash2)) % 100  # Simulated difference
    return temporal_diff

# Function to calculate video hash
def calculate_video_hash(video_data):
    """
    Generate a hash for video data
    """
    return sha256(video_data).hexdigest()

# Function to analyze color histograms
def analyze_color_histogram(img):
    """
    Generate color histograms for an image
    """
    if isinstance(img, str):
        img = np.array(Image.open(img).resize((128, 128)))
    elif isinstance(img, np.ndarray):
        if img.shape[:2] != (128, 128):
            img = np.array(Image.fromarray(img).resize((128, 128)))
    else:
        img = np.array(img.resize((128, 128)))
    
    histograms = {}
    colors = ('r', 'g', 'b')
    for i, color in enumerate(colors):
        hist = cv2.calcHist([img], [i], None, [256], [0, 256]).flatten()
        histograms[color] = hist
    return histograms

# Function to create dashboard
def create_dashboard(img1, img2, diff, spatial_score, temporal_diff=0, visual_diff=0, frequency1=None, frequency2=None):
    """
    Create a visualization dashboard for the analysis results
    """
    fig, axs = plt.subplots(1, 4, figsize=(20, 5))

    # Original images
    axs[0].imshow(img1)
    axs[0].set_title("Image 1")
    axs[0].axis("off")

    axs[1].imshow(img2)
    axs[1].set_title("Image 2")
    axs[1].axis("off")

    # Difference heatmap
    axs[2].imshow(diff, cmap="hot")
    axs[2].set_title("Spatial Difference (Heatmap)")
    axs[2].axis("off")

    # Temporal anomaly plot
    axs[3].bar(["Temporal Diff"], [temporal_diff], color="red")
    axs[3].set_title("Temporal Anomaly")
    axs[3].set_ylim(0, 100)

    plt.tight_layout()
    return fig

# Function to create enhanced dashboard
def create_enhanced_dashboard(img1, img2, diff, spatial_score, frequency1, frequency2, visual_diff=0):
    """
    Create an enhanced visualization dashboard with more details
    """
    fig, axs = plt.subplots(2, 3, figsize=(18, 10))

    # Original images
    axs[0, 0].imshow(img1)
    axs[0, 0].set_title("First Frame")
    axs[0, 0].axis("off")

    axs[0, 1].imshow(img2)
    axs[0, 1].set_title("Last Frame")
    axs[0, 1].axis("off")

    # Difference heatmap
    axs[0, 2].imshow(diff, cmap="hot")
    axs[0, 2].set_title("Spatial Difference (Heatmap)")
    axs[0, 2].axis("off")

    # Frequency analysis
    axs[1, 0].imshow(frequency1, cmap="gray")
    axs[1, 0].set_title("Frequency Spectrum (First Frame)")
    axs[1, 0].axis("off")

    axs[1, 1].imshow(frequency2, cmap="gray")
    axs[1, 1].set_title("Frequency Spectrum (Last Frame)")
    axs[1, 1].axis("off")

    # Display evaluation metrics
    axs[1, 2].text(0.5, 0.5, 
                f"SSIM Score: {spatial_score:.4f}\n"
                f"Visual Difference: {visual_diff:.4f}",
                ha='center', va='center', fontsize=12, 
                bbox=dict(boxstyle="round", facecolor="wheat", edgecolor="gray"))
    axs[1, 2].set_title("Analysis Metrics")
    axs[1, 2].axis("off")

    plt.tight_layout()
    return fig

# Function to generate PDF report
def generate_pdf_report(img1, img2, diff, spatial_score, visual_diff, frequency1=None, frequency2=None, output_file="Deepfake_Report.pdf"):
    """
    Generate a comprehensive PDF report with analysis results
    """
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Add title page
    pdf.add_page()
    pdf.set_font("Arial", size=16, style="B")
    pdf.cell(200, 10, txt="Deepfake Detection Report", ln=True, align="C")

    # Add metadata
    pdf.set_font("Arial", size=12)
    pdf.ln(10)
    pdf.cell(0, 10, "Analysis Results:", ln=True)
    
    metadata = {
        "Spatial SSIM Score": f"{spatial_score:.4f}",
        "Visual Difference": f"{visual_diff:.4f}",
    }
    
    for key, value in metadata.items():
        pdf.cell(0, 10, f"{key}: {value}", ln=True)

    # Save images temporarily to disk
    img1_path = "temp_image1.png"
    img2_path = "temp_image2.png"
    diff_path = "temp_diff.png"

    Image.fromarray(img1).save(img1_path)
    Image.fromarray(img2).save(img2_path)
    Image.fromarray(diff).save(diff_path)
    
    # Add frequency images if available
    if frequency1 is not None and frequency2 is not None:
        freq1_path = "temp_freq1.png"
        freq2_path = "temp_freq2.png"
        plt.imsave(freq1_path, frequency1, cmap="gray")
        plt.imsave(freq2_path, frequency2, cmap="gray")

    # Add images to PDF
    pdf.add_page()
    pdf.cell(0, 10, "First Frame:", ln=True)
    pdf.image(img1_path, x=10, y=30, w=90)

    pdf.cell(0, 10, "Last Frame:", ln=True)
    pdf.image(img2_path, x=110, y=30, w=90)

    pdf.add_page()
    pdf.cell(0, 10, "Difference Heatmap:", ln=True)
    pdf.image(diff_path, x=10, y=30, w=190)

    # Add frequency spectrums if available
    if frequency1 is not None and frequency2 is not None:
        pdf.add_page()
        pdf.cell(0, 10, "Frequency Spectrum (First Frame):", ln=True)
        pdf.image(freq1_path, x=10, y=30, w=90)
        pdf.cell(0, 10, "Frequency Spectrum (Last Frame):", ln=True)
        pdf.image(freq2_path, x=110, y=30, w=90)

    # Save PDF
    pdf.output(output_file)
    print(f"PDF report saved as {output_file}!")

    # Clean up temporary files
    os.remove(img1_path)
    os.remove(img2_path)
    os.remove(diff_path)
    
    if frequency1 is not None and frequency2 is not None:
        os.remove(freq1_path)
        os.remove(freq2_path)