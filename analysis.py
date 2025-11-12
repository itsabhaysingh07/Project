import cv2
import numpy as np
from scipy import fftpack
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from pathlib import Path

class EnhancedAnalysis:
    def __init__(self):
        self.results_dir = Path("analysis_results")
        self.results_dir.mkdir(exist_ok=True)

    def analyze_color_histogram(self, frame: np.ndarray) -> Dict:
        """Analyze color distribution in RGB channels."""
        color_features = {}
        
        for i, color in enumerate(['blue', 'green', 'red']):
            hist = cv2.calcHist([frame], [i], None, [256], [0, 256])
            color_features[f"{color}_mean"] = float(np.mean(hist))
            color_features[f"{color}_std"] = float(np.std(hist))
            color_features[f"{color}_histogram"] = hist.flatten().tolist()

        # Calculate color correlation
        correlation_matrix = np.corrcoef(
            [frame[:, :, 0].flatten(), 
             frame[:, :, 1].flatten(), 
             frame[:, :, 2].flatten()]
        )
        color_features["channel_correlation"] = correlation_matrix.tolist()

        return color_features

    def frequency_domain_analysis(self, frame: np.ndarray) -> Dict:
        """Perform advanced frequency domain analysis."""
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply 2D FFT
        f_transform = fftpack.fft2(gray)
        f_shift = fftpack.fftshift(f_transform)
        magnitude_spectrum = np.abs(f_shift)
        
        # Calculate frequency domain features
        features = {
            "mean_magnitude": float(np.mean(magnitude_spectrum)),
            "std_magnitude": float(np.std(magnitude_spectrum)),
            "max_frequency": float(np.max(magnitude_spectrum)),
            "frequency_energy": float(np.sum(magnitude_spectrum ** 2))
        }
        
        # Analyze frequency bands
        h, w = magnitude_spectrum.shape
        center_y, center_x = h // 2, w // 2
        
        # Define frequency bands (low, mid, high)
        radius1 = min(h, w) // 8  # Low frequency
        radius2 = min(h, w) // 4  # Mid frequency
        
        y_grid, x_grid = np.ogrid[-center_y:h-center_y, -center_x:w-center_x]
        distances = np.sqrt(x_grid**2 + y_grid**2)
        
        # Calculate energy in each frequency band
        features.update({
            "low_freq_energy": float(np.sum(magnitude_spectrum[distances <= radius1])),
            "mid_freq_energy": float(np.sum(magnitude_spectrum[(distances > radius1) & (distances <= radius2)])),
            "high_freq_energy": float(np.sum(magnitude_spectrum[distances > radius2]))
        })
        
        return features

    def temporal_analysis(self, frames: List[np.ndarray]) -> Dict:
        """Analyze temporal characteristics across frames."""
        if len(frames) < 2:
            return {"error": "Need at least 2 frames for temporal analysis"}

        temporal_features = {
            "frame_differences": [],
            "motion_metrics": [],
            "temporal_consistency": []
        }

        prev_frame = frames[0]
        for frame in frames[1:]:
            # Frame difference analysis
            diff = cv2.absdiff(frame, prev_frame)
            mean_diff = float(np.mean(diff))
            temporal_features["frame_differences"].append(mean_diff)

            # Motion estimation using optical flow
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            
            motion_metrics = {
                "mean_magnitude": float(np.mean(magnitude)),
                "std_magnitude": float(np.std(magnitude)),
                "mean_angle": float(np.mean(angle)),
                "std_angle": float(np.std(angle))
            }
            temporal_features["motion_metrics"].append(motion_metrics)

            # Temporal consistency check
            consistency_score = self._calculate_temporal_consistency(prev_frame, frame)
            temporal_features["temporal_consistency"].append(consistency_score)

            prev_frame = frame

        # Calculate summary statistics
        temporal_features.update({
            "mean_frame_difference": np.mean(temporal_features["frame_differences"]),
            "std_frame_difference": np.std(temporal_features["frame_differences"]),
            "mean_motion_magnitude": np.mean([m["mean_magnitude"] for m in temporal_features["motion_metrics"]]),
            "mean_consistency": np.mean(temporal_features["temporal_consistency"])
        })

        return temporal_features

    def _calculate_temporal_consistency(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """Calculate temporal consistency between two frames."""
        # Convert to grayscale
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        # Calculate SSIM (Structural Similarity Index)
        ssim = cv2.compareSSIM(gray1, gray2)
        return float(ssim)

    def visualize_results(self, frame: np.ndarray, analysis_results: Dict, save_path: str):
        """Create visualization of analysis results."""
        fig = plt.figure(figsize=(15, 10))
        
        # Original frame
        plt.subplot(2, 2, 1)
        plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        plt.title("Original Frame")
        
        # Color histograms
        plt.subplot(2, 2, 2)
        colors = ['blue', 'green', 'red']
        for color in colors:
            plt.plot(analysis_results[f"{color}_histogram"], color=color, alpha=0.7)
        plt.title("Color Histograms")
        plt.xlabel("Pixel Intensity")
        plt.ylabel("Frequency")
        
        # Frequency domain visualization
        plt.subplot(2, 2, 3)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        f_transform = fftpack.fft2(gray)
        f_shift = fftpack.fftshift(f_transform)
        magnitude_spectrum = 20 * np.log(np.abs(f_shift))
        plt.imshow(magnitude_spectrum, cmap='gray')
        plt.title("Frequency Domain")
        
        # Save the visualization
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

    def extract_chunks(self, frame: np.ndarray, chunk_size: int = 64) -> List[Tuple[np.ndarray, Tuple[int, int]]]:
        """Extract chunks from frame for detailed analysis."""
        height, width = frame.shape[:2]
        chunks = []
        
        for y in range(0, height - chunk_size + 1, chunk_size):
            for x in range(0, width - chunk_size + 1, chunk_size):
                chunk = frame[y:y+chunk_size, x:x+chunk_size]
                chunks.append((chunk, (x, y)))
                
        return chunks

    def analyze_chunk(self, chunk: np.ndarray) -> Dict:
        """Analyze individual chunk for anomalies."""
        features = {}
        
        # Basic statistical features
        features.update({
            "mean": float(np.mean(chunk)),
            "std": float(np.std(chunk)),
            "min": float(np.min(chunk)),
            "max": float(np.max(chunk))
        })
        
        # Edge detection
        edges = cv2.Canny(chunk, 100, 200)
        features["edge_density"] = float(np.sum(edges > 0) / edges.size)
        
        # Texture analysis using GLCM
        gray = cv2.cvtColor(chunk, cv2.COLOR_BGR2GRAY)
        glcm = self._calculate_glcm(gray)
        features.update(self._calculate_glcm_features(glcm))
        
        return features

    def _calculate_glcm(self, image: np.ndarray, distance: int = 1, angle: float = 0) -> np.ndarray:
        """Calculate Gray-Level Co-occurrence Matrix."""
        levels = 8  # Reduce gray levels for efficiency
        image = (image / (256 / levels)).astype(np.uint8)
        
        height, width = image.shape
        glcm = np.zeros((levels, levels))
        
        # Calculate offset based on angle
        dx = int(distance * np.cos(angle))
        dy = int(distance * np.sin(angle))
        
        for i in range(height):
            for j in range(width):
                if i + dy < height and j + dx < width:
                    glcm[image[i, j], image[i + dy, j + dx]] += 1
                    
        # Normalize GLCM
        if glcm.sum() > 0:
            glcm = glcm / glcm.sum()
            
        return glcm

    def _calculate_glcm_features(self, glcm: np.ndarray) -> Dict:
        """Calculate features from GLCM."""
        features = {}
        
        # Calculate GLCM properties
        # Contrast
        i_coords, j_coords = np.meshgrid(range(glcm.shape[0]), range(glcm.shape[1]), indexing='ij')
        features["contrast"] = float(np.sum(glcm * ((i_coords - j_coords) ** 2)))
        
        # Homogeneity
        features["homogeneity"] = float(np.sum(glcm / (1 + (i_coords - j_coords) ** 2)))
        
        # Energy
        features["energy"] = float(np.sum(glcm ** 2))
        
        # Correlation
        mu_i = np.sum(i_coords * glcm)
        mu_j = np.sum(j_coords * glcm)
        sigma_i = np.sqrt(np.sum(glcm * (i_coords - mu_i) ** 2))
        sigma_j = np.sqrt(np.sum(glcm * (j_coords - mu_j) ** 2))
        
        if sigma_i > 0 and sigma_j > 0:
            correlation = np.sum(glcm * (i_coords - mu_i) * (j_coords - mu_j)) / (sigma_i * sigma_j)
            features["correlation"] = float(correlation)
        else:
            features["correlation"] = 0.0
            
        return features 