# Deepfake Detection System

A web-based application for detecting deepfake videos using machine learning techniques.

## Features

- Video upload and analysis
- Frame-by-frame comparison
- Spatial and temporal anomaly detection
- Frequency analysis
- Visual difference metrics
- Interactive dashboard
- Real-time processing status

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd deepfake-detection
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Start the Streamlit application:
```bash
streamlit run app.py
```

2. Open your web browser and navigate to the URL shown in the terminal (usually http://localhost:8501)

3. Upload a video file (supported formats: MP4, AVI, MOV)

4. Wait for the analysis to complete

5. View the results, including:
   - Frame comparison
   - Analysis metrics
   - Frequency spectrum
   - Final verdict

## How It Works

The system analyzes videos using multiple techniques:

1. **Spatial Analysis**: Compares frames using Structural Similarity Index (SSIM)
2. **Temporal Analysis**: Detects anomalies in frame-to-frame transitions
3. **Frequency Analysis**: Examines the frequency domain for manipulation artifacts
4. **Visual Analysis**: Measures pixel-level differences between frames

## Requirements

- Python 3.8 or higher
- See requirements.txt for detailed package dependencies

## License

This project is licensed under the MIT License - see the LICENSE file for details.

# Enhanced DeepFake Analysis

This project implements advanced analysis features for deepfake detection, providing a comprehensive set of tools for analyzing media content.

## Features

### Color Analysis
- RGB channel distribution analysis
- Color histogram computation
- Inter-channel correlation analysis

### Frequency Domain Analysis
- 2D FFT analysis
- Frequency band analysis (low, mid, high)
- Magnitude spectrum and energy distribution

### Temporal Analysis
- Frame difference analysis
- Optical flow computation
- Temporal consistency using SSIM

### Chunk-based Analysis
- Frame segmentation
- Statistical feature extraction
- Edge detection
- Texture analysis using GLCM

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

```python
from analysis import EnhancedAnalysis

# Initialize analyzer
analyzer = EnhancedAnalysis()

# Analyze a frame
results = analyzer.analyze_frame(frame)

# Visualize results
analyzer.visualize_results(results, save_path='analysis_results')
```

## Dependencies
- numpy
- opencv-python
- scipy
- matplotlib
- scikit-image
- torch
- pillow

## Output
Analysis results are saved in the `analysis_results` directory, including:
- Color histograms
- Frequency domain visualizations
- Temporal analysis plots
- Chunk-based analysis results 