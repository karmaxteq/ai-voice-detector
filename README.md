# Mel-Spectrogram Voice Authenticity Demo

TensorFlow/Keras reference implementation for detecting AI-generated speech using Mel-spectrogram features and a compact 2D CNN. The project ships with utilities for training a demonstration model, running command-line inference, and producing visual comparisons between audio samples.

## Repository Contents
- `ai_voice_detector_demo.py` – builds a CNN classifier, handles feature extraction, and trains a demo model.
- `detect_ai_voice.py` – CLI tool for loading a trained `.h5` checkpoint and classifying `.wav` files.
- `requirements.txt` – runtime dependencies (TensorFlow, librosa, matplotlib, etc.).

Auxiliary folders such as `archive/`, `samples/`, `extracted_features/`, and `visualizations/` are kept out of version control to avoid shipping large binaries.

## Getting Started
1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Add your own audio data:
   - Place `.wav` files in the project root or a `data/` folder
   - Use any labeled dataset for real vs. synthetic speech (e.g., publicly available datasets like ASVspoof)
   - Or record your own samples for testing
3. Run the demo script to train a model and classify audio files.

## Inference Workflow
Classify a target file and render supporting plots:
```bash
python detect_ai_voice.py path/to/audio.wav --model ai_voice_detector_demo.h5
```
Optional flags:
- `--no-vis` – skip saving Mel-spectrogram images.
- `--comparison` – produce side-by-side Mel-spectrograms for two slices of the clip.
- `--quiet` – suppress verbose logging and only print the final verdict.

## Training Tips
- Update `SAMPLE_RATE`, `DURATION`, or Mel-spectrogram parameters in `ai_voice_detector_demo.py` to match your dataset.
- Consider augmenting the training flow with a proper train/validation split and batching.
- Track training progress by exporting `training_history.png` (ignored by Git) or wiring TensorBoard callbacks.

## Data & Model Availability
This repository does not include any pre-trained models or sample audio files due to licensing constraints. Users should:
- Use their own labeled audio data for training
- Train the model using `ai_voice_detector_demo.py`
- The code is designed to work with any `.wav` audio files

## Future Enhancements
- Swap the toy CNN for state-of-the-art architectures (e.g., ECAPA-TDNN, conformers, transformer encoders).
- Integrate Gradio/Streamlit for an interactive web demo.
- Add scripts for automated dataset preprocessing.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing
Contributions are welcome! Please feel free to submit issues or pull requests.
