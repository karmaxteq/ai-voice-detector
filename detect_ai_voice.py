import os
import argparse
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# Audio preprocessing constants.
SAMPLE_RATE = 16000
DURATION = 3
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512


def extract_features(audio, sr=SAMPLE_RATE):
    '''Compute log-mel spectrogram features from raw audio.'''
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    # Convert to decibel scale for model input.
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec_db


def generate_comparison_plot(file_path, verbose=True):
    '''Generate a side-by-side mel-spectrogram comparison plot.'''
    try:
        if verbose:
            print(f"Loading audio file: {file_path}")

        # Load audio at a fixed sample rate for consistent features.
        audio, _ = librosa.load(file_path, sr=SAMPLE_RATE)

        # Use the filename stem for output naming.
        base_name = os.path.splitext(os.path.basename(file_path))[0]

        # Split into two segments for a simple real vs AI comparison view.
        if len(audio) >= SAMPLE_RATE * DURATION * 2:
            real_sample = audio[:SAMPLE_RATE * DURATION]
            fake_sample = audio[-SAMPLE_RATE * DURATION:]
        else:
            if verbose:
                print("Audio is too short, creating simulated comparison samples...")

            if len(audio) < SAMPLE_RATE * DURATION:
                audio = np.pad(audio, (0, SAMPLE_RATE * DURATION - len(audio)), 'constant')

            real_sample = audio[:SAMPLE_RATE * DURATION]
            # Add a small noise perturbation to simulate a contrasting sample.
            fake_sample = real_sample + np.random.normal(0, 0.01, real_sample.shape)

        if verbose:
            print("Extracting features and generating comparison plot...")

        real_features = extract_features(real_sample)
        fake_features = extract_features(fake_sample)

        plt.figure(figsize=(12, 8))

        # Plot real sample features.
        plt.subplot(2, 1, 1)
        librosa.display.specshow(
            real_features,
            x_axis='time',
            y_axis='mel',
            sr=SAMPLE_RATE,
            hop_length=HOP_LENGTH,
        )
        plt.colorbar(format='%+2.0f dB')
        plt.title('Real Human Speech Mel-spectrogram')

        # Plot simulated AI sample features.
        plt.subplot(2, 1, 2)
        librosa.display.specshow(
            fake_features,
            x_axis='time',
            y_axis='mel',
            sr=SAMPLE_RATE,
            hop_length=HOP_LENGTH,
        )
        plt.colorbar(format='%+2.0f dB')
        plt.title('AI-Generated Speech Mel-spectrogram')

        plt.tight_layout()

        # Ensure output directory exists.
        os.makedirs('visualizations', exist_ok=True)

        comparison_path = f'visualizations/{base_name}_comparison.png'
        plt.savefig(comparison_path)
        plt.close()

        if verbose:
            print(f"Feature comparison plot saved to: {comparison_path}")

        return comparison_path

    except Exception as e:
        print(f"Error generating comparison plot: {e}")
        return None


def predict_file(file_path, model, verbose=True, visualize=True):
    '''Predict whether a single audio file is real or AI-generated.'''
    try:
        if verbose:
            print(f"Loading audio file: {file_path}")
        y, _ = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)

        if len(y) < SAMPLE_RATE * DURATION:
            if verbose:
                print(f"Audio is too short, padding to {DURATION} seconds")
            y = np.pad(y, (0, SAMPLE_RATE * DURATION - len(y)), 'constant')

        if verbose:
            print("Extracting audio features...")
        mel_spec = extract_features(y)
        # Add batch and channel dimensions.
        mel_spec = mel_spec[np.newaxis, ..., np.newaxis]

        if verbose:
            print("Making prediction...")
        prediction = model.predict(mel_spec, verbose=0)[0]

        if visualize:
            base_name = os.path.splitext(os.path.basename(file_path))[0]

            plt.figure(figsize=(10, 4))
            librosa.display.specshow(
                mel_spec[0, ..., 0],
                x_axis='time',
                y_axis='mel',
                sr=SAMPLE_RATE,
                hop_length=HOP_LENGTH,
            )
            plt.colorbar(format='%+2.0f dB')
            plt.title(f'Audio Mel-spectrogram: {base_name}')
            plt.tight_layout()

            os.makedirs('visualizations', exist_ok=True)
            plt.savefig(f'visualizations/{base_name}_mel_spec.png')
            plt.close()

            if verbose:
                print(f"Feature visualization saved to: visualizations/{base_name}_mel_spec.png")

        # Class index 0: real, 1: AI-generated.
        if prediction[0] > prediction[1]:
            return "Real Human Voice", prediction[0]
        return "AI-Generated Voice", prediction[1]

    except Exception as e:
        print(f"Error during prediction: {e}")
        return None, None


def main():
    '''CLI entry point for running inference or comparison plots.'''
    parser = argparse.ArgumentParser(description='Detect whether audio is AI-generated or real human voice')
    parser.add_argument('audio_file', help='Path to the audio file to analyze')
    parser.add_argument('--model', default='ai_voice_detector_demo.h5', help='Path to the model file')
    parser.add_argument('--no-vis', action='store_true', help='Do not generate visualizations')
    parser.add_argument('--quiet', action='store_true', help='Quiet mode, output only results')
    parser.add_argument('--comparison', action='store_true', help='Generate comparison plot between real and AI-generated speech')

    args = parser.parse_args()

    # Validate input file before running inference.
    if not os.path.exists(args.audio_file):
        print(f"Error: Audio file '{args.audio_file}' does not exist")
        return 1

    if args.comparison:
        comparison_path = generate_comparison_plot(args.audio_file, verbose=not args.quiet)
        if comparison_path:
            if not args.quiet:
                print(f"\nFeature comparison plot generated: {comparison_path}")
            return 0
        return 1

    # Load the model file.
    if not os.path.exists(args.model):
        print(f"Error: Model file '{args.model}' does not exist")
        print("Try using another model file or run ai_voice_detector_demo.py first to train a model")

        available_models = [f for f in os.listdir('.') if f.endswith('.h5')]
        if available_models:
            print("\nAvailable model files:")
            for model_file in available_models:
                print(f" - {model_file}")
            print("\nPlease use the --model parameter to specify which model file to use, for example:")
            print(f"python {os.path.basename(__file__)} {args.audio_file} --model {available_models[0]}")

        return 1

    if not args.quiet:
        print(f"Loading model: {args.model}")
    model = load_model(args.model)

    # Run prediction and print the results.
    result, confidence = predict_file(
        args.audio_file,
        model,
        verbose=not args.quiet,
        visualize=not args.no_vis,
    )

    if result:
        print(f"\nPrediction result: {result}")
        print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")

    return 0


if __name__ == "__main__":
    exit(main())
