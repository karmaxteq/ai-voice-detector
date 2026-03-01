import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
import soundfile as sf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Configure fonts for plot labels across common platforms.
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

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


def build_model(input_shape):
    '''Build a compact CNN classifier for real vs AI audio.'''
    model = Sequential([
        # Convolutional block 1.
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        MaxPooling2D((2, 2)),

        # Convolutional block 2.
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),

        # Convolutional block 3.
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),

        # Flatten to a dense feature vector.
        Flatten(),

        # Dense layers for classification.
        Dense(256, activation='relu'),
        Dropout(0.5),

        # Two-class softmax output.
        Dense(2, activation='softmax'),
    ])

    # Compile with a small learning rate for stability.
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    return model


def visualize_features(mel_spec, title='Mel-spectrogram', filename='audio_features.png'):
    '''Save a mel-spectrogram image for inspection.'''
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(
        mel_spec,
        x_axis='time',
        y_axis='mel',
        sr=SAMPLE_RATE,
        hop_length=HOP_LENGTH,
    )
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.tight_layout()

    # Ensure output directory exists before saving.
    os.makedirs('visualizations', exist_ok=True)
    plt.savefig(f'visualizations/{filename}')
    plt.close()


def create_test_data():
    '''Create a tiny demo dataset from a local WAV file.'''
    print('Preparing demo data...')

    test_file = 'test.wav'

    if not os.path.exists(test_file):
        print(f"Missing demo file: {test_file}")
        return None, None

    # Keep the samples directory for any future exports.
    os.makedirs('samples', exist_ok=True)

    y, _ = librosa.load(test_file, sr=SAMPLE_RATE)

    # Use the first and last segments as two contrasting samples.
    real_sample = y[:SAMPLE_RATE * DURATION]
    fake_sample = y[-SAMPLE_RATE * DURATION:] if len(y) > SAMPLE_RATE * DURATION else y

    if len(real_sample) < SAMPLE_RATE * DURATION:
        real_sample = np.pad(real_sample, (0, SAMPLE_RATE * DURATION - len(real_sample)), 'constant')

    if len(fake_sample) < SAMPLE_RATE * DURATION:
        fake_sample = np.pad(fake_sample, (0, SAMPLE_RATE * DURATION - len(fake_sample)), 'constant')

    real_features = extract_features(real_sample)
    fake_features = extract_features(fake_sample)

    visualize_features(real_features, 'Real speech sample', 'real_sample.png')
    visualize_features(fake_features, 'AI-style speech sample', 'fake_sample.png')

    features = np.array([real_features, fake_features])
    # Add channel dimension for CNN input.
    features = features[..., np.newaxis]

    # One-hot labels: real -> [1, 0], AI -> [0, 1].
    labels = np.array([[1, 0], [0, 1]])

    print('Demo data ready.')
    return features, labels


def train_demo_model():
    '''Train a toy model for the demo pipeline.'''
    features, labels = create_test_data()

    if features is None:
        print('No demo data available, skipping training.')
        return None

    model = build_model(input_shape=features.shape[1:])

    print('Training demo model...')

    model.fit(
        features,
        labels,
        epochs=10,
        batch_size=2,
        verbose=1,
    )

    model.save('ai_voice_detector_demo.h5')
    print('Saved model to ai_voice_detector_demo.h5')

    return model


def predict_audio(file_path, model):
    '''Predict label and confidence for a single audio file.'''
    try:
        print(f"Loading audio: {file_path}")
        y, _ = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)

        if len(y) < SAMPLE_RATE * DURATION:
            print(f"Audio is short; padding to {DURATION} seconds")
            y = np.pad(y, (0, SAMPLE_RATE * DURATION - len(y)), 'constant')

        print('Extracting features...')
        mel_spec = extract_features(y)

        base_name = os.path.splitext(os.path.basename(file_path))[0]
        visualize_features(mel_spec, f"Mel-spectrogram: {base_name}", f"{base_name}_mel_spec.png")

        # Add batch and channel dimensions.
        mel_spec = mel_spec[np.newaxis, ..., np.newaxis]

        print('Running model inference...')
        prediction = model.predict(mel_spec)[0]

        if prediction[0] > prediction[1]:
            return 'Real Human Voice', prediction[0]
        return 'AI-Generated Voice', prediction[1]

    except Exception as e:
        print(f"Prediction error: {e}")
        return None, None


def main():
    '''Load or train the demo model and run inference on test.wav.'''
    model_path = 'ai_voice_detector_demo.h5'

    if os.path.exists(model_path):
        from tensorflow.keras.models import load_model
        print(f"Loading existing model: {model_path}")
        model = load_model(model_path)
    else:
        print('No model found, training a demo model...')
        model = train_demo_model()

        if model is None:
            print('Demo training failed; provide test.wav and try again.')
            return

    test_file = 'test.wav'

    if os.path.exists(test_file):
        result, confidence = predict_audio(test_file, model)

        if result:
            print('\nPrediction result:')
            print(f"Label: {result}")
            print(f"Confidence: {confidence:.4f} ({confidence * 100:.2f}%)")
    else:
        print(f"Missing {test_file}; please add a WAV file to run the demo")


if __name__ == '__main__':
    main()
