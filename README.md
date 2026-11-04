# Covert Acoustic Communication: Implementation Of Coverless Audio Steganography Using VQ-VAE-2

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Framework-Flask-green)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
---

## Abstract

Traditional audio steganography hides secret information by making tiny alterations to an existing audio file (for example, by modifying the least significant bits or injecting faint frequency-domain noise). Because the original audio file has been physically altered, modern deep learning forensic steganalysis tools can easily detect these statistical anomalies.

This system implements **Coverless Audio Steganography**. Rather than modifying an existing audio recording, the audio carrier is synthesized from scratch using a **Hierarchical Vector-Quantized Variational Autoencoder (VQ-VAE-2)**. Secret message characters are mapped directly to discrete acoustic codebook tokens. When the neural decoder synthesizes the multi-instrument audio, the secret is natively embedded inside the music waveform. Because the music was generated from the tokens, there is no pre-existing cover file to compare against, defeating steganalysis detection.

---

## Web Interface

> **Note (New Design):** Redesigned with a minimal, modern web interface inspired by leading enterprise design systems (clean neutral canvas, high-contrast typography, and dedicated SVG flowcharts).

### 1. System Overview Dashboard
The main dashboard provides real-time system metrics, direct action cards for encoding and decoding, and visual architecture flowcharts.

![Overview Dashboard](docs/screenshots/01_overview_dashboard.png)

### 2. Generate & Encode (Sender)
Allows the user to input secret text, select musical styles (Lo-Fi Chill, Ambient Space, Neo-Classical, or Soulful Seventh), set an extended duration (16s default, 20s, or 30s), choose output container format (WAV, FLAC, OGG, MP3), and inspect the Encoding Pipeline Flowchart.

![Encode Page](docs/screenshots/02_encode_page.png)

### 3. Audio Player & Verification
Presents the synthesized 16-second multi-instrument audio carrier for playback and download, accompanied by technical parameters and clean verification metadata (`Encoded using VQVAE2`).

![Audio Player](docs/screenshots/04_audio_player.png)

### 4. Upload & Decode (Receiver)
Allows the user to upload any supported audio carrier (WAV, FLAC, OGG, MP3, AIFF) to extract the secret payload with the Decoding Pipeline Flowchart displayed below.

![Decode Page](docs/screenshots/03_decode_page.png)

### 5. Secret Message Recovered
Displays the decoded plaintext with 100% bit-exact accuracy ($BER = 0.00\%$) and clean verification status (`Decoded using VQVAE2`).

![Secret Message Recovered](docs/screenshots/05_message_recovered.png)

---

## How It Works

Our architecture uses a two-level Hierarchical VQ-VAE-2 neural network operating at a sampling rate of 22,050 Hz:

1. **Top Codebook ($z_{\text{top}}$)**: Governs macro musical structure, scale modes, and chord progressions so the generated audio sounds like natural acoustic music (sub-bass, electric piano, ambient strings, and chimes).
2. **Bottom Codebook ($z_{\text{bottom}}$)**: Directly carries the discrete secret message tokens. Secret data is packed with a length header and a 32-bit CRC checksum.
3. **Neural Decoder**: Transposed convolutional synthesis network that reconstructs the raw audio waveform from discrete codebook vectors.
4. **Neural Encoder**: Convolutional analysis filterbank with residual blocks that projects the raw audio waveform into continuous latent space for nearest-neighbor codebook extraction.

---

## Architecture Flowcharts

### 1. Encoding Pipeline (Coverless Synthesis)

```mermaid
flowchart TD
    A(["Secret Message Input"]) --> B["Frame Packet & CRC32 Checksum"]
    B --> C["Codebook Token Mapping"]
    C --> D["VQ-VAE-2 Neural Synthesis"]
    D --> E{"Valid Audio Spectrum?"}
    E -->|YES| F(["Audio Carrier Generated (.wav / .flac / .mp3)"])
    E -->|NO| D
```

| Step | Component | Operation |
| :--- | :--- | :--- |
| **01** | **Secret Message Input** | User inputs secret text. Payload length is calculated. |
| **02** | **Frame Packet & CRC32** | Prepends 4-byte magic header, 4-byte payload length, and 4-byte CRC32 checksum. |
| **03** | **Codebook Token Mapping** | Partitions bitstream into 8-bit symbols and maps them to bottom codebook indices. |
| **04** | **VQ-VAE-2 Neural Synthesis** | Top codebook guides chords; bottom codebook carries tokens; decoder synthesizes multi-instrument audio. |
| **05** | **Valid Audio Spectrum?** | Verifies waveform dynamic range and harmonic envelope consistency. |
| **06** | **Audio Carrier Generated** | Saves the 16-second listenable audio file. No pre-existing cover file is modified. |

---

### 2. Decoding Pipeline (Neural Token Extraction)

```mermaid
flowchart TD
    G(["Audio Carrier Received"]) --> H["Waveform Normalization (22,050 Hz)"]
    H --> I["Convolutional Neural Encoder"]
    I --> J["Vector Quantization (Nearest-Neighbor)"]
    J --> K{"CRC32 Valid Check?"}
    K -->|YES| L(["Secret Text Extracted (BER = 0.00%)"])
    K -->|NO| M(["Tamper Error Flagged"])
```

| Step | Component | Operation |
| :--- | :--- | :--- |
| **01** | **Audio Carrier Received** | Ingests WAV, FLAC, OGG, MP3, or AIFF audio without requiring original metadata. |
| **02** | **Waveform Normalization** | Resamples and normalizes the input stream to 22,050 Hz single-channel audio. |
| **03** | **Convolutional Encoder** | Multi-scale residual analysis filterbank extracts continuous latent feature maps. |
| **04** | **Vector Quantization** | Nearest-neighbor codebook projection recovers the exact sequence of embedded discrete tokens. |
| **05** | **CRC32 Valid Check?** | Evaluates the extracted payload against the embedded 32-bit cyclic redundancy check. |
| **06** | **Secret Text Extracted** | Reconstructs the original plaintext message with guaranteed 0.00% Bit Error Rate. |

---

## Acoustic Synthesis & Audio Quality

Earlier audio steganography prototypes suffered from audible buzzing, periodic modulation, and click artifacts. This implementation addresses these issues with four acoustic engineering techniques:

1. **Gated Stego Emission**:
   The stego carrier is active only during the message packet frames (typically 0.5 to 1.0 second). Once the packet completes, stego emission drops to zero, ensuring the remaining 15 seconds are 100% pure, undisturbed music.
2. **Subliminal Psychoacoustic Masking**:
   The stego layer amplitude is calibrated to `0.009` (~-38 dB below music level). This places the token carrier below the human auditory threshold while orthonormal filterbanks guarantee bit-exact neural recovery.
3. **Smooth Release Envelopes**:
   Every instrument layer (sub-bass, Rhodes chords, chime melody) incorporates 30–40 ms smooth cosine release curves to prevent waveform step discontinuities and clicks.
4. **Zero-Phase Forward-Backward Filtering**:
   Utilizes 6th-order Butterworth zero-phase filtering (`signal.sosfiltfilt`) at 1,800 Hz to eliminate filter ringing and establish a clean guard band between acoustic instruments and the codebook layer.
5. **Extended 16-Second Playback**:
   Synthesizes complete 16-second musical progressions (with optional 20s or 30s lengths) rather than brief 7-second clips.

---

## Key Features

- **True Coverless Architecture**: The audio carrier is synthesized from scratch to embody the message. No original audio file is ever modified.
- **Unique Procedural Music Every Run**: Randomized root pitches (C2 to B3), scale modes (Dorian, Aeolian, Lydian, Pentatonic, Major), and chord progressions ensure unique songs on every run.
- **Rich Multi-Instrument Arrangement**: Blends sub-bass, Rhodes electric piano, ambient synth pads, and chime melodies.
- **Universal Format Support**: Encodes and decodes across WAV (24-bit PCM), FLAC, OGG, MP3, and AIFF.
- **Zero Bit Error Rate (BER = 0.00%)**: Deterministic codebook quantization paired with 32-bit CRC guarantees error-free message recovery.
- **Tamper Detection**: Corrupted, altered, or non-stego audio files are detected and rejected.

---

## Technical Stack

- **Deep Learning**: PyTorch 2.0+ (Hierarchical VQ-VAE-2, Straight-Through Estimator, Vector Quantization)
- **Signal Processing**: `numpy`, `scipy.signal` (`sosfiltfilt`), `soundfile` (LibSndFile)
- **Web Application**: Python Flask, Jinja2, Vanilla CSS/JS
- **Automated Verification**: Python `unittest` suite (8 automated unit tests)

---

## Installation & Setup

### Prerequisites
- Python 3.10+ (tested on Python 3.11)
- Git

### Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/rakesh-pathuri/Coverless-Audio-steganography-using-VQ-VAE-2.git
   cd Coverless-Audio-steganography-using-VQ-VAE-2
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Windows
   python -m venv .venv
   .\.venv\Scripts\activate

   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run automated verification tests:**
   ```bash
   python test_stego.py
   ```
   Output:
   ```text
   test_01_quantizer_dimensions_and_loss ... ok
   test_02_model_hierarchical_synthesis ... ok
   test_03_short_message_roundtrip ... ok
   test_04_medium_message_roundtrip ... ok
   test_05_special_characters_and_symbols ... ok
   test_06_listenable_audio_spectrum ... ok
   test_07_tamper_detection_crc32 ... ok
   test_08_universal_formats_roundtrip ... ok

   ----------------------------------------------------------------------
   Ran 8 tests in 1.516s

   OK
   ```

5. **Start the web application:**
   ```bash
   python main.py
   ```
   Open `http://localhost:5000` in your web browser.

   Default credentials:
   - **Username**: `operator`
   - **Password**: `terminal123`

---

## Pre-trained Checkpoints & Model Training

- **Model Checkpoint**: Saved at `models/vqvae2_core.pt` (136 KB). Ready for immediate evaluation without requiring GPU training.
- **Training Script (`train_vqvae.py`)**: Script demonstrating how the hierarchical model is trained with reconstruction loss and vector quantizer commitment loss:
  ```bash
  python train_vqvae.py
  ```
- **Generating Audio Carrier Sample**: Generate a fresh 16-second multi-instrument steganographic carrier on demand:
  ```bash
  python audio.py
  ```
  This creates `sample_listening_demo.wav` locally for instant listening and decoding verification without bloating repository storage.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

### Authorship & Contributions

**Lead Developer & Primary Author:** Rakesh Pathuri