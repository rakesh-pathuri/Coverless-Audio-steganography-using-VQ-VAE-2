"""
Comprehensive Verification & Test Suite for VQ-VAE-2 Audio Steganography
========================================================================
Validates the hierarchical neural network, coverless codebook mapping,
audio listenability / harmonic spectrum, and bit-exact message recovery.
"""

import os
import unittest
import numpy as np
import soundfile as sf
import torch

from audio import (
    HierarchicalVQVAE2,
    HierarchicalVQVAE2Steganography,
    VectorQuantizer,
    MAGIC_HEADER,
)


class TestVQVAE2Steganography(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = HierarchicalVQVAE2Steganography()
        cls.test_wav = "test_run_temp.wav"

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(cls.test_wav):
            try:
                os.remove(cls.test_wav)
            except Exception:
                pass

    def test_01_quantizer_dimensions_and_loss(self):
        """Verify VectorQuantizer straight-through estimator and commitment loss."""
        vq = VectorQuantizer(num_embeddings=256, embedding_dim=32)
        x = torch.randn(2, 32, 50)
        quantized, indices, loss = vq(x)

        self.assertEqual(quantized.shape, x.shape)
        self.assertEqual(indices.shape, (2, 50))
        self.assertGreaterEqual(loss.item(), 0.0)
        self.assertTrue(torch.all(indices >= 0) and torch.all(indices < 256))

    def test_02_model_hierarchical_synthesis(self):
        """Verify Hierarchical VQ-VAE-2 synthesis from discrete codebook indices."""
        model = self.engine.model
        top_idx = torch.randint(0, 256, (1, 10), device=self.engine.device)
        bottom_idx = torch.randint(0, 256, (1, 40), device=self.engine.device)

        with torch.no_grad():
            waveform = model.decode_hierarchical(top_idx, bottom_idx)

        self.assertEqual(waveform.dim(), 3)
        self.assertEqual(waveform.shape[0], 1)
        self.assertEqual(waveform.shape[1], 1)
        # Transposed convolution with padding yields (T - 1) * hop_size samples
        expected_samples = (40 - 1) * model.hop_size
        self.assertEqual(waveform.shape[2], expected_samples)

    def test_03_short_message_roundtrip(self):
        """Verify bit-exact recovery of short secret payload."""
        message = "SecretKey_2026"
        self.engine.embed_message(message, output_file=self.test_wav, genre="lofi", duration=6.0)
        recovered = self.engine.extract_message(self.test_wav)
        self.assertEqual(recovered, message)

    def test_04_medium_message_roundtrip(self):
        """Verify bit-exact recovery of medium academic text."""
        message = (
            "Coverless Audio Steganography directly synthesizes carrier sound from "
            "discrete VQ-VAE-2 codebook tokens, bypassing statistical steganalysis."
        )
        self.engine.embed_message(message, output_file=self.test_wav, genre="ambient", duration=8.0)
        recovered = self.engine.extract_message(self.test_wav)
        self.assertEqual(recovered, message)

    def test_05_special_characters_and_symbols(self):
        """Verify bit-exact recovery of special characters, numbers, and punctuation."""
        message = "Alpha-Beta-Gamma: #12345! @$%^&*()_+~ {curly} [bracket] 99.9%"
        self.engine.embed_message(message, output_file=self.test_wav, genre="classical", duration=8.0)
        recovered = self.engine.extract_message(self.test_wav)
        self.assertEqual(recovered, message)

    def test_06_listenable_audio_spectrum(self):
        """
        Verify synthesized audio is clean, musical, and devoid of ultrasonic 17-19kHz screeching.
        The bulk of energy should reside comfortably in human musical range (100 Hz - 4000 Hz).
        """
        message = "Acoustic Listenability Verification"
        self.engine.embed_message(message, output_file=self.test_wav, genre="lofi", duration=6.0)

        audio, sr = sf.read(self.test_wav)
        fft = np.abs(np.fft.rfft(audio))
        freqs = np.fft.rfftfreq(len(audio), 1 / sr)

        # Energy in audible musical range
        audible_energy = np.sum(fft[(freqs >= 100) & (freqs <= 4000)] ** 2)
        # Energy above 10kHz
        high_energy = np.sum(fft[freqs >= 10000] ** 2)

        ratio = audible_energy / (high_energy + 1e-12)
        # Musical energy must strongly dominate
        self.assertGreater(ratio, 10.0, f"Expected audible musical dominance, got ratio {ratio:.2f}")

        # Peak normalization check
        self.assertLessEqual(np.max(np.abs(audio)), 0.90)

    def test_07_tamper_detection_crc32(self):
        """Verify that corrupted or non-stego audio raises appropriate error."""
        noise = np.random.uniform(-0.1, 0.1, 22050 * 2).astype(np.float32)
        noise_file = "corrupted_temp.wav"
        sf.write(noise_file, noise, 22050, subtype="PCM_24")

        try:
            with self.assertRaises(ValueError):
                self.engine.extract_message(noise_file)
        finally:
            if os.path.exists(noise_file):
                os.remove(noise_file)

    def test_08_universal_formats_roundtrip(self):
        """Verify bit-exact recovery across multiple audio container formats (WAV, FLAC, OGG)."""
        message = "Multi-Format Verification: WAV, FLAC, OGG Supported."
        for fmt in ["wav", "flac", "ogg"]:
            temp_file = f"test_format_temp.{fmt}"
            try:
                self.engine.embed_message(message, output_file=temp_file, duration=8.0)
                recovered = self.engine.extract_message(temp_file)
                self.assertEqual(recovered, message, f"Failed on format: {fmt}")
            finally:
                if os.path.exists(temp_file):
                    os.remove(temp_file)


if __name__ == "__main__":
    suite = unittest.TestLoader().loadTestsFromTestCase(TestVQVAE2Steganography)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        exit(1)
