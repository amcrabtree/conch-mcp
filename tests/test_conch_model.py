"""Unit tests for CONCH model classifier."""

import pytest
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from conch_mcp.conch_model import CONCHClassifier


@pytest.fixture
def mock_model():
    """Mock CONCH model."""
    model = MagicMock()

    # Mock encode_text
    def encode_text(tokens):
        batch_size = tokens.shape[0]
        return torch.randn(batch_size, 512)  # Typical embedding dim
    model.encode_text = encode_text

    # Mock encode_image
    def encode_image(images):
        batch_size = images.shape[0]
        return torch.randn(batch_size, 512)
    model.encode_image = encode_image

    model.eval = Mock(return_value=model)
    model.to = Mock(return_value=model)

    return model


@pytest.fixture
def sample_images():
    """Create sample PIL images for testing."""
    images = []
    for i in range(3):
        img = Image.new('RGB', (224, 224), color=(i*50, i*50, i*50))
        images.append(img)
    return images


class TestCONCHClassifierInit:
    """Test classifier initialization."""

    def test_init_default_device(self, tmp_path):
        """Test initialization with default device."""
        classifier = CONCHClassifier(model_cache_dir=str(tmp_path))

        assert classifier.device.type in ['cuda', 'cpu']
        assert classifier.model is None
        assert classifier.model_cache_dir.exists()

    def test_init_cpu_device(self, tmp_path):
        """Test initialization with CPU device."""
        classifier = CONCHClassifier(model_cache_dir=str(tmp_path), device='cpu')

        assert classifier.device.type == 'cpu'

    @patch('torch.cuda.is_available')
    def test_init_cuda_device(self, mock_cuda, tmp_path):
        """Test initialization with CUDA device."""
        mock_cuda.return_value = True

        classifier = CONCHClassifier(model_cache_dir=str(tmp_path), device='cuda')

        assert classifier.device.type == 'cuda'

    def test_creates_cache_directory(self, tmp_path):
        """Test that cache directory is created."""
        cache_dir = tmp_path / "models"
        assert not cache_dir.exists()

        classifier = CONCHClassifier(model_cache_dir=str(cache_dir))

        assert cache_dir.exists()


class TestLoadModel:
    """Test model loading."""

    def test_load_model_no_cache_no_token(self, tmp_path):
        """Test error when no cached model and no token."""
        classifier = CONCHClassifier(model_cache_dir=str(tmp_path))

        with pytest.raises(Exception, match="Model file not found"):
            classifier.load_model(hf_token=None)

    @patch('conch_mcp.conch_model.create_model_from_pretrained')
    @patch('conch_mcp.conch_model.get_tokenizer')
    def test_load_model_with_cache(self, mock_tokenizer, mock_create_model, tmp_path, mock_model):
        """Test loading model from cache."""
        # Create fake cached model
        model_path = tmp_path / "pytorch_model.bin"
        model_path.write_bytes(b"fake model data")

        mock_create_model.return_value = (mock_model, lambda x: x)
        mock_tokenizer.return_value = Mock()

        classifier = CONCHClassifier(model_cache_dir=str(tmp_path))
        classifier.load_model()

        assert classifier.model is not None
        assert classifier.preprocess is not None
        assert classifier.tokenizer is not None
        mock_model.eval.assert_called_once()
        mock_model.to.assert_called_once()

    @patch('conch_mcp.conch_model.hf_hub_download')
    @patch('conch_mcp.conch_model.create_model_from_pretrained')
    @patch('conch_mcp.conch_model.get_tokenizer')
    def test_load_model_download_with_token(
        self, mock_tokenizer, mock_create_model, mock_download, tmp_path, mock_model
    ):
        """Test downloading model with HF token."""
        mock_download.return_value = str(tmp_path / "downloaded_model.bin")
        mock_create_model.return_value = (mock_model, lambda x: x)
        mock_tokenizer.return_value = Mock()

        classifier = CONCHClassifier(model_cache_dir=str(tmp_path))
        classifier.load_model(hf_token="fake_token")

        mock_download.assert_called_once_with(
            repo_id="MahmoodLab/CONCH",
            filename="pytorch_model.bin",
            use_auth_token="fake_token"
        )


class TestEncodeText:
    """Test text encoding."""

    @patch('conch_mcp.conch_model.create_model_from_pretrained')
    @patch('conch_mcp.conch_model.get_tokenizer')
    @patch('conch_mcp.conch_model.tokenize')
    def test_encode_text(self, mock_tokenize, mock_get_tokenizer, mock_create_model, tmp_path, mock_model):
        """Test encoding text to embeddings."""
        # Setup mocks
        model_path = tmp_path / "pytorch_model.bin"
        model_path.write_bytes(b"fake")

        mock_create_model.return_value = (mock_model, lambda x: x)
        mock_get_tokenizer.return_value = Mock()
        mock_tokenize.return_value = torch.zeros(2, 77)  # Typical token shape

        classifier = CONCHClassifier(model_cache_dir=str(tmp_path), device='cpu')
        classifier.load_model()

        texts = ["tumor", "stroma"]
        embeddings = classifier.encode_text(texts)

        assert isinstance(embeddings, torch.Tensor)
        assert embeddings.shape[0] == 2  # Batch size
        assert embeddings.shape[1] == 512  # Embedding dim

    @patch('conch_mcp.conch_model.create_model_from_pretrained')
    @patch('conch_mcp.conch_model.get_tokenizer')
    @patch('conch_mcp.conch_model.tokenize')
    def test_encode_single_text(self, mock_tokenize, mock_get_tokenizer, mock_create_model, tmp_path, mock_model):
        """Test encoding single text."""
        model_path = tmp_path / "pytorch_model.bin"
        model_path.write_bytes(b"fake")

        mock_create_model.return_value = (mock_model, lambda x: x)
        mock_get_tokenizer.return_value = Mock()
        mock_tokenize.return_value = torch.zeros(1, 77)

        classifier = CONCHClassifier(model_cache_dir=str(tmp_path), device='cpu')
        classifier.load_model()

        embeddings = classifier.encode_text(["tumor"])

        assert embeddings.shape[0] == 1


class TestEncodeImages:
    """Test image encoding."""

    @patch('conch_mcp.conch_model.create_model_from_pretrained')
    @patch('conch_mcp.conch_model.get_tokenizer')
    def test_encode_images(self, mock_get_tokenizer, mock_create_model, tmp_path, mock_model, sample_images):
        """Test encoding images to embeddings."""
        model_path = tmp_path / "pytorch_model.bin"
        model_path.write_bytes(b"fake")

        # Mock preprocess
        def mock_preprocess(img):
            return torch.randn(3, 224, 224)

        mock_create_model.return_value = (mock_model, mock_preprocess)
        mock_get_tokenizer.return_value = Mock()

        classifier = CONCHClassifier(model_cache_dir=str(tmp_path), device='cpu')
        classifier.load_model()

        embeddings = classifier.encode_images(sample_images)

        assert isinstance(embeddings, torch.Tensor)
        assert embeddings.shape[0] == 3  # Number of images
        assert embeddings.shape[1] == 512  # Embedding dim


class TestClassifyImages:
    """Test zero-shot classification."""

    @patch('conch_mcp.conch_model.create_model_from_pretrained')
    @patch('conch_mcp.conch_model.get_tokenizer')
    @patch('conch_mcp.conch_model.tokenize')
    def test_classify_images_probabilities(
        self, mock_tokenize, mock_get_tokenizer, mock_create_model, tmp_path, mock_model, sample_images
    ):
        """Test classification returns probabilities."""
        model_path = tmp_path / "pytorch_model.bin"
        model_path.write_bytes(b"fake")

        def mock_preprocess(img):
            return torch.randn(3, 224, 224)

        mock_create_model.return_value = (mock_model, mock_preprocess)
        mock_get_tokenizer.return_value = Mock()
        mock_tokenize.return_value = torch.zeros(2, 77)

        classifier = CONCHClassifier(model_cache_dir=str(tmp_path), device='cpu')
        classifier.load_model()

        category_terms = ["tumor", "stroma"]
        probs = classifier.classify_images(sample_images, category_terms, return_scores=False)

        assert isinstance(probs, np.ndarray)
        assert probs.shape == (3, 2)  # 3 images, 2 categories
        # Check probabilities sum to 1
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        # Check all values between 0 and 1
        assert np.all((probs >= 0) & (probs <= 1))

    @patch('conch_mcp.conch_model.create_model_from_pretrained')
    @patch('conch_mcp.conch_model.get_tokenizer')
    @patch('conch_mcp.conch_model.tokenize')
    def test_classify_images_scores(
        self, mock_tokenize, mock_get_tokenizer, mock_create_model, tmp_path, mock_model, sample_images
    ):
        """Test classification returns raw scores."""
        model_path = tmp_path / "pytorch_model.bin"
        model_path.write_bytes(b"fake")

        def mock_preprocess(img):
            return torch.randn(3, 224, 224)

        mock_create_model.return_value = (mock_model, mock_preprocess)
        mock_get_tokenizer.return_value = Mock()
        mock_tokenize.return_value = torch.zeros(2, 77)

        classifier = CONCHClassifier(model_cache_dir=str(tmp_path), device='cpu')
        classifier.load_model()

        category_terms = ["tumor", "stroma"]
        scores = classifier.classify_images(sample_images, category_terms, return_scores=True)

        assert isinstance(scores, np.ndarray)
        assert scores.shape == (3, 2)
        # Scores should not necessarily sum to 1 (unlike probabilities)


class TestClassifyBatch:
    """Test batch classification."""

    @patch('conch_mcp.conch_model.create_model_from_pretrained')
    @patch('conch_mcp.conch_model.get_tokenizer')
    def test_classify_batch(self, mock_get_tokenizer, mock_create_model, tmp_path, mock_model, sample_images):
        """Test batch classification with pre-computed text embeddings."""
        model_path = tmp_path / "pytorch_model.bin"
        model_path.write_bytes(b"fake")

        def mock_preprocess(img):
            return torch.randn(3, 224, 224)

        mock_create_model.return_value = (mock_model, mock_preprocess)
        mock_get_tokenizer.return_value = Mock()

        classifier = CONCHClassifier(model_cache_dir=str(tmp_path), device='cpu')
        classifier.load_model()

        # Pre-compute text embeddings
        text_embeddings = torch.randn(2, 512)

        probs = classifier.classify_batch(sample_images, text_embeddings)

        assert isinstance(probs, np.ndarray)
        assert probs.shape == (3, 2)  # 3 images, 2 categories
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


class TestGetDeviceInfo:
    """Test device information retrieval."""

    def test_get_device_info_cpu(self, tmp_path):
        """Test device info on CPU."""
        classifier = CONCHClassifier(model_cache_dir=str(tmp_path), device='cpu')

        info = classifier.get_device_info()

        assert 'device' in info
        assert 'cuda_available' in info
        assert info['device'] == 'cpu'

    @patch('torch.cuda.is_available')
    @patch('torch.cuda.get_device_name')
    @patch('torch.cuda.memory_allocated')
    @patch('torch.cuda.memory_reserved')
    def test_get_device_info_cuda(
        self, mock_mem_res, mock_mem_alloc, mock_device_name, mock_cuda_avail, tmp_path
    ):
        """Test device info with CUDA available."""
        mock_cuda_avail.return_value = True
        mock_device_name.return_value = "Tesla V100"
        mock_mem_alloc.return_value = 1024
        mock_mem_res.return_value = 2048

        classifier = CONCHClassifier(model_cache_dir=str(tmp_path), device='cpu')

        info = classifier.get_device_info()

        assert info['cuda_available'] is True
        assert 'cuda_device_name' in info
        assert 'cuda_memory_allocated' in info
        assert 'cuda_memory_reserved' in info


class TestClearCache:
    """Test GPU cache clearing."""

    @patch('torch.cuda.empty_cache')
    def test_clear_cache_cuda(self, mock_empty_cache, tmp_path):
        """Test cache clearing on CUDA device."""
        classifier = CONCHClassifier(model_cache_dir=str(tmp_path), device='cuda')

        classifier.clear_cache()

        mock_empty_cache.assert_called_once()

    @patch('torch.cuda.empty_cache')
    def test_clear_cache_cpu(self, mock_empty_cache, tmp_path):
        """Test cache clearing on CPU (should not call empty_cache)."""
        classifier = CONCHClassifier(model_cache_dir=str(tmp_path), device='cpu')

        classifier.clear_cache()

        mock_empty_cache.assert_not_called()
