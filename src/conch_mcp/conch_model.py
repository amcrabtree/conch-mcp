"""CONCH model loading and zero-shot classification."""

from typing import List, Optional
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from pathlib import Path
from huggingface_hub import hf_hub_download

# Import CONCH/OpenCLIP components
try:
    from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize
except ImportError:
    # Fallback to open_clip if conch package not available
    from open_clip import create_model_from_pretrained, get_tokenizer, tokenize


class CONCHClassifier:
    """CONCH model wrapper for zero-shot classification of pathology tiles."""

    def __init__(
        self,
        model_cache_dir: str = "./models",
        device: Optional[str] = None
    ):
        """
        Initialize CONCH classifier.

        Args:
            model_cache_dir: Directory to cache model weights
            device: Device to use ('cuda' or 'cpu'). Auto-detects if None.
        """
        self.model_cache_dir = Path(model_cache_dir)
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)

        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model = None
        self.preprocess = None
        self.tokenizer = None

    def load_model(self) -> None:
        """
        Load CONCH model from cache.

        Raises:
            Exception: If model not found or loading fails
        """
        from .utils import get_model_path

        model_path = get_model_path(str(self.model_cache_dir))

        if model_path is None:
            raise Exception(
                "CONCH model not found. Please download it first using the download_conch_model tool."
            )

        try:
            self.model, self.preprocess = create_model_from_pretrained(
                'conch_ViT-B-16',
                checkpoint_path=str(model_path)
            )

            self.model.eval()
            self.model.to(self.device)

            self.tokenizer = get_tokenizer()

        except Exception as e:
            raise Exception(f"Failed to load CONCH model: {e}")

    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """
        Encode text prompts to embeddings.

        Args:
            texts: List of text strings to encode

        Returns:
            Text embeddings tensor of shape (len(texts), embedding_dim)
        """
        if self.model is None:
            self.load_model()

        # Tokenize texts
        tokenized = tokenize(texts=texts, tokenizer=self.tokenizer).to(self.device)

        # Encode
        with torch.inference_mode():
            text_embeddings = self.model.encode_text(tokenized)

        return text_embeddings

    def encode_images(self, images: List[Image.Image]) -> torch.Tensor:
        """
        Encode images to embeddings.

        Args:
            images: List of PIL Images

        Returns:
            Image embeddings tensor of shape (len(images), embedding_dim)
        """
        if self.model is None:
            self.load_model()

        # Preprocess images
        image_tensors = [self.preprocess(img) for img in images]
        image_batch = torch.stack(image_tensors).to(self.device)

        # Encode
        with torch.inference_mode():
            image_embeddings = self.model.encode_image(image_batch)

        return image_embeddings

    def classify_images(
        self,
        images: List[Image.Image],
        category_terms: List[str],
        return_scores: bool = False
    ) -> np.ndarray:
        """
        Perform zero-shot classification on images.

        Args:
            images: List of PIL Images to classify
            category_terms: List of category names (e.g., ['tumor', 'stroma'])
            return_scores: If True, return raw similarity scores instead of probabilities

        Returns:
            Numpy array of shape (len(images), len(category_terms)) with probabilities
            or similarity scores for each category
        """
        if self.model is None:
            self.load_model()

        # Encode images
        image_embeddings = self.encode_images(images)

        # Encode text (cache for efficiency if same categories used repeatedly)
        text_embeddings = self.encode_text(category_terms)

        # Compute similarity scores via matrix multiplication
        # Embeddings are already normalized by CONCH
        sim_scores = (image_embeddings @ text_embeddings.T)  # Shape: [batch_size, num_categories]

        if return_scores:
            return sim_scores.cpu().numpy()

        # Convert to probabilities using softmax
        probabilities = F.softmax(sim_scores, dim=1)

        return probabilities.cpu().numpy()

    def classify_batch(
        self,
        image_batch: List[Image.Image],
        text_embeddings: torch.Tensor
    ) -> np.ndarray:
        """
        Classify a batch of images using pre-computed text embeddings.
        More efficient for processing many images with same categories.

        Args:
            image_batch: List of PIL Images
            text_embeddings: Pre-computed text embeddings from encode_text()

        Returns:
            Numpy array of probabilities, shape (batch_size, num_categories)
        """
        if self.model is None:
            self.load_model()

        # Encode images
        image_embeddings = self.encode_images(image_batch)

        # Compute similarity
        sim_scores = (image_embeddings @ text_embeddings.T)

        # Convert to probabilities
        probabilities = F.softmax(sim_scores, dim=1)

        return probabilities.cpu().numpy()

    def get_device_info(self) -> dict:
        """
        Get information about the current device.

        Returns:
            Dictionary with device information
        """
        info = {
            'device': str(self.device),
            'cuda_available': torch.cuda.is_available(),
        }

        if torch.cuda.is_available():
            info['cuda_device_name'] = torch.cuda.get_device_name(0)
            info['cuda_memory_allocated'] = torch.cuda.memory_allocated(0)
            info['cuda_memory_reserved'] = torch.cuda.memory_reserved(0)

        return info

    def clear_cache(self):
        """Clear GPU memory cache if using CUDA."""
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
