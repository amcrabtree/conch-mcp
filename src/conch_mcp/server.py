"""FastMCP server for CONCH WSI analysis."""

from typing import List, Optional
import logging
from pathlib import Path
import torch
import json
import base64
import io
from PIL import Image

from fastmcp import FastMCP
from pydantic import Field
from huggingface_hub import hf_hub_download

from .wsi_processing import WSIProcessor
from .conch_model import CONCHClassifier
from .utils import write_results_to_csv, validate_file_path, ensure_directory_exists, get_model_path


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastMCP server
mcp = FastMCP("CONCH WSI Analyzer")

# Server state for model configuration
class ServerConfig:
    """Shared server configuration."""
    batch_size: int = 32
    device: str = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
    model_cache_dir: str = './models'
    num_workers: int = 4

config = ServerConfig()

# Global model cache for image similarity
_SIMILARITY_MODEL_CACHE = {}


@mcp.tool()
async def process_wsi(
    wsi_path: str = Field(description="Path to whole slide image file"),
    category_terms: List[str] = Field(description="Category terms for classification (e.g., ['tumor', 'stroma', 'clot', 'background'])"),
    output_csv_path: str = Field(description="Path to save results CSV"),
    tile_size: int = Field(default=224, description="Size of square tiles in pixels"),
    tile_spacing: int = Field(default=224, description="Spacing between tile centers"),
    magnification: Optional[float] = Field(default=None, description="Target magnification level (e.g., 20.0 for 20x)"),
    tissue_threshold: float = Field(default=0.5, description="Minimum tissue fraction in tile to include (0.0-1.0)")
) -> str:
    """
    Process a whole slide image: generate tissue mask, extract tiles, and perform
    zero-shot classification using the CONCH model.

    Returns success message with tile count and output path.
    """
    try:
        # Validate inputs
        wsi_file = validate_file_path(wsi_path, must_exist=True)
        output_path = Path(output_csv_path).resolve()
        ensure_directory_exists(str(output_path.parent))

        if not category_terms:
            raise ValueError("category_terms cannot be empty")

        logger.info(f"Processing WSI: {wsi_file}")
        logger.info(f"Category terms: {category_terms}")

        # Initialize WSI processor
        with WSIProcessor(str(wsi_file)) as wsi:
            # Get pyramid level for magnification
            level = wsi.get_best_level_for_magnification(magnification)
            logger.info(f"Using pyramid level {level}")

            # Generate tissue mask
            logger.info("Generating tissue mask...")
            wsi.generate_tissue_mask()

            # Get filtered tile coordinates
            logger.info("Calculating tile coordinates...")
            tile_coords = wsi.get_filtered_tile_coordinates(
                tile_size=tile_size,
                tile_spacing=tile_spacing,
                tissue_threshold=tissue_threshold,
                level=level
            )

            total_tiles = len(tile_coords)
            logger.info(f"Found {total_tiles} tiles with sufficient tissue")

            if total_tiles == 0:
                return "No tiles found with sufficient tissue content. Try adjusting tissue_threshold."

            # Initialize CONCH model
            logger.info("Loading CONCH model...")
            classifier = CONCHClassifier(
                model_cache_dir=config.model_cache_dir,
                device=config.device
            )
            try:
                classifier.load_model()
            except Exception as e:
                error_msg = str(e)
                if "not found" in error_msg:
                    return (
                        "CONCH model not found. Please download it first using the download_conch_model tool.\n\n"
                        f"Error: {error_msg}"
                    )
                raise

            # Pre-encode text embeddings (only once)
            logger.info("Encoding category terms...")
            text_embeddings = classifier.encode_text(category_terms)

            # Process tiles in batches
            results = []
            batch_size = config.batch_size

            for i in range(0, total_tiles, batch_size):
                batch_coords = tile_coords[i:i + batch_size]
                batch_end = min(i + batch_size, total_tiles)

                # Send progress notification
                progress_msg = f"Processing tiles {i + 1}-{batch_end}/{total_tiles}"
                logger.info(progress_msg)

                # Extract tiles for this batch
                batch_images = []
                for x, y in batch_coords:
                    tile_img = wsi.extract_tile(x, y, tile_size, level)
                    batch_images.append(tile_img)

                # Classify batch
                try:
                    probabilities = classifier.classify_batch(batch_images, text_embeddings)

                    # Store results
                    for j, (x, y) in enumerate(batch_coords):
                        results.append({
                            'tile_x': x,
                            'tile_y': y,
                            'probabilities': probabilities[j].tolist()
                        })

                except torch.cuda.OutOfMemoryError:
                    classifier.clear_cache()
                    raise RuntimeError(
                        f"GPU out of memory. Try reducing batch_size (current: {batch_size}) "
                        "using configure_model_parameters or switch to CPU."
                    )

            # Write results to CSV
            logger.info(f"Writing results to {output_path}")
            write_results_to_csv(results, str(output_path), category_terms)

            # Clean up
            classifier.clear_cache()

        success_msg = f"Successfully processed {total_tiles} tiles. Results saved to {output_path}"
        logger.info(success_msg)
        return success_msg

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        return f"Error: {e}"
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        return f"Error: {e}"


@mcp.tool()
async def preview_tissue_mask(
    wsi_path: str = Field(description="Path to WSI"),
    output_image_path: str = Field(description="Path to save mask PNG"),
    downsample_factor: int = Field(default=32, description="Downsample factor for faster processing")
) -> str:
    """
    Generate and save a tissue mask preview for quality control.

    Returns path to saved mask and tissue percentage.
    """
    try:
        # Validate inputs
        wsi_file = validate_file_path(wsi_path, must_exist=True)
        output_path = Path(output_image_path).resolve()
        ensure_directory_exists(str(output_path.parent))

        logger.info(f"Generating tissue mask for: {wsi_file}")

        # Process
        with WSIProcessor(str(wsi_file)) as wsi:
            wsi.generate_tissue_mask(downsample=downsample_factor)
            tissue_percentage = wsi.save_tissue_mask_preview(str(output_path))

        result_msg = f"Tissue mask saved to {output_path}. Tissue coverage: {tissue_percentage:.2f}%"
        logger.info(result_msg)
        return result_msg

    except Exception as e:
        logger.error(f"Mask generation failed: {e}")
        return f"Error: {e}"


@mcp.tool()
async def get_wsi_metadata(
    wsi_path: str = Field(description="Path to WSI")
) -> dict:
    """
    Extract WSI metadata without processing.

    Returns metadata including dimensions, magnification, vendor, etc.
    """
    try:
        wsi_file = validate_file_path(wsi_path, must_exist=True)

        with WSIProcessor(str(wsi_file)) as wsi:
            metadata = wsi.get_metadata()

        logger.info(f"Retrieved metadata for: {wsi_file}")
        return metadata

    except Exception as e:
        logger.error(f"Metadata extraction failed: {e}")
        return {"error": str(e)}


@mcp.tool()
async def image_similarity_match(
    image_data: str = Field(description="Base64-encoded image data or file path"),
    search_terms: List[str] = Field(description="Text terms to compare against the image"),
    is_base64: bool = Field(default=False, description="Whether image_data is base64-encoded")
) -> str:
    """
    Calculate similarity scores between an image and text terms using CONCH model.

    Returns JSON with search terms and their similarity scores, sorted descending.
    """
    from conch.open_clip_custom import create_model_from_pretrained, tokenize, get_tokenizer

    global _SIMILARITY_MODEL_CACHE

    try:
        # Load image
        if is_base64:
            image_bytes = base64.b64decode(image_data)
            image = Image.open(io.BytesIO(image_bytes))
        else:
            image_path = validate_file_path(image_data, must_exist=True)
            image = Image.open(str(image_path))

        # Set device
        device = torch.device(config.device)

        # Load model if not cached
        if "model" not in _SIMILARITY_MODEL_CACHE:
            model_path = get_model_path(config.model_cache_dir)

            if model_path is None:
                raise ValueError("CONCH model not found. Please download it first using the download_conch_model tool.")

            model, preprocess = create_model_from_pretrained(
                'conch_ViT-B-16',
                checkpoint_path=str(model_path)
            )
            model.eval()

            _SIMILARITY_MODEL_CACHE["model"] = model
            _SIMILARITY_MODEL_CACHE["preprocess"] = preprocess

        model = _SIMILARITY_MODEL_CACHE["model"].to(device)
        preprocess = _SIMILARITY_MODEL_CACHE["preprocess"]

        # Process image
        image_tensor = preprocess(image).unsqueeze(0).to(device)

        # Tokenize text
        tokenizer = get_tokenizer()
        tokenized_prompts = tokenize(texts=search_terms, tokenizer=tokenizer).to(device)

        # Inference
        with torch.inference_mode():
            image_embeddings = model.encode_image(image_tensor)
            text_embeddings = model.encode_text(tokenized_prompts)
            sim_scores = (image_embeddings @ text_embeddings.T).squeeze(0)

        # Sort and format
        ranked_scores, ranked_indices = torch.sort(sim_scores, descending=True)

        results = [
            {
                "search_term": search_terms[idx.item()],
                "similarity_score": round(score.item(), 4)
            }
            for idx, score in zip(ranked_indices, ranked_scores)
        ]

        return json.dumps(results, indent=2)

    except Exception as e:
        logger.error(f"Image similarity matching failed: {e}")
        return json.dumps({"error": str(e)})


@mcp.tool()
async def download_conch_model(
    hf_token: str = Field(description="HuggingFace token for authentication"),
    cache_dir: Optional[str] = Field(default=None, description="Directory to save model (defaults to server config)")
) -> str:
    """
    Download CONCH model from HuggingFace.

    Returns download status and model location.
    """
    try:
        target_dir = Path(cache_dir) if cache_dir else Path(config.model_cache_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Downloading CONCH model to {target_dir}")

        # Download model
        model_path = hf_hub_download(
            repo_id="MahmoodLab/CONCH",
            filename="pytorch_model.bin",
            token=hf_token,
            cache_dir=str(target_dir)
        )

        success_msg = f"Successfully downloaded CONCH model to {model_path}"
        logger.info(success_msg)
        return success_msg

    except Exception as e:
        error_msg = f"Failed to download model: {str(e)}"
        logger.error(error_msg)
        return error_msg


@mcp.tool()
async def configure_model_parameters(
    batch_size: Optional[int] = Field(default=None, description="Batch size for inference"),
    device: Optional[str] = Field(default=None, description="Device: 'cuda' or 'cpu'"),
    model_cache_dir: Optional[str] = Field(default=None, description="Directory for model weights"),
    num_workers: Optional[int] = Field(default=None, description="DataLoader workers")
) -> dict:
    """
    Update model inference settings.

    Returns current configuration.
    """
    import torch

    try:
        # Update config
        if batch_size is not None:
            if batch_size <= 0:
                raise ValueError("batch_size must be positive")
            config.batch_size = batch_size

        if device is not None:
            if device not in ['cuda', 'cpu']:
                raise ValueError("device must be 'cuda' or 'cpu'")
            if device == 'cuda' and not torch.cuda.is_available():
                raise ValueError("CUDA not available on this system")
            config.device = device

        if model_cache_dir is not None:
            config.model_cache_dir = model_cache_dir
            ensure_directory_exists(model_cache_dir)

        if num_workers is not None:
            if num_workers < 0:
                raise ValueError("num_workers must be non-negative")
            config.num_workers = num_workers

        # Return current config
        current_config = {
            'batch_size': config.batch_size,
            'device': config.device,
            'model_cache_dir': config.model_cache_dir,
            'num_workers': config.num_workers,
            'cuda_available': torch.cuda.is_available()
        }

        logger.info(f"Configuration updated: {current_config}")
        return current_config

    except Exception as e:
        logger.error(f"Configuration update failed: {e}")
        return {"error": str(e)}


@mcp.prompt()
def conch_usage_guide() -> str:
    """Guide for using CONCH MCP tools."""
    return """This server provides CONCH model tools for computational pathology:

**For whole slide images (WSI):**
- Use `process_wsi` to tile and classify entire slides
- Use `preview_tissue_mask` for QC before processing
- Use `get_wsi_metadata` to inspect slide properties

**For single images/patches:**
- Use `image_similarity_match` to compare an image against text terms
- Accepts file paths or base64-encoded images
- Returns ranked similarity scores

**Configuration:**
- Use `configure_model_parameters` to adjust batch size, device (GPU/CPU), etc.
"""


def main():
    """Run the MCP server."""
    import asyncio

    logger.info("Starting CONCH MCP Server...")
    logger.info(f"Initial configuration: batch_size={config.batch_size}, device={config.device}")

    # Run the server
    mcp.run()


if __name__ == "__main__":
    main()
