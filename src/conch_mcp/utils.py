"""Utility functions for CONCH MCP server."""

from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
from pathlib import Path
import glob


def generate_tile_coordinates(
    width: int,
    height: int,
    tile_size: int,
    tile_spacing: int
) -> List[tuple[int, int]]:
    """
    Generate grid of tile coordinates based on spacing.

    Args:
        width: Width of the region to tile
        height: Height of the region to tile
        tile_size: Size of square tiles in pixels
        tile_spacing: Spacing between tile centers

    Returns:
        List of (x, y) coordinates for top-left corner of each tile
    """
    coordinates = []

    # Generate grid of coordinates
    x = 0
    while x + tile_size <= width:
        y = 0
        while y + tile_size <= height:
            coordinates.append((x, y))
            y += tile_spacing
        x += tile_spacing

    return coordinates


def calculate_tissue_fraction(
    tile_mask: np.ndarray
) -> float:
    """
    Calculate fraction of tissue pixels in a tile mask.

    Args:
        tile_mask: Binary mask where 1 = tissue, 0 = background

    Returns:
        Fraction of tissue pixels (0.0 to 1.0)
    """
    if tile_mask.size == 0:
        return 0.0

    return np.sum(tile_mask > 0) / tile_mask.size


def write_results_to_csv(
    results: List[Dict[str, Any]],
    output_path: str,
    category_terms: List[str]
) -> None:
    """
    Write tile processing results to CSV.

    Args:
        results: List of dicts with keys 'tile_x', 'tile_y', 'probabilities'
        output_path: Path to save CSV file
        category_terms: List of category term names for column headers
    """
    # Prepare data for DataFrame
    data = []
    for result in results:
        row = {
            'tile_x': result['tile_x'],
            'tile_y': result['tile_y']
        }
        # Add probability columns
        for i, term in enumerate(category_terms):
            prob_key = f'{term}_prob'
            row[prob_key] = result['probabilities'][i]
        data.append(row)

    # Create DataFrame and save
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)


def validate_file_path(file_path: str, must_exist: bool = True) -> Path:
    """
    Validate and convert file path to Path object.

    Args:
        file_path: String path to validate
        must_exist: If True, raise error if file doesn't exist

    Returns:
        Validated Path object

    Raises:
        FileNotFoundError: If must_exist=True and file doesn't exist
        ValueError: If path is empty or invalid
    """
    if not file_path:
        raise ValueError("File path cannot be empty")

    path = Path(file_path).resolve()

    if must_exist and not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return path


def ensure_directory_exists(dir_path: str) -> Path:
    """
    Ensure directory exists, creating it if necessary.

    Args:
        dir_path: Directory path

    Returns:
        Path object for the directory
    """
    path = Path(dir_path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_model_path(cache_dir: Optional[str] = None) -> Optional[Path]:
    """
    Get path to downloaded CONCH model if it exists.

    Args:
        cache_dir: Optional cache directory to check (defaults to ./models)

    Returns:
        Path to model file if found, None otherwise
    """
    if cache_dir is None:
        cache_dir = "./models"

    cache_path = Path(cache_dir).resolve()

    # Check for model in standard HuggingFace cache structure
    hf_cache_pattern = str(cache_path / "models--MahmoodLab--CONCH" / "snapshots" / "*" / "pytorch_model.bin")
    matches = glob.glob(hf_cache_pattern)
    if matches:
        return Path(matches[0])

    # Check for direct model file
    direct_path = cache_path / "pytorch_model.bin"
    if direct_path.exists():
        return direct_path

    return None
