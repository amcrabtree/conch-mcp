"""WSI processing functions: loading, tissue masking, and tiling."""

from typing import List, Tuple, Optional
import numpy as np
import cv2
from PIL import Image
import openslide
from pathlib import Path

from .utils import generate_tile_coordinates, calculate_tissue_fraction


class WSIProcessor:
    """Handles whole slide image loading, tissue detection, and tiling."""

    def __init__(self, wsi_path: str):
        """
        Initialize WSI processor.

        Args:
            wsi_path: Path to whole slide image file

        Raises:
            FileNotFoundError: If WSI file doesn't exist
            openslide.OpenSlideError: If file cannot be opened
        """
        self.wsi_path = Path(wsi_path)
        if not self.wsi_path.exists():
            raise FileNotFoundError(f"WSI file not found: {wsi_path}")

        try:
            self.slide = openslide.OpenSlide(str(self.wsi_path))
            self.is_fallback = False
        except openslide.lowlevel.OpenSlideUnsupportedFormatError:
            self._load_with_tifffile()
            self.is_fallback = True
        except openslide.OpenSlideError as e:
            raise openslide.OpenSlideError(f"Cannot open WSI file: {e}")

        self.tissue_mask = None
        self.mask_downsample = None

    def _load_with_tifffile(self):
        """Fallback loader using tifffile for unsupported formats."""
        import tifffile

        img_data = tifffile.imread(str(self.wsi_path))
        if img_data.ndim == 2:
            img_data = np.stack([img_data] * 3, axis=-1)
        elif img_data.shape[-1] == 4:
            img_data = img_data[..., :3]

        self.fallback_image = Image.fromarray(img_data.astype(np.uint8))
        self.fallback_dims = self.fallback_image.size

    def get_metadata(self) -> dict:
        """
        Extract WSI metadata.

        Returns:
            Dictionary with metadata including dimensions, magnification, vendor, etc.
        """
        if self.is_fallback:
            return {
                'dimensions': self.fallback_dims,
                'level_count': 1,
                'level_dimensions': [self.fallback_dims],
                'level_downsamples': [1.0],
                'vendor': 'tifffile_fallback',
                'magnification': 'Unknown',
                'mpp_x': 'Unknown',
                'mpp_y': 'Unknown',
            }

        metadata = {
            'dimensions': self.slide.dimensions,
            'level_count': self.slide.level_count,
            'level_dimensions': self.slide.level_dimensions,
            'level_downsamples': self.slide.level_downsamples,
            'vendor': self.slide.properties.get(openslide.PROPERTY_NAME_VENDOR, 'Unknown'),
            'magnification': self.slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, 'Unknown'),
            'mpp_x': self.slide.properties.get(openslide.PROPERTY_NAME_MPP_X, 'Unknown'),
            'mpp_y': self.slide.properties.get(openslide.PROPERTY_NAME_MPP_Y, 'Unknown'),
        }
        return metadata

    def get_best_level_for_magnification(self, target_mag: Optional[float] = None) -> int:
        """
        Get the best pyramid level for a target magnification.

        Args:
            target_mag: Target magnification (e.g., 20.0 for 20x). If None, uses level 0.

        Returns:
            Level index (0 = highest resolution)
        """
        if self.is_fallback or target_mag is None:
            return 0

        try:
            base_mag = float(self.slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, 40))
        except (ValueError, TypeError):
            return 0

        # Find level with magnification closest to target
        target_downsample = base_mag / target_mag
        level = min(range(self.slide.level_count),
                   key=lambda i: abs(self.slide.level_downsamples[i] - target_downsample))
        return level

    def generate_tissue_mask(
        self,
        downsample: int = 32,
        kernel_size: int = 7
    ) -> np.ndarray:
        """
        Generate tissue mask using Otsu thresholding on grayscale.

        Args:
            downsample: Downsample factor for faster processing
            kernel_size: Size of morphological operation kernel

        Returns:
            Binary mask (uint8) where 255 = tissue, 0 = background
        """
        # Get thumbnail for tissue detection
        if self.is_fallback:
            width, height = self.fallback_dims
            thumb_width = width // downsample
            thumb_height = height // downsample
            thumbnail = self.fallback_image.resize((thumb_width, thumb_height))
        else:
            width, height = self.slide.dimensions
            thumb_width = width // downsample
            thumb_height = height // downsample
            thumbnail = self.slide.get_thumbnail((thumb_width, thumb_height))

        # Convert to numpy array and grayscale
        img_array = np.array(thumbnail)
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

        # Apply Otsu's thresholding
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Morphological operations to clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

        # Closing to fill small holes
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Opening to remove small noise
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

        # Find contours and filter by minimum area
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = (thumb_width * thumb_height) * 0.0001  # 0.01% of image

        # Create final mask with only large contours
        mask = np.zeros_like(binary)
        for contour in contours:
            if cv2.contourArea(contour) > min_area:
                cv2.drawContours(mask, [contour], -1, 255, -1)

        self.tissue_mask = mask
        self.mask_downsample = downsample
        return mask

    def save_tissue_mask_preview(self, output_path: str) -> float:
        """
        Save tissue mask as PNG with overlay.

        Args:
            output_path: Path to save mask image

        Returns:
            Tissue percentage in the slide
        """
        if self.tissue_mask is None:
            self.generate_tissue_mask()

        # Calculate tissue percentage
        tissue_percentage = (np.sum(self.tissue_mask > 0) / self.tissue_mask.size) * 100

        # Create colored overlay
        if self.is_fallback:
            width, height = self.fallback_dims
            thumb_width = width // self.mask_downsample
            thumb_height = height // self.mask_downsample
            thumbnail = self.fallback_image.resize((thumb_width, thumb_height))
        else:
            width, height = self.slide.dimensions
            thumb_width = width // self.mask_downsample
            thumb_height = height // self.mask_downsample
            thumbnail = self.slide.get_thumbnail((thumb_width, thumb_height))
        thumbnail_array = np.array(thumbnail)

        # Create red overlay for tissue regions
        overlay = thumbnail_array.copy()
        overlay[self.tissue_mask > 0] = overlay[self.tissue_mask > 0] * 0.7 + np.array([255, 0, 0]) * 0.3

        # Save
        Image.fromarray(overlay.astype(np.uint8)).save(output_path)

        return tissue_percentage

    def get_filtered_tile_coordinates(
        self,
        tile_size: int,
        tile_spacing: int,
        tissue_threshold: float = 0.5,
        level: int = 0
    ) -> List[Tuple[int, int]]:
        """
        Get tile coordinates filtered by tissue content.

        Args:
            tile_size: Size of square tiles in pixels
            tile_spacing: Spacing between tile centers
            tissue_threshold: Minimum tissue fraction to include tile
            level: Pyramid level to extract tiles from

        Returns:
            List of (x, y) coordinates for tiles with sufficient tissue
        """
        if self.tissue_mask is None:
            self.generate_tissue_mask()

        # Generate all possible coordinates at level 0
        if self.is_fallback:
            width, height = self.fallback_dims
            level_downsample = 1.0
        else:
            width, height = self.slide.level_dimensions[level]
            level_downsample = self.slide.level_downsamples[level]
        all_coords = generate_tile_coordinates(width, height, tile_size, tile_spacing)

        # Filter by tissue content
        filtered_coords = []
        for x, y in all_coords:
            # Convert coordinate to mask space
            mask_x = int((x * level_downsample) / self.mask_downsample)
            mask_y = int((y * level_downsample) / self.mask_downsample)
            mask_tile_size = int((tile_size * level_downsample) / self.mask_downsample)

            # Extract corresponding mask region
            mask_tile = self.tissue_mask[
                mask_y:mask_y + mask_tile_size,
                mask_x:mask_x + mask_tile_size
            ]

            # Check tissue fraction
            if calculate_tissue_fraction(mask_tile) >= tissue_threshold:
                filtered_coords.append((x, y))

        return filtered_coords

    def extract_tile(
        self,
        x: int,
        y: int,
        tile_size: int,
        level: int = 0
    ) -> Image.Image:
        """
        Extract a single tile from the WSI.

        Args:
            x: X coordinate (top-left)
            y: Y coordinate (top-left)
            tile_size: Size of square tile
            level: Pyramid level to extract from

        Returns:
            PIL Image of the tile
        """
        if self.is_fallback:
            tile = self.fallback_image.crop((x, y, x + tile_size, y + tile_size))
            if tile.mode == 'RGBA':
                tile = tile.convert('RGB')
            return tile

        # OpenSlide read_region takes level 0 coordinates
        level_downsample = self.slide.level_downsamples[level]
        level0_x = int(x * level_downsample)
        level0_y = int(y * level_downsample)

        tile = self.slide.read_region(
            (level0_x, level0_y),
            level,
            (tile_size, tile_size)
        )

        # Convert RGBA to RGB
        return tile.convert('RGB')

    def close(self):
        """Close the slide file handle."""
        if hasattr(self, 'slide'):
            self.slide.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
