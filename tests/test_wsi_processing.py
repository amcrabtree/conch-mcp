"""Unit tests for WSI processing."""

import pytest
import numpy as np
from PIL import Image
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import tempfile

from conch_mcp.wsi_processing import WSIProcessor


@pytest.fixture
def mock_openslide():
    """Mock OpenSlide object."""
    mock = MagicMock()
    mock.dimensions = (10000, 8000)
    mock.level_count = 3
    mock.level_dimensions = [(10000, 8000), (5000, 4000), (2500, 2000)]
    mock.level_downsamples = [1.0, 2.0, 4.0]
    mock.properties = {
        'openslide.vendor': 'aperio',
        'openslide.objective-power': '40',
        'openslide.mpp-x': '0.25',
        'openslide.mpp-y': '0.25',
    }

    # Mock thumbnail generation
    def get_thumbnail(size):
        return Image.new('RGB', size, color='white')
    mock.get_thumbnail = get_thumbnail

    # Mock read_region
    def read_region(location, level, size):
        return Image.new('RGBA', size, color='white')
    mock.read_region = read_region

    return mock


@pytest.fixture
def sample_wsi_file(tmp_path):
    """Create a sample WSI-like file for testing."""
    wsi_path = tmp_path / "test_slide.svs"
    # Create a simple RGB image
    img = Image.new('RGB', (1000, 1000), color='white')
    # Add some "tissue" (darker regions)
    pixels = np.array(img)
    pixels[200:800, 200:800] = [150, 100, 150]  # Purple-ish tissue
    img = Image.fromarray(pixels.astype(np.uint8))
    img.save(wsi_path, format='TIFF')
    return wsi_path


class TestWSIProcessorInit:
    """Test WSI processor initialization."""

    def test_init_with_missing_file(self):
        """Test error when file doesn't exist."""
        with pytest.raises(FileNotFoundError):
            WSIProcessor("/nonexistent/path.svs")

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_init_with_openslide(self, mock_openslide_class, sample_wsi_file):
        """Test successful initialization with OpenSlide."""
        mock_slide = Mock()
        mock_openslide_class.return_value = mock_slide

        processor = WSIProcessor(str(sample_wsi_file))

        assert processor.slide == mock_slide
        assert not processor.is_fallback
        assert processor.tissue_mask is None

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_init_with_fallback(self, mock_openslide_class, sample_wsi_file):
        """Test fallback to tifffile when OpenSlide fails."""
        from openslide.lowlevel import OpenSlideUnsupportedFormatError
        mock_openslide_class.side_effect = OpenSlideUnsupportedFormatError("Unsupported")

        processor = WSIProcessor(str(sample_wsi_file))

        assert processor.is_fallback
        assert hasattr(processor, 'fallback_image')
        assert processor.fallback_dims == (1000, 1000)


class TestGetMetadata:
    """Test metadata extraction."""

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_get_metadata_openslide(self, mock_openslide_class, sample_wsi_file, mock_openslide):
        """Test metadata extraction with OpenSlide."""
        mock_openslide_class.return_value = mock_openslide

        processor = WSIProcessor(str(sample_wsi_file))
        metadata = processor.get_metadata()

        assert metadata['dimensions'] == (10000, 8000)
        assert metadata['level_count'] == 3
        assert metadata['vendor'] == 'aperio'
        assert metadata['magnification'] == '40'

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_get_metadata_fallback(self, mock_openslide_class, sample_wsi_file):
        """Test metadata with tifffile fallback."""
        from openslide.lowlevel import OpenSlideUnsupportedFormatError
        mock_openslide_class.side_effect = OpenSlideUnsupportedFormatError("Unsupported")

        processor = WSIProcessor(str(sample_wsi_file))
        metadata = processor.get_metadata()

        assert metadata['dimensions'] == (1000, 1000)
        assert metadata['level_count'] == 1
        assert metadata['vendor'] == 'tifffile_fallback'
        assert metadata['magnification'] == 'Unknown'


class TestGetBestLevelForMagnification:
    """Test pyramid level selection."""

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_get_level_for_20x(self, mock_openslide_class, sample_wsi_file, mock_openslide):
        """Test selecting level for 20x magnification."""
        mock_openslide_class.return_value = mock_openslide

        processor = WSIProcessor(str(sample_wsi_file))
        level = processor.get_best_level_for_magnification(20.0)

        # 40x base / 20x target = 2.0 downsample -> level 1
        assert level == 1

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_get_level_none_returns_zero(self, mock_openslide_class, sample_wsi_file, mock_openslide):
        """Test that None target returns level 0."""
        mock_openslide_class.return_value = mock_openslide

        processor = WSIProcessor(str(sample_wsi_file))
        level = processor.get_best_level_for_magnification(None)

        assert level == 0

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_get_level_fallback_returns_zero(self, mock_openslide_class, sample_wsi_file):
        """Test fallback mode always returns level 0."""
        from openslide.lowlevel import OpenSlideUnsupportedFormatError
        mock_openslide_class.side_effect = OpenSlideUnsupportedFormatError("Unsupported")

        processor = WSIProcessor(str(sample_wsi_file))
        level = processor.get_best_level_for_magnification(20.0)

        assert level == 0


class TestGenerateTissueMask:
    """Test tissue mask generation."""

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_generate_tissue_mask(self, mock_openslide_class, sample_wsi_file, mock_openslide):
        """Test basic tissue mask generation."""
        mock_openslide_class.return_value = mock_openslide

        processor = WSIProcessor(str(sample_wsi_file))
        mask = processor.generate_tissue_mask(downsample=32, kernel_size=5)

        assert mask is not None
        assert mask.dtype == np.uint8
        assert mask.shape[0] > 0
        assert mask.shape[1] > 0
        assert processor.tissue_mask is not None
        assert processor.mask_downsample == 32

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_mask_values(self, mock_openslide_class, sample_wsi_file, mock_openslide):
        """Test that mask contains only 0 and 255."""
        mock_openslide_class.return_value = mock_openslide

        processor = WSIProcessor(str(sample_wsi_file))
        mask = processor.generate_tissue_mask()

        unique_values = np.unique(mask)
        assert all(v in [0, 255] for v in unique_values)


class TestSaveTissueMaskPreview:
    """Test tissue mask preview saving."""

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_save_tissue_mask_preview(self, mock_openslide_class, sample_wsi_file, mock_openslide, tmp_path):
        """Test saving tissue mask preview."""
        mock_openslide_class.return_value = mock_openslide

        processor = WSIProcessor(str(sample_wsi_file))
        processor.generate_tissue_mask()

        output_path = tmp_path / "mask_preview.png"
        tissue_percentage = processor.save_tissue_mask_preview(str(output_path))

        assert output_path.exists()
        assert 0.0 <= tissue_percentage <= 100.0

        # Verify image can be opened
        img = Image.open(output_path)
        assert img.mode == 'RGB'

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_auto_generate_mask_if_none(self, mock_openslide_class, sample_wsi_file, mock_openslide, tmp_path):
        """Test that mask is generated if not present."""
        mock_openslide_class.return_value = mock_openslide

        processor = WSIProcessor(str(sample_wsi_file))
        assert processor.tissue_mask is None

        output_path = tmp_path / "mask_preview.png"
        processor.save_tissue_mask_preview(str(output_path))

        assert processor.tissue_mask is not None


class TestGetFilteredTileCoordinates:
    """Test filtered tile coordinate generation."""

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_get_filtered_coordinates(self, mock_openslide_class, sample_wsi_file, mock_openslide):
        """Test getting tissue-filtered coordinates."""
        mock_openslide_class.return_value = mock_openslide

        processor = WSIProcessor(str(sample_wsi_file))
        processor.generate_tissue_mask()

        coords = processor.get_filtered_tile_coordinates(
            tile_size=512,
            tile_spacing=512,
            tissue_threshold=0.5,
            level=0
        )

        assert isinstance(coords, list)
        # Coords should be tuples of (x, y)
        if len(coords) > 0:
            assert all(isinstance(c, tuple) and len(c) == 2 for c in coords)

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_higher_threshold_fewer_tiles(self, mock_openslide_class, sample_wsi_file, mock_openslide):
        """Test that higher threshold produces fewer tiles."""
        mock_openslide_class.return_value = mock_openslide

        processor = WSIProcessor(str(sample_wsi_file))
        processor.generate_tissue_mask()

        coords_low = processor.get_filtered_tile_coordinates(
            tile_size=512, tile_spacing=512, tissue_threshold=0.1, level=0
        )
        coords_high = processor.get_filtered_tile_coordinates(
            tile_size=512, tile_spacing=512, tissue_threshold=0.9, level=0
        )

        assert len(coords_high) <= len(coords_low)


class TestExtractTile:
    """Test tile extraction."""

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_extract_tile(self, mock_openslide_class, sample_wsi_file, mock_openslide):
        """Test extracting a single tile."""
        mock_openslide_class.return_value = mock_openslide

        processor = WSIProcessor(str(sample_wsi_file))
        tile = processor.extract_tile(x=0, y=0, tile_size=512, level=0)

        assert isinstance(tile, Image.Image)
        assert tile.mode == 'RGB'
        assert tile.size == (512, 512)

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_extract_tile_different_level(self, mock_openslide_class, sample_wsi_file, mock_openslide):
        """Test extracting tile from different pyramid level."""
        mock_openslide_class.return_value = mock_openslide

        processor = WSIProcessor(str(sample_wsi_file))
        tile = processor.extract_tile(x=0, y=0, tile_size=256, level=1)

        assert isinstance(tile, Image.Image)
        assert tile.mode == 'RGB'


class TestContextManager:
    """Test context manager functionality."""

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_context_manager(self, mock_openslide_class, sample_wsi_file, mock_openslide):
        """Test using processor as context manager."""
        mock_openslide_class.return_value = mock_openslide

        with WSIProcessor(str(sample_wsi_file)) as processor:
            assert processor is not None
            assert hasattr(processor, 'slide')

        # Verify close was called
        mock_openslide.close.assert_called_once()

    @patch('conch_mcp.wsi_processing.openslide.OpenSlide')
    def test_manual_close(self, mock_openslide_class, sample_wsi_file, mock_openslide):
        """Test manual close method."""
        mock_openslide_class.return_value = mock_openslide

        processor = WSIProcessor(str(sample_wsi_file))
        processor.close()

        mock_openslide.close.assert_called_once()
