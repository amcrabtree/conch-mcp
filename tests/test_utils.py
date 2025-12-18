"""Unit tests for utility functions."""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import shutil

from conch_mcp.utils import (
    generate_tile_coordinates,
    calculate_tissue_fraction,
    write_results_to_csv,
    validate_file_path,
    ensure_directory_exists
)


class TestGenerateTileCoordinates:
    """Test tile coordinate generation."""

    def test_basic_grid(self):
        """Test basic grid generation."""
        coords = generate_tile_coordinates(100, 100, 20, 20)
        assert len(coords) == 25  # 5x5 grid
        assert coords[0] == (0, 0)
        assert coords[-1] == (80, 80)

    def test_non_uniform_grid(self):
        """Test non-square dimensions."""
        coords = generate_tile_coordinates(200, 100, 50, 50)
        assert len(coords) == 8  # 4x2 grid

    def test_with_spacing(self):
        """Test grid with custom spacing."""
        coords = generate_tile_coordinates(100, 100, 20, 30)
        # Should have fewer tiles with larger spacing
        # (0,0,30,60,90) = 4 positions in x, (0,30,60) = 3 positions in y -> 3x3=9
        assert len(coords) == 9

    def test_no_tiles_when_too_small(self):
        """Test empty result when region too small."""
        coords = generate_tile_coordinates(10, 10, 20, 20)
        assert len(coords) == 0

    def test_single_tile(self):
        """Test single tile fits exactly."""
        coords = generate_tile_coordinates(20, 20, 20, 20)
        assert len(coords) == 1
        assert coords[0] == (0, 0)


class TestCalculateTissueFraction:
    """Test tissue fraction calculation."""

    def test_all_tissue(self):
        """Test mask with all tissue."""
        mask = np.ones((100, 100), dtype=np.uint8) * 255
        fraction = calculate_tissue_fraction(mask)
        assert fraction == 1.0

    def test_no_tissue(self):
        """Test mask with no tissue."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        fraction = calculate_tissue_fraction(mask)
        assert fraction == 0.0

    def test_half_tissue(self):
        """Test mask with 50% tissue."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[:50, :] = 255
        fraction = calculate_tissue_fraction(mask)
        assert fraction == 0.5

    def test_empty_mask(self):
        """Test empty mask."""
        mask = np.array([])
        fraction = calculate_tissue_fraction(mask)
        assert fraction == 0.0

    def test_threshold_sensitivity(self):
        """Test that any non-zero value counts as tissue."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[:50, :] = 1  # Low values still count
        fraction = calculate_tissue_fraction(mask)
        assert fraction == 0.5


class TestWriteResultsToCSV:
    """Test CSV writing functionality."""

    def test_basic_write(self, tmp_path):
        """Test basic CSV write."""
        results = [
            {'tile_x': 0, 'tile_y': 0, 'probabilities': [0.8, 0.2]},
            {'tile_x': 100, 'tile_y': 0, 'probabilities': [0.3, 0.7]},
        ]
        output_path = tmp_path / "results.csv"
        category_terms = ['tumor', 'stroma']

        write_results_to_csv(results, str(output_path), category_terms)

        # Verify file exists and content
        assert output_path.exists()
        df = pd.read_csv(output_path)
        assert len(df) == 2
        assert list(df.columns) == ['tile_x', 'tile_y', 'tumor_prob', 'stroma_prob']
        assert df.iloc[0]['tile_x'] == 0
        assert df.iloc[0]['tumor_prob'] == 0.8

    def test_multiple_categories(self, tmp_path):
        """Test with many categories."""
        results = [
            {'tile_x': 0, 'tile_y': 0, 'probabilities': [0.5, 0.3, 0.2]},
        ]
        output_path = tmp_path / "results.csv"
        category_terms = ['tumor', 'stroma', 'necrosis']

        write_results_to_csv(results, str(output_path), category_terms)

        df = pd.read_csv(output_path)
        assert 'necrosis_prob' in df.columns
        assert len(df.columns) == 5  # x, y, 3 probabilities

    def test_empty_results(self, tmp_path):
        """Test with empty results list."""
        results = []
        output_path = tmp_path / "empty.csv"
        category_terms = ['tumor', 'stroma']

        write_results_to_csv(results, str(output_path), category_terms)

        # File should be created even if empty
        assert output_path.exists()
        # Empty DataFrame written by pandas is essentially empty
        assert output_path.stat().st_size >= 0


class TestValidateFilePath:
    """Test file path validation."""

    def test_valid_existing_file(self, tmp_path):
        """Test validation of existing file."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("test")

        path = validate_file_path(str(test_file), must_exist=True)
        assert isinstance(path, Path)
        assert path.exists()

    def test_missing_file_with_must_exist(self, tmp_path):
        """Test error when file doesn't exist and must_exist=True."""
        missing_file = tmp_path / "missing.txt"

        with pytest.raises(FileNotFoundError):
            validate_file_path(str(missing_file), must_exist=True)

    def test_missing_file_without_must_exist(self, tmp_path):
        """Test no error when must_exist=False."""
        missing_file = tmp_path / "missing.txt"

        path = validate_file_path(str(missing_file), must_exist=False)
        assert isinstance(path, Path)
        assert not path.exists()

    def test_empty_path(self):
        """Test error on empty path."""
        with pytest.raises(ValueError, match="cannot be empty"):
            validate_file_path("")

    def test_relative_path_resolution(self):
        """Test that relative paths get resolved."""
        path = validate_file_path("./test.txt", must_exist=False)
        assert path.is_absolute()


class TestEnsureDirectoryExists:
    """Test directory creation."""

    def test_create_new_directory(self, tmp_path):
        """Test creating a new directory."""
        new_dir = tmp_path / "new_directory"
        assert not new_dir.exists()

        path = ensure_directory_exists(str(new_dir))

        assert path.exists()
        assert path.is_dir()

    def test_existing_directory(self, tmp_path):
        """Test with existing directory."""
        existing_dir = tmp_path / "existing"
        existing_dir.mkdir()

        path = ensure_directory_exists(str(existing_dir))

        assert path.exists()
        assert path.is_dir()

    def test_nested_directory_creation(self, tmp_path):
        """Test creating nested directories."""
        nested_dir = tmp_path / "level1" / "level2" / "level3"

        path = ensure_directory_exists(str(nested_dir))

        assert path.exists()
        assert path.is_dir()
        assert (tmp_path / "level1").exists()
        assert (tmp_path / "level1" / "level2").exists()

    def test_returns_absolute_path(self):
        """Test that returned path is absolute."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = ensure_directory_exists(tmpdir)
            assert path.is_absolute()
