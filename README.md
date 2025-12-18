# CONCH MCP Server

An MCP (Model Context Protocol) server for analyzing H&E whole slide images (WSI) using the Mahmood Lab CONCH model. This server provides tools for tissue detection, tile extraction, and zero-shot classification of histopathology images.

## Features

- **Tissue Mask Generation**: Automatic tissue detection using Otsu thresholding
- **Tile Extraction**: Extract tiles from WSIs with configurable size and spacing
- **Zero-Shot Classification**: Classify tiles using CONCH's vision-language model with custom category terms
- **WSI Metadata Extraction**: Get slide information without full processing
- **Configurable Processing**: Adjust batch size, device (CPU/GPU), and other parameters

## Installation

### Prerequisites

- Python 3.10 or higher
- [uv](https://docs.astral.sh/uv/getting-started/installation/) package manager
- For GPU support: CUDA-compatible GPU with appropriate drivers

### Setup with uv

```bash
# Clone the repository
git clone https://github.com/yourusername/conch-mcp.git
cd conch-mcp

# Create virtual environment
uv venv

# Activate environment
source .venv/bin/activate  # Mac/Linux
# or
.venv\Scripts\activate  # Windows

# Install project with dependencies
uv pip install -e ".[dev]"
```

**Quick start (alternative):**
```bash
uv sync --all-extras  # Creates venv and installs in one step
```

The `openslide-bin` package provides pre-built OpenSlide binaries, so you don't need to install OpenSlide separately on your system. This works on macOS, Linux, and Windows!

## Usage

### Running the MCP Server

```bash
# Start the server
uv run conch-mcp

# Or using the installed script
conch-mcp
```

### MCP Client Configuration

Install node.js so Claude Desktop can have access to your local files for processing. 

Add the server to your MCP client configuration (e.g., Claude Desktop):

```json
{
  "mcpServers": {
    "conch-wsi": {
      "command": "/Users/amc/.local/bin/uv",
      "args": [
        "--directory",
        "/Users/amc/my_github/conch-mcp",
        "run", 
        "python", 
        "-m", 
        "src.conch_mcp.server"
        ]
    },
    "filesystem": {
      "command": "npx",
      "args": [
        "-y",
        "@modelcontextprotocol/server-filesystem",
        "/Users/amc/Desktop"
      ]
    }
  }
}
```

## MCP Tools

### 1. `process_wsi`

Complete WSI processing pipeline: tissue masking, tile extraction, and classification.

**Parameters:**
- `wsi_path` (str, required): Path to whole slide image file
- `category_terms` (list[str], required): Category terms for classification (e.g., `['tumor', 'stroma', 'clot', 'background']`)
- `output_csv_path` (str, required): Path to save results CSV
- `tile_size` (int, default=224): Size of square tiles in pixels
- `tile_spacing` (int, default=224): Spacing between tile centers
- `magnification` (float, optional): Target magnification level (e.g., 20.0 for 20x)
- `tissue_threshold` (float, default=0.5): Minimum tissue fraction in tile (0.0-1.0)

**Returns:**
Success message with tile count and output path.

**Example:**
```python
result = await process_wsi(
    wsi_path="/path/to/slide.svs",
    category_terms=["tumor", "stroma", "necrosis", "background"],
    output_csv_path="./results.csv",
    tile_size=224,
    tile_spacing=224,
    magnification=20.0,
    tissue_threshold=0.5
)
```

**Output CSV Format:**
```csv
tile_x,tile_y,tumor_prob,stroma_prob,necrosis_prob,background_prob
0,0,0.85,0.10,0.03,0.02
224,0,0.12,0.75,0.08,0.05
...
```

### 2. `preview_tissue_mask`

Generate a tissue mask preview for quality control.

**Parameters:**
- `wsi_path` (str, required): Path to WSI
- `output_image_path` (str, required): Path to save mask PNG
- `downsample_factor` (int, default=32): Downsample factor for faster processing

**Returns:**
Path to saved mask and tissue percentage.

**Example:**
```python
result = await preview_tissue_mask(
    wsi_path="/path/to/slide.svs",
    output_image_path="./tissue_mask.png",
    downsample_factor=32
)
```

### 3. `get_wsi_metadata`

Extract slide metadata without processing.

**Parameters:**
- `wsi_path` (str, required): Path to WSI

**Returns:**
Dictionary with metadata including dimensions, magnification, vendor, etc.

**Example:**
```python
metadata = await get_wsi_metadata(wsi_path="/path/to/slide.svs")
# Returns:
# {
#   "dimensions": [50000, 40000],
#   "level_count": 4,
#   "magnification": "40",
#   "vendor": "Aperio",
#   ...
# }
```

### 4. `configure_model_parameters`

Update model inference settings.

**Parameters:**
- `batch_size` (int, optional): Batch size for inference
- `device` (str, optional): Device to use ('cuda' or 'cpu')
- `model_cache_dir` (str, optional): Directory for model weights
- `num_workers` (int, optional): DataLoader workers

**Returns:**
Current configuration as JSON.

**Example:**
```python
config = await configure_model_parameters(
    batch_size=16,
    device="cuda"
)
# Returns:
# {
#   "batch_size": 16,
#   "device": "cuda",
#   "model_cache_dir": "./models",
#   "num_workers": 4,
#   "cuda_available": true
# }
```

## Architecture

### Project Structure

```
conch-mcp/
├── src/conch_mcp/
│   ├── server.py           # FastMCP server with 4 tools
│   ├── wsi_processing.py   # WSI loading, tissue masking, tiling
│   ├── conch_model.py      # CONCH model loading and inference
│   └── utils.py            # Helper functions
├── models/                 # CONCH model cache (auto-created)
├── pyproject.toml          # Project configuration
└── README.md
```

### Processing Pipeline

1. **WSI Loading**: Open slide with OpenSlide at target magnification
2. **Tissue Detection**: Generate binary mask using Otsu thresholding on grayscale
3. **Tile Coordinate Calculation**: Create grid based on tile_size and tile_spacing
4. **Tissue Filtering**: Filter tiles by minimum tissue fraction
5. **Batch Processing**: Extract and classify tiles in batches to manage memory
6. **Zero-Shot Classification**:
   - Encode category terms to text embeddings (once)
   - Encode tile images to image embeddings (per batch)
   - Compute similarity scores via cosine similarity
   - Convert to probabilities using softmax
7. **CSV Export**: Write results with coordinates and probabilities

### CONCH Model

The CONCH (Contrastive Learning from Captions for Histopathology) model is a vision-language model trained on pathology images. It supports zero-shot classification by computing similarity between image embeddings and text prompt embeddings.

**Model Details:**
- Architecture: Vision Transformer (ViT-B-16)
- Source: HuggingFace `MahmoodLab/CONCH`
- Input: 224×224 RGB images
- Capabilities: Image embedding, text embedding, zero-shot classification

## Supported WSI Formats

Via OpenSlide:
- Aperio SVS (.svs)
- Hamamatsu NDPI (.ndpi)
- Leica (.scn)
- MIRAX (.mrxs)
- Philips (.tiff)
- Ventana (.bif, .tif)
- Generic tiled TIFF (.tif, .tiff)

## Performance Tips

1. **GPU Usage**: Use GPU for faster inference (automatically detected)
   ```python
   await configure_model_parameters(device="cuda")
   ```

2. **Batch Size**: Adjust based on GPU memory
   - Larger batches = faster processing but more memory
   - If you get OOM errors, reduce batch_size

3. **Tissue Threshold**: Higher threshold = fewer tiles but more tissue content
   - Default 0.5 means 50% tissue minimum
   - Adjust based on your slides

4. **Tile Spacing**: Overlap tiles for better coverage
   - `tile_spacing < tile_size` creates overlapping tiles
   - `tile_spacing = tile_size` creates non-overlapping tiles

## Troubleshooting

### Model Download Issues

If model download fails, manually download from HuggingFace:
```bash
huggingface-cli download MahmoodLab/CONCH pytorch_model.bin --local-dir ./models
```

### GPU Out of Memory

Reduce batch size:
```python
await configure_model_parameters(batch_size=8)
```

Or switch to CPU:
```python
await configure_model_parameters(device="cpu")
```

### OpenSlide Import Error

The `openslide-bin` package should provide all necessary binaries. If you still get import errors:
```bash
# Verify installation
python -c "import openslide; print(openslide.__version__)"

# Reinstall if needed
uv pip uninstall openslide-python openslide-bin
uv pip install openslide-python openslide-bin
```

### No Tiles Found

If no tiles are found, the tissue_threshold may be too high. Try:
1. Generate a tissue mask preview to visualize detection
2. Lower the tissue_threshold (e.g., 0.3)
3. Check that the slide contains tissue

## Development

### Running Tests

```bash
# Install dev dependencies
uv pip install -e ".[dev]"

# Run tests
pytest

# Run with coverage
pytest --cov=conch_mcp --cov-report=html
```

### Project Dependencies

Core:
- `fastmcp`: MCP server framework
- `openslide-python`: WSI reading Python bindings
- `openslide-bin`: Pre-built OpenSlide binaries (no system install needed!)
- `opencv-python`: Image processing for tissue detection
- `torch`: PyTorch for CONCH
- `open-clip-torch`: CONCH model implementation
- `huggingface-hub`: Model downloads
- `pandas`: CSV output

## Citation

If you use CONCH in your research, please cite:

```bibtex
@article{lu2024visual,
  title={A visual-language foundation model for computational pathology},
  author={Lu, Ming Y and Chen, Bowen and Williamson, Drew FK and Chen, Richard J and Liang, Ivy and others},
  journal={Nature Medicine},
  year={2024}
}
```

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes with tests
4. Submit a pull request

## Support

For issues and questions:
- GitHub Issues: [https://github.com/yourusername/conch-mcp/issues](https://github.com/yourusername/conch-mcp/issues)
- CONCH Model: [https://huggingface.co/MahmoodLab/CONCH](https://huggingface.co/MahmoodLab/CONCH)
