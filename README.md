# ZPO_project1

## Environment setup

For `torch` and `torchvision`, choose the appropriate installation command for your hardware, ensuring that the package versions match those specified in `requirements.txt`:
https://pytorch.org/get-started/locally/

```bash
# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate

# Install PyTorch (example: NVIDIA CUDA 13.4)
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134

# Install project dependencies
pip install -r requirements.txt
```