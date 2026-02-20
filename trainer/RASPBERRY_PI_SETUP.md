### Raspberry Pi Training Setup Guide

This project supports training on Raspberry Pi (specifically Raspberry Pi 4 or 5 with 4GB+ RAM recommended).

#### 1. Hardware & OS Requirements
*   **Raspberry Pi 4 or 5** (8GB RAM preferred, 4GB minimum).
*   **64-bit OS is MANDATORY**: Install **Raspberry Pi OS (64-bit)** or **Ubuntu Server (64-bit)**. The 32-bit version will not support the required libraries (PyTorch/TensorFlow).
*   **Cooling**: Active cooling (fan) is highly recommended as training will peg the CPU at 100%.

#### 2. System Dependencies
Open the terminal on your Pi and run:
```bash
sudo apt update
sudo apt install -y python3-pip python3-venv git libatlas-base-dev libopenblas-dev
```

#### 3. Data Transfer
Note: `expert_data.json` is too large for GitHub. You must transfer it from your computer to your Pi manually (using SFTP, SCP, or a USB drive) or generate it directly on the Pi by running `python3 generate_data.py`.

#### 3. Environment Setup
Clone your repository (replace the URL with yours):
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_TRAINER_REPO_NAME.git
cd YOUR_TRAINER_REPO_NAME/trainer
```
Note: If you only uploaded the `trainer/` content to the root of your repo, just `cd YOUR_TRAINER_REPO_NAME`.
Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```

#### 4. Install Python Libraries
The standard `requirements.txt` should work on ARM64:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
*Note: If `torch` or `tensorflow` fails to install via pip, you may need to check the official Pi-specific wheels, but modern versions support ARM64 directly via PyPI.*

#### 5. Optimization for Raspberry Pi
*   **Worker Count**: The scripts automatically detect CPU cores. For a Pi 4, it will use 3 workers. If the Pi becomes unresponsive, you can manually lower `num_workers` in `train_no_nudge.py`.
*   **Swap Space**: If you have 4GB RAM, increase your swap size to 2GB to prevent out-of-memory crashes:
    ```bash
    sudo nano /etc/dphys-swapfile
    # Change CONF_SWAPSIZE=2048
    sudo /etc/init.d/dphys-swapfile restart
    ```

#### 6. Running Training
```bash
# To run standard reinforcement learning:
python3 train.py

# To run parallel training (recommended for Pi 4/5):
python3 train_no_nudge.py
```

#### 7. Exporting Models
The export logic has been updated to use `python3` instead of `py`, making it compatible with Linux/Raspberry Pi environments.
