# Sarvam AI Local Chatbot (Apple Silicon MLX)

This is a simple highly-optimized command-line chatbot that uses Sarvam AI's open-source 2-billion parameter model (`sarvam-1`) running locally. It works well with English as well as several Indic languages.

It utilizes Apple's native **MLX Library (`mlx-lm`)** to map the neural network directly to Metal Performance Shaders (MPS), providing virtually instant token generation and real-time streaming text (fixing the 30-second delay inherent to running Hugging Face Transformers natively).

## Setup

1. **Create a virtual environment (Optional but Recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

2. **Install the MLX dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Chatbot

1. Execute the main script:
   ```bash
   python chatbot.py
   ```

*Note: The very first time you run the script, `mlx_lm` will download the model weights (a few gigabytes). This requires a stable internet connection and will take some time. Subsequent runs will be instantly loaded from your local Apple cache.*
