#!/usr/bin/env bash
set -e

echo "Setting up OpenQuery..."

if [ ! -d "venv" ]; then
    python3 -m venv venv
fi

source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

if [ ! -d "OpenVoice" ]; then
    git clone https://github.com/myshell-ai/OpenVoice.git
fi

if [ ! -d "MeloTTS" ]; then
    git clone https://github.com/myshell-ai/MeloTTS.git
fi

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
    cp .env.example .env
    echo "Created .env from .env.example. Add your GOOGLE_API_KEY in .env before running."
fi

echo "Setup complete. Run: source venv/bin/activate && uvicorn app.main:app --reload --port 8000"
