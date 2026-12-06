#!/usr/bin/env bash
set -e

python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

if [ ! -d ".git" ]; then
  git init
  git add .
  git commit -m "Initial starter AI project setup"
fi

echo "Setup complete."
