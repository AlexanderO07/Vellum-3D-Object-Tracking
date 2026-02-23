@echo off
title Vellum Live
echo [VELLUM] Initializing LIVE Systems...

start "Vellum Backend" cmd /k "cd backend && venv\Scripts\activate && python main.py"
start "Vellum Frontend" cmd /k "cd frontend && npm run dev"
