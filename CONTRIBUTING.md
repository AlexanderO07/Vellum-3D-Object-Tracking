# Contributing to Vellum

Thanks for your interest in contributing! Here's how to get started.

## Development Setup

1. **Clone the repo**
   ```bash
   git clone https://github.com/YOUR_USERNAME/vellum.git
   cd vellum
   ```

2. **Backend**
   ```bash
   cd backend
   python -m venv venv
   venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Frontend**
   ```bash
   cd frontend
   npm install
   ```

4. **Run in mock mode** (no cameras needed)
   ```bash
   # Terminal 1
   cd backend && python main.py --mock

   # Terminal 2
   cd frontend && npm run dev
   ```

## Making Changes

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Make your changes
4. Test in mock mode at minimum
5. Commit with a clear message: `git commit -m "Add: description of change"`
6. Push and open a Pull Request

## Key Integration Points

- **WebSocket payload**: Changes to the msgpack payload in `backend/main.py` must be mirrored in `frontend/src/App.jsx`
- **Config**: All tunable constants live in `backend/config.py`
- **New detection classes**: Add dimensions to `OBJECT_DIMENSIONS` in `config.py`

## Code Style

- Backend: Python with type hints where practical
- Frontend: React functional components with hooks
- Keep OpenCV frames in BGR throughout the backend
- Depth maps are in meters

## Reporting Issues

When filing a bug, please include:
- Hardware level (0/1/2)
- Browser and OS
- Console output (backend + browser dev tools)
- Steps to reproduce
