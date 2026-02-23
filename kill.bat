@echo off
echo [VELLUM] Shutting down all systems...

:: Kill Python backend (main.py)
for /f "tokens=2" %%i in ('wmic process where "commandline like '%%main.py%%' and name='python.exe'" get processid 2^>nul ^| findstr [0-9]') do (
    taskkill /F /T /PID %%i 2>nul
)

:: Kill Node/npm frontend (vite)
for /f "tokens=2" %%i in ('wmic process where "commandline like '%%vite%%' and name='node.exe'" get processid 2^>nul ^| findstr [0-9]') do (
    taskkill /F /T /PID %%i 2>nul
)

:: Kill any remaining Vellum-titled cmd.exe windows (launcher shells)
:: Added IMAGENAME filter to protect web browsers
taskkill /F /T /FI "IMAGENAME eq cmd.exe" /FI "WINDOWTITLE eq Vellum Backend*" 2>nul
taskkill /F /T /FI "IMAGENAME eq cmd.exe" /FI "WINDOWTITLE eq Vellum Frontend*" 2>nul
taskkill /F /T /FI "IMAGENAME eq cmd.exe" /FI "WINDOWTITLE eq Vellum Launcher*" 2>nul
taskkill /F /T /FI "IMAGENAME eq cmd.exe" /FI "WINDOWTITLE eq Vellum Live*" 2>nul

:: Also kill orphaned cmd.exe shells that were started by our launchers
taskkill /F /FI "IMAGENAME eq cmd.exe" /FI "WINDOWTITLE eq Vellum*" 2>nul

:: (Optional) If you use Windows Terminal instead of the native command prompt, uncomment the line below:
taskkill /F /FI "IMAGENAME eq WindowsTerminal.exe" /FI "WINDOWTITLE eq Vellum*" 2>nul

echo [VELLUM] All systems offline.
pause