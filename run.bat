@echo off
setlocal EnableExtensions

rem ============================================================
rem  AI Tools - local launcher (safe to call from anywhere)
rem    Backend  : FastAPI (uvicorn) -> http://localhost:8001
rem    Frontend : Vite dev server   -> http://localhost:5173
rem
rem  Options (any order):
rem    --reinstall       force reinstall of Python + npm deps
rem    --no-browser      do not open the browser
rem    --no-pause        never wait for a keypress (for scripts/CI/other programs)
rem    --backend-only    start only the API
rem    --frontend-only   start only the web UI
rem    --help            show this help
rem
rem  Env overrides (optional): AI_API_PORT, AI_WEB_PORT, AI_PYTHON
rem  Exit codes: 0 ok, 1 missing tool, 2 install failed, 3 port busy
rem ============================================================

rem ---- Always work relative to this file, whatever the caller's cwd is
set "ROOT=%~dp0"
set "BACKEND=%ROOT%backend"
set "FRONTEND=%ROOT%frontend"
set "VENV=%BACKEND%\.venv"
if not defined AI_API_PORT set "AI_API_PORT=8001"
if not defined AI_WEB_PORT set "AI_WEB_PORT=5173"

set "REINSTALL=" & set "NOBROWSER=" & set "NOPAUSE=" & set "ONLY="

:parse
if "%~1"=="" goto parsed
if /i "%~1"=="--reinstall"      set "REINSTALL=1"
if /i "%~1"=="--no-browser"     set "NOBROWSER=1"
if /i "%~1"=="--no-pause"       set "NOPAUSE=1"
if /i "%~1"=="--backend-only"   set "ONLY=backend"
if /i "%~1"=="--frontend-only"  set "ONLY=frontend"
if /i "%~1"=="--help"           goto help
if /i "%~1"=="-h"               goto help
if /i "%~1"=="/?"               goto help
shift
goto parse

:help
echo Usage: run.bat [options]
echo   --reinstall       force reinstall of Python + npm deps
echo   --no-browser      do not open the browser
echo   --no-pause        never wait for a keypress (scripts / other programs)
echo   --backend-only    start only the API
echo   --frontend-only   start only the web UI
echo Env overrides: AI_API_PORT, AI_WEB_PORT, AI_PYTHON
exit /b 0

:parsed
rem Only pause on error when started by double-click (cmd /c "...run.bat")
echo %CMDCMDLINE% | find /i "%~0" >nul && set "DBLCLICK=1"

if "%ONLY%"=="frontend" goto frontend_setup

rem ---- Find Python -------------------------------------------
set "PY="
if defined AI_PYTHON set "PY=%AI_PYTHON%"
if not defined PY ( where py >nul 2>nul && set "PY=py -3" )
if not defined PY ( where python >nul 2>nul && set "PY=python" )
if not defined PY (
    echo [ERROR] Python not found. Install Python 3.11 or set AI_PYTHON to its full path.
    set "RC=1" & goto fail
)

if not exist "%BACKEND%\.env" echo [WARNING] backend\.env not found - the API cannot reach the database without it.

if defined REINSTALL if exist "%VENV%\.deps_ok" del "%VENV%\.deps_ok"
if not exist "%VENV%\Scripts\python.exe" (
    echo [SETUP] Creating virtual environment...
    %PY% -m venv "%VENV%" || ( echo [ERROR] venv creation failed. & set "RC=2" & goto fail )
)
if not exist "%VENV%\.deps_ok" (
    echo [SETUP] Installing backend requirements ^(first run can take a while^)...
    "%VENV%\Scripts\python.exe" -m pip install --upgrade pip
    "%VENV%\Scripts\python.exe" -m pip install -r "%BACKEND%\requirements.txt" || ( echo [ERROR] pip install failed. Python 3.11 is recommended. & set "RC=2" & goto fail )
    echo ok> "%VENV%\.deps_ok"
)

:frontend_setup
if "%ONLY%"=="backend" goto launch

where npm >nul 2>nul || ( echo [ERROR] Node.js / npm not found. Install Node 20+. & set "RC=1" & goto fail )
if defined REINSTALL if exist "%FRONTEND%\node_modules\.deps_ok" del "%FRONTEND%\node_modules\.deps_ok"
if not exist "%FRONTEND%\node_modules\.deps_ok" (
    echo [SETUP] Installing frontend packages...
    pushd "%FRONTEND%"
    call npm install || ( popd & echo [ERROR] npm install failed. & set "RC=2" & goto fail )
    popd
    echo ok> "%FRONTEND%\node_modules\.deps_ok"
)

:launch
rem ---- Port checks -------------------------------------------
if not "%ONLY%"=="frontend" (
    netstat -ano | findstr /R /C:":%AI_API_PORT% .*LISTENING" >nul && (
        echo [ERROR] Port %AI_API_PORT% is already in use. Stop that program or set AI_API_PORT.
        set "RC=3" & goto fail
    )
)
if not "%ONLY%"=="backend" (
    set /a "TRIES=0"
    call :find_web_port
    if errorlevel 1 (
        echo [ERROR] No free web port found from %AI_WEB_PORT% upward.
        set "RC=3" & goto fail
    )
)

rem ---- Start -------------------------------------------------
rem Keep CORS in step with the chosen web port (env var wins over backend\.env)
set "CORS_FIX="
if not "%ONLY%"=="backend" if not "%AI_WEB_PORT%"=="5173" if not "%AI_WEB_PORT%"=="5174" set "CORS_FIX=set CORS_ORIGINS=http://localhost:%AI_WEB_PORT%,http://127.0.0.1:%AI_WEB_PORT%&& "

if not "%ONLY%"=="frontend" (
    echo [START] Backend  -^> http://localhost:%AI_API_PORT%
    start "AI Tools - Backend" /D "%BACKEND%" cmd /k "%CORS_FIX%"%VENV%\Scripts\python.exe" -m uvicorn main:app --host 127.0.0.1 --port %AI_API_PORT% --reload"
)
if not "%ONLY%"=="backend" (
    echo [START] Frontend -^> http://localhost:%AI_WEB_PORT%
    rem VITE_AI_API_URL keeps the UI pointed at the chosen API port
    start "AI Tools - Frontend" /D "%FRONTEND%" cmd /k "set VITE_AI_API_URL=http://localhost:%AI_API_PORT%&& npm run dev -- --port %AI_WEB_PORT% --strictPort"
    if not defined NOBROWSER (
        timeout /t 6 /nobreak >nul 2>nul
        start "" "http://localhost:%AI_WEB_PORT%"
    )
)

echo.
echo Servers are running in their own windows. Close those windows to stop them.
endlocal & exit /b 0

:find_web_port
netstat -ano | findstr /R /C:":%AI_WEB_PORT% .*LISTENING" >nul || exit /b 0
set /a "TRIES+=1"
if %TRIES% GTR 20 exit /b 1
echo [INFO] Port %AI_WEB_PORT% is busy, trying next...
set /a "AI_WEB_PORT+=1"
goto find_web_port

:fail
echo.
if not defined NOPAUSE if defined DBLCLICK pause
endlocal & exit /b %RC%
