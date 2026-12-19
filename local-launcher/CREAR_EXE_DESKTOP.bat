@echo off
title Compilar Ejecutable .EXE - Caldas: Zona Sur
cd /d "%~dp0desktop"

where npm >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Necesitas Node.js LTS instalado desde https://nodejs.org/
  pause
  exit /b 1
)

echo Instalando Electron y Electron Builder (solo la primera vez)...
call npm install
if errorlevel 1 pause & exit /b 1

echo Compilando Caldas Zona Sur (.exe portable)...
call npm run build:exe
echo.
echo Listo! Revisa la carpeta desktop\dist para encontrar el .exe portable.
pause
