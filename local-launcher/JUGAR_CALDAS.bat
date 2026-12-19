@echo off
title Caldas: Zona Sur - Local
cd /d "%~dp0"

where node >nul 2>nul
if errorlevel 1 (
  echo.
  echo [ERROR] No se encontro Node.js instalado en tu PC.
  echo Descarga e instala Node.js LTS desde: https://nodejs.org/
  echo Luego vuelve a hacer doble clic en JUGAR_CALDAS.bat
  echo.
  pause
  exit /b 1
)

echo Iniciando Caldas: Zona Sur en modo local...
node "%~dp0iniciar-local.mjs"
if errorlevel 1 pause
