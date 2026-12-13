@echo off
rem Build the JerichBrylle 18 calculation core on Windows (no internet needed once a compiler is installed).
cd /d "%~dp0"
where g++ >nul 2>nul && (
  echo Building with g++ ...
  g++ -O2 -std=c++17 -static -pthread jb18core.cpp -o jb18core.exe && goto ok
)
where cl >nul 2>nul && (
  echo Building with Microsoft cl ...
  cl /nologo /O2 /std:c++17 /EHsc jb18core.cpp /Fe:jb18core.exe && goto ok
)
echo No C++ compiler found. Install MSYS2 (g++) or Visual Studio Build Tools, see BUILD.md.
exit /b 1
:ok
echo Built core\jb18core.exe
