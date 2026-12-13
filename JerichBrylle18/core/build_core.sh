#!/bin/sh
# Build the JerichBrylle 18 calculation core on Linux or macOS.
cd "$(dirname "$0")"
case "$(uname -s)" in Darwin) out=jb18core-mac ;; *) out=jb18core-linux ;; esac
${CXX:-c++} -O2 -std=c++17 -pthread jb18core.cpp -o "$out" && echo "Built core/$out"
