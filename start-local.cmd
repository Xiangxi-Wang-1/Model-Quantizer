@echo off
cd /d "%~dp0"
set "LLAMA=C:\Users\lenny\llama.cpp-b11658\bin"
set "MQ_QUANTIZER=%LLAMA%\llama-quantize.exe"
set "MQ_BENCH=%LLAMA%\llama-bench.exe"
set "MQ_PERPLEXITY=%LLAMA%\llama-perplexity.exe"
set "MQ_EVAL_TEXT=%~dp0models\wikitext-2-test.txt"
node serve.mjs
if errorlevel 1 pause
