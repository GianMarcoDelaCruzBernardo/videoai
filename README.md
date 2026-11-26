# videoai

Crea videos de 2-5 minutos con IA 100% local (sin pagar APIs): guion con Ollama, voz con Piper,
imágenes con SD-Turbo, tus videos como material, y montaje con FFmpeg.

## Requisitos
- Windows 10/11 con winget
- GPU NVIDIA (probado en RTX 3050 6 GB) y unos 15 GB libres

## Uso
    git clone https://github.com/GianMarcoDelaCruzBernardo/videoai.git
    cd videoai
    powershell -ExecutionPolicy Bypass -File .\autovideo.ps1

La primera vez instala Python 3.11, FFmpeg, Ollama, PyTorch y los modelos. Después solo genera el video.
El resultado queda en `C:\Users\<usuario>\AutoVideo\salida\`.

## Ejemplos
    .\autovideo.ps1 -Prompt "tema del video" -Minutes 3
    .\autovideo.ps1 -Prompt "tema" -Text .\texto.txt -Media .\video.mp4
    .\autovideo.ps1 -Prompt "tema" -Voice es_ES-davefx-medium

## Opciones
-Text (la voz lee tu texto), -Media (videos/imágenes), -Info (links o texto de apoyo), -Minutes, -Voice,
-Lang es|en, -Tts piper|edge, -ImageModel, -Music, -NoSubs, -ComfyWorkflow/-ComfyEvery, -Setup (reinstalar).

## Notas
- Las imágenes con SD-Turbo tienen licencia no comercial.
- Usa solo material (videos, imágenes, textos) del que tengas derechos.
