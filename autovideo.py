#!/usr/bin/env python3
"""
AutoVideo: prompt + imÃ¡genes/videos/links  ->  video final de 2-5 min, todo local.

Pipeline (todo corre en tu PC):
  1. Analiza tu material (imÃ¡genes/videos con modelo de visiÃ³n, audio de videos con Whisper, links/textos)
  2. Escribe el guion escena por escena con un LLM local (Ollama)
  3. Genera la voz de cada escena (Piper local, con respaldo edge-tts)
  4. Crea los visuales: tu material, imÃ¡genes IA (SD-Turbo) o clips animados (ComfyUI + Wan/LTX, opcional)
  5. Renderiza cada escena (animaciÃ³n Ken Burns, fundidos), une todo, subtÃ­tulos y mÃºsica con FFmpeg
Es reanudable: si falla, vuelve a ejecutar con --resume <carpeta>.
"""
import argparse, base64, json, math, re, subprocess, sys, time
import urllib.error, urllib.parse, urllib.request
from pathlib import Path

OLLAMA, COMFY = "http://127.0.0.1:11434", "http://127.0.0.1:8188"
W, H, FPS = 1280, 720, 24
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VID_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
VOICES = Path.home() / ".autovideo_voices"
LANGS = {
    "es": ("espaÃ±ol", "es_MX-ald-medium", "es-PE-AlexNeural"),   # voces masculinas
    "en": ("English", "en_US-ryan-medium", "en-US-GuyNeural"),
}


# ---------------------------------------------------------------- utilidades
def sh(cmd, cwd=None, inp=None):
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, input=inp, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))[:160]}\n{r.stderr[-700:]}")
    return r.stdout


def http_json(url, data=None, timeout=900):
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def duration(p):
    return float(sh(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p]).strip())


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- LLM (Ollama)
def llm(prompt, model, images=None, as_json=False, system=None):
    body = {"model": model, "prompt": prompt, "stream": False, "keep_alive": "10m",
            "options": {"temperature": 0.7}}
    if system:
        body["system"] = system
    if images:
        body["images"] = [base64.b64encode(Path(i).read_bytes()).decode() for i in images]
    if as_json:
        body["format"] = "json"
    for attempt in range(3):
        try:
            out = http_json(f"{OLLAMA}/api/generate", body)["response"].strip()
            return json.loads(out) if as_json else out
        except json.JSONDecodeError:
            if attempt == 2:
                raise
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Ollama respondiÃ³ error {e.code} con el modelo {model} (Â¿falta descargarlo? ollama pull {model})")
        except urllib.error.URLError:
            sys.exit("No encuentro Ollama. Ãbrelo (ollama serve) y revisa que el modelo estÃ© descargado.")


def unload_ollama(*models):
    for m in models:
        try:
            http_json(f"{OLLAMA}/api/generate", {"model": m, "keep_alive": 0}, timeout=30)
        except Exception:
            pass


# ---------------------------------------------------------------- 1. material y contexto
def load_info(items, wd):
    """Devuelve (texto, archivos_media). Los links a imagen/video se descargan como material."""
    chunks, extra = [], []
    exts = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "video/mp4": ".mp4",
            "video/webm": ".webm"}
    for i in items:
        try:
            if i.startswith("http"):
                if re.search(r"youtube\.com|youtu\.be", i):
                    log("  los links de YouTube no se pueden leer: descarga el video y pÃ¡salo como material")
                    continue
                req = urllib.request.Request(i, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    ctype = r.headers.get_content_type()
                    data = r.read(40_000_000)
                if ctype.startswith(("image/", "video/")):
                    f = wd / f"ref_{len(extra) + 1}{exts.get(ctype, '.jpg' if ctype.startswith('image/') else '.mp4')}"
                    f.write_bytes(data)
                    extra.append(f)
                    log(f"  el link era una {ctype.split('/')[0]}: lo uso como material ({f.name})")
                elif "html" in ctype or ctype.startswith("text/") or "json" in ctype:
                    html = data.decode("utf-8", "ignore")
                    html = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
                    chunks.append(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))[:6000])
                else:
                    log(f"  tipo de link no soportado ({ctype}), lo ignoro")
            elif Path(i).is_file():
                chunks.append(Path(i).read_text(errors="ignore")[:6000])
            else:
                chunks.append(i[:6000])
        except Exception as e:
            log(f"  no pude leer {i[:60]}: {e}")
    return "\n---\n".join(chunks), extra


def expand_media(paths):
    files = []
    for p in map(Path, paths):
        files += sorted(f for f in p.iterdir() if f.is_file()) if p.is_dir() else [p]
    return [f for f in files if f.suffix.lower() in IMG_EXT | VID_EXT]


def transcribe(video, wd):
    try:
        from faster_whisper import WhisperModel
        wav = wd / f"{video.stem}.wav"
        sh(["ffmpeg", "-y", "-i", video, "-vn", "-ac", "1", "-ar", "16000", wav])
        segs, _ = WhisperModel("base", device="cpu", compute_type="int8").transcribe(str(wav))
        return " ".join(s.text for s in segs)[:4000]
    except Exception:
        return ""


def analyze_media(files, wd, vmodel, with_audio=True, describe=True):
    items, transcripts = [], []
    for p in files:
        is_vid = p.suffix.lower() in VID_EXT
        frame = p
        if is_vid:
            frame = wd / f"frame_{p.stem}.jpg"
            if not frame.exists():
                sh(["ffmpeg", "-y", "-ss", "0.5", "-i", p, "-frames:v", "1", "-vf", "scale=640:-2", frame])
            t = transcribe(p, wd) if with_audio else ""
            if t:
                transcripts.append(f"[{p.name}] {t}")
        try:
            desc = llm("Describe esta imagen en una frase corta, en espaÃ±ol.", vmodel, images=[frame]) if describe else p.stem
        except Exception:
            desc = p.stem
        items.append({"file": str(p), "name": p.name, "type": "video" if is_vid else "image", "desc": desc})
        log(f"  material: {p.name} -> {desc[:70]}")
    return items, "\n".join(transcripts)


# ---------------------------------------------------------------- 2. guion
EN_WORDS = {"the", "and", "from", "your", "with", "that", "this", "for", "you", "are", "to", "of", "is", "it"}


def wrong_lang(text, lang):
    if lang != "es":
        return False
    return sum(w in EN_WORDS for w in re.findall(r"[a-zÃ¡Ã©Ã­Ã³ÃºÃ±]+", text.lower())) >= 2


def _words(t):
    return {x for x in re.findall(r"\w+", t.lower()) if len(x) > 3}


def too_similar(narr, done):
    w = _words(narr)
    return any(w and _words(d) and len(w & _words(d)) / len(w | _words(d)) > 0.4 for d in done)


def clean_source(text):
    text = re.sub(r"\[\d+(?:[,\s\-â€“]*\d+)*\]", "", text)  # marcas de cita [1], [4][5]
    lines = []
    for ln in text.splitlines():
        ln = re.sub(r"^(\d+[.)]|[-â€¢*])\s+", "", ln.strip())
        if ln:
            lines.append(ln if re.search(r"[.!?:;)]$", ln) else ln + ".")  # los tÃ­tulos pasan a ser frases
    return re.sub(r"\s+", " ", " ".join(lines))


def chunk_text(text, max_words=45):
    """Parte el texto en escenas consecutivas por oraciones: sin repetir ni saltarse nada."""
    chunks, cur = [], []
    for sent in re.split(r"(?<=[.!?])\s+", clean_source(text)):
        if cur and sum(len(x.split()) for x in cur) + len(sent.split()) > max_words:
            chunks.append(" ".join(cur))
            cur = []
        cur.append(sent)
    if cur:
        chunks.append(" ".join(cur))
    if len(chunks) > 1 and len(chunks[-1].split()) < 15:
        chunks[-2] += " " + chunks.pop()
    return chunks


def source_script(a, text, wd):
    """El guion ES tu texto, escena por escena. La IA solo decide quÃ© imagen ilustra cada parte."""
    system = "Eres director de arte de documentales. Respondes SOLO JSON vÃ¡lido."
    chunks = chunk_text(text)
    if a.media_only and not a.rewrite:
        log(f"  {len(chunks)} escenas (tu texto tal cual)")
        return {"title": a.prompt, "look": "", "scenes": [{"narration": c, "visual": ""} for c in chunks]}
    look = llm(f"Tema: {a.prompt}\nTexto: {clean_source(text)[:900]}\n\nEscribe en INGLÃ‰S una descripciÃ³n visual corta y fija "
               "(lugar, Ã©poca, vestimenta, estilo fotogrÃ¡fico documental) para que todas las imÃ¡genes del video sean consistentes. "
               'Responde SOLO JSON: {"look": "..."}', a.llm, as_json=True, system=system).get("look", "")
    scenes = []
    for i, c in enumerate(chunks, 1):
        narr = c
        if a.rewrite:
            r = llm(f"Reescribe este fragmento como narraciÃ³n hablada natural en {a.lang_name}, SIN aÃ±adir ni quitar datos y con "
                    f'longitud parecida:\n{c}\nResponde SOLO JSON: {{"narration": "..."}}', a.llm, as_json=True, system=system)
            cand = str(r.get("narration", "")).strip()
            if len(cand.split()) >= 0.6 * len(c.split()) and not wrong_lang(cand, a.lang):
                narr = cand
        v = llm(f"Contexto del video: {a.prompt}\nTexto de esta escena: {c}\n\nDescribe en INGLÃ‰S UNA imagen concreta que ilustre "
                "exactamente esta escena (personas, vestimenta, lugar, acciÃ³n, luz). Sin nombres propios ni palabras en quechua, "
                'sin texto en la imagen. Responde SOLO JSON: {"visual": "..."}', a.llm, as_json=True, system=system)
        scenes.append({"narration": narr, "visual": str(v.get("visual", a.prompt))})
        log(f"  escena {i}/{len(chunks)}")
    return {"title": a.prompt, "look": str(look), "scenes": scenes}


def free_script(a, ctx, wd):
    system = (f"Eres un guionista de videos. Escribes SIEMPRE y SOLO en {a.lang_name}, sin mezclar otros idiomas. "
              f"Respetas exactamente el tema pedido y no inventas otros temas. Nunca repites ideas ni frases.")
    n = max(3, round(a.minutes * 60 / 15))  # ~15 s por escena (35-45 palabras)
    outline = llm(f"{ctx}\n\nCrea el esquema de un video de {a.minutes:g} minutos sobre: {a.prompt}\n"
                  f"Exactamente {n} partes DISTINTAS entre sÃ­ (gancho, desarrollo, cierre), cada una con una idea diferente. Responde SOLO JSON: "
                  '{"title": "...", "look": "descripciÃ³n visual FIJA en inglÃ©s de personajes y estilo de arte, para que todas las imÃ¡genes se vean consistentes", '
                  '"beats": ["idea de cada parte", "..."]}', a.llm, as_json=True, system=system)
    beats = [str(b) for b in outline["beats"]][:n]
    scenes, done = [], []
    for i, b in enumerate(beats, 1):
        hint = ""
        for attempt in range(3):
            recent = " | ".join(x[:160] for x in done[-3:]) or "(nada todavÃ­a)"
            s = llm(f"{ctx}\n\nTema del video: {a.prompt}\nTÃ­tulo: {outline['title']}\nParte {i}/{len(beats)}: {b}\n"
                    f"Ya narrado (NO repetir ideas ni frases): {recent}\n\n"
                    f"Escribe la narraciÃ³n de esta parte en {a.lang_name}: entre 35 y 45 palabras, tono natural.{hint} Responde SOLO JSON: "
                    '{"narration": "...", "visual": "descripciÃ³n visual en INGLÃ‰S de la escena para generar una imagen (acciÃ³n, encuadre, luz), sin texto en la imagen"}',
                    a.llm, as_json=True, system=system)
            narr = str(s.get("narration", "")).replace("\n", " ").strip()
            if len(narr.split()) >= 28 and not wrong_lang(narr, a.lang) and not too_similar(narr, done):
                break
            hint = f" IMPORTANTE: mÃ­nimo 35 palabras, SOLO en {a.lang_name}, y diferente a todo lo ya narrado."
        scenes.append({"narration": narr or b, "visual": str(s.get("visual", b))})
        done.append(narr)
        log(f"  guion {i}/{len(beats)}")
    return {"title": outline.get("title", a.prompt), "look": str(outline.get("look", "")), "scenes": scenes}


def make_script(a, ctx, text, wd):
    f = wd / "script.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    data = source_script(a, text, wd) if text else free_script(a, ctx, wd)
    f.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


def read_text_arg(t):
    if not t:
        return ""
    try:
        p = Path(t.strip().strip('"'))
        if p.is_file():
            data = p.read_bytes()
            if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
                return data.decode("utf-16", errors="ignore")
            if b"\x00" in data[:200]:
                return data.decode("utf-16-le", errors="ignore")
            try:
                return data.decode("utf-8-sig")
            except UnicodeDecodeError:
                return data.decode("cp1252", errors="replace")
    except OSError:
        pass
    if len(t) < 260 and re.search(r"\.(txt|md|docx?)\s*$", t, re.I):
        sys.exit(f"No encuentro el archivo de texto: {t}\nCarpeta actual: {Path.cwd()}\n"
                 "Revisa el nombre exacto con: Get-ChildItem *.txt")
    return t


# ---------------------------------------------------------------- 2b. quÃ© parte de tu material va con cada escena
def segment_media(media, wd, vmodel, seg_len, describe=True):
    f = wd / "segments.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    total = sum(duration(m["file"]) for m in media if m["type"] == "video")
    step = max(seg_len, total / 60)  # como mÃ¡ximo ~60 fragmentos en total
    segs = []
    for m in media:
        if m["type"] == "image":
            segs.append({"file": m["file"], "ss": 0.0, "len": 8.0, "desc": m["desc"]})
            continue
        vd, t = duration(m["file"]), 0.0
        while t < vd - 0.8:
            ln = min(step, vd - t)
            desc = ""
            if describe:
                fr = wd / f"seg_{Path(m['file']).stem}_{int(t)}.jpg"
                sh(["ffmpeg", "-y", "-ss", f"{t + ln / 2:.2f}", "-i", m["file"], "-frames:v", "1", "-vf", "scale=640:-2", fr])
                try:
                    desc = llm("Describe esta imagen en una frase corta, en espaÃ±ol.", vmodel, images=[fr])
                except Exception:
                    desc = "(sin descripciÃ³n)"
            segs.append({"file": m["file"], "ss": round(t, 2), "len": round(ln, 2), "desc": desc})
            t += ln
        log(f"  {Path(m['file']).name}: {vd:.0f} s de video")
    f.write_text(json.dumps(segs, ensure_ascii=False, indent=1), encoding="utf-8")
    return segs


def plan_clips(scenes, durs, segs, a, wd):
    """Modo --media-only: reparte TU material alternando entre TODOS tus videos (en proporciÃ³n a lo que dura cada uno),
    sin repetir fragmentos mientras alcance."""
    f = wd / "plan_clips.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    files = []
    for s_ in segs:
        if s_["file"] not in files:
            files.append(s_["file"])
    idx = {fl: [j for j, s_ in enumerate(segs) if s_["file"] == fl] for fl in files}
    tot = {fl: sum(segs[j]["len"] for j in idx[fl]) for fl in files}
    done = {fl: 0.0 for fl in files}
    pool, narr = sum(tot.values()), sum(durs)
    log(f"  tu material dura {pool / 60:.1f} min ({len(files)} archivos) y la narraciÃ³n {narr / 60:.1f} min")
    if pool < narr:
        log(f"  OJO: falta material, ~{(1 - pool / narr) * 100:.0f}% del video tendrÃ¡ que repetir fragmentos (agrega mÃ¡s videos)")
    uses, off, plan = [0] * len(segs), [0.0] * len(segs), []

    def pick():
        fl = min(files, key=lambda x: done[x] / tot[x])  # el video que va mÃ¡s atrasado
        lvl = min(uses[j] for j in idx[fl])
        return fl, next(j for j in idx[fl] if uses[j] == lvl)

    for i, d in enumerate(durs, 1):
        clips, need = [], d
        while need > 0.05:
            fl, k = pick()
            seg = segs[k]
            t = min(seg["len"] - off[k], need)
            clips.append({"file": seg["file"], "ss": round(seg["ss"] + off[k], 2), "t": round(t, 2)})
            off[k] += t
            done[fl] += t
            need -= t
            if off[k] >= seg["len"] - 0.05:  # fragmento agotado
                uses[k] += 1
                off[k] = 0.0
        plan.append(clips)
        log(f"  escena {i}: {len(clips)} fragmentos de tu material")
    for fl in files:
        log(f"  usado de {Path(fl).name}: {done[fl]:.0f} s de {tot[fl]:.0f} s")
    f.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    return plan


def match_segments(scenes, segs, a, wd, allow_none):
    """Elige, para cada escena, el fragmento de tu material que mejor la ilustra (o -1 = generar imagen IA)."""
    f = wd / "plan.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    lst = "\n".join(f"{i}: {s['desc']}" for i, s in enumerate(segs))
    used, plan = [], []
    for i, sc in enumerate(scenes, 1):
        rule = ("Si NINGÃšN fragmento ilustra bien el texto, responde -1." if allow_none
                else "Debes elegir el fragmento mÃ¡s parecido.")
        try:
            r = llm(f"Texto narrado: {sc['narration']}\n\nFragmentos disponibles (nÃºmero: descripciÃ³n):\n{lst}\n\n"
                    f"Ya usados: {used}\nElige el fragmento que mejor ilustra el texto y prefiere uno NO usado. {rule} "
                    'Responde SOLO JSON: {"best": nÃºmero}', a.llm, as_json=True)
            b = int(r.get("best", -1))
        except Exception:
            b = -1
        if not 0 <= b < len(segs) or used.count(b) >= 2:
            b = -1 if allow_none else min(range(len(segs)), key=lambda k: (used.count(k), k))
        if b >= 0:
            used.append(b)
            plan.append({"kind": "seg", "file": segs[b]["file"], "ss": segs[b]["ss"]})
        else:
            plan.append({"kind": "gen"})
        log(f"  escena {i}: " + (f"tu material (fragmento {b})" if b >= 0 else "imagen IA"))
    f.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    return plan


# ---------------------------------------------------------------- 3. voz
def make_voice(text, base, a):
    wav, mp3 = base.with_suffix(".wav"), base.with_suffix(".mp3")
    for f in (wav, mp3):
        if f.exists():
            return f
    _, pvoice, evoice = LANGS[a.lang]
    if a.voice:
        pvoice, evoice = (a.voice, evoice) if a.tts == "piper" else (pvoice, a.voice)
    if a.tts == "piper":
        try:
            VOICES.mkdir(exist_ok=True)
            if not (VOICES / f"{pvoice}.onnx").exists():
                sh([sys.executable, "-m", "piper.download_voices", pvoice], cwd=VOICES)
            sh([sys.executable, "-m", "piper", "-m", pvoice, "-f", wav.resolve()], cwd=VOICES, inp=text)
            return wav
        except Exception as e:
            log(f"  Piper fallÃ³ ({str(e)[-120:]}), uso edge-tts")
    sh([sys.executable, "-m", "edge_tts", "--voice", evoice, "--text", text, "--write-media", mp3])
    return mp3


# ---------------------------------------------------------------- 4. visuales
_pipe = None
ALLOW_FALLBACK = False
IMAGE_MODEL = "stabilityai/sd-turbo"


def fallback_card(out, idx):
    colors = ["1e293b", "312e81", "134e4a", "4c1d95", "7c2d12"]
    sh(["ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=0x{colors[idx % 5]}:s={W}x{H}", "-frames:v", "1", out])
    return out


def gen_image(prompt, out, idx):
    global _pipe
    try:
        import torch
        from diffusers import AutoPipelineForText2Image
        if _pipe is None:
            _pipe = AutoPipelineForText2Image.from_pretrained(
                IMAGE_MODEL, torch_dtype=torch.float16, variant="fp16")
            _pipe.enable_model_cpu_offload()
        img = _pipe(prompt + ", cinematic, highly detailed, no text", num_inference_steps=2,
                    guidance_scale=0.0, width=912, height=512).images[0]
        img.save(out)
        return out
    except Exception as e:
        if not ALLOW_FALLBACK:
            sys.exit(f"\nLa generaciÃ³n de imÃ¡genes IA fallÃ³: {e}\n"
                     f"Corrige el error y continÃºa con --resume (el guion y las voces ya estÃ¡n guardados).")
        log(f"  imagen IA fallÃ³ ({str(e)[-120:]}), uso tarjeta de color")
        return fallback_card(out, idx)


def free_gpu():
    global _pipe
    _pipe = None
    try:
        import gc, torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass


def comfy_clip(prompt, out_base, workflow):
    wf = Path(workflow).read_text(encoding="utf-8").replace("{{PROMPT}}", json.dumps(prompt)[1:-1])
    pid = http_json(f"{COMFY}/prompt", {"prompt": json.loads(wf)})["prompt_id"]
    for _ in range(1800):
        h = http_json(f"{COMFY}/history/{pid}", timeout=30).get(pid)
        if h and h.get("outputs"):
            for o in h["outputs"].values():
                for k in ("videos", "gifs", "images"):
                    for f in o.get(k, []):
                        q = urllib.parse.urlencode({"filename": f["filename"], "subfolder": f.get("subfolder", ""),
                                                    "type": f.get("type", "output")})
                        dest = out_base.with_suffix(Path(f["filename"]).suffix)
                        dest.write_bytes(urllib.request.urlopen(f"{COMFY}/view?{q}", timeout=120).read())
                        return dest
            raise RuntimeError("ComfyUI no devolviÃ³ archivo")
        time.sleep(4)
    raise TimeoutError("ComfyUI tardÃ³ demasiado")


def find_visual(vdir, i):
    for f in sorted(vdir.glob(f"v{i:03d}.*")):
        return f
    return None


# ---------------------------------------------------------------- 5. render
def render_scene(src, d, voice, out, idx, ss=0.0):
    if out.exists():
        return
    fade = f"fade=t=in:st=0:d=0.3,fade=t=out:st={d - 0.3:.2f}:d=0.3"
    if src.suffix.lower() in IMG_EXT:
        frames = int(d * FPS) + 2
        zoom = ("z='min(zoom+0.0006,1.25)'" if idx % 2 == 0
                else "z='if(eq(on,0),1.25,max(zoom-0.0006,1.0))'")
        vf = (f"scale=2560:1440:force_original_aspect_ratio=increase,crop=2560:1440,"
              f"zoompan={zoom}:d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={W}x{H}:fps={FPS},{fade}")
        pre = []
    else:
        vf = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1,fps={FPS},{fade}"
        pre = ["-stream_loop", "-1", "-ss", f"{ss:.2f}"]
    sh(["ffmpeg", "-y", *pre, "-i", src, "-i", voice, "-vf", vf, "-af", "apad,aresample=48000",
        "-t", f"{d:.2f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-ac", "2", "-map", "0:v:0", "-map", "1:a:0", out])


def render_multi(clips, d, voice, out):
    """Una escena armada con varios fragmentos de tus videos, uno tras otro, con la voz encima."""
    if out.exists():
        return
    fade = f"fade=t=in:st=0:d=0.3,fade=t=out:st={d - 0.3:.2f}:d=0.3"
    cmd, parts = ["ffmpeg", "-y"], []
    for i, c in enumerate(clips):
        if Path(c["file"]).suffix.lower() in IMG_EXT:
            cmd += ["-loop", "1", "-t", f"{c['t']:.2f}", "-i", c["file"]]
        else:
            cmd += ["-ss", f"{c['ss']:.2f}", "-t", f"{c['t']:.2f}", "-i", c["file"]]
        parts.append(f"[{i}:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1,"
                     f"fps={FPS},setpts=PTS-STARTPTS[v{i}]")
    n = len(clips)
    parts.append("".join(f"[v{i}]" for i in range(n)) +
                 f"concat=n={n}:v=1:a=0,tpad=stop_mode=clone:stop_duration=1,{fade}[v]")
    parts.append(f"[{n}:a]apad,aresample=48000[a]")
    sh([*cmd, "-i", voice, "-filter_complex", ";".join(parts), "-map", "[v]", "-map", "[a]", "-t", f"{d:.2f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-ac", "2", out])


def srt_time(t):
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)) % 1000:03d}"


def write_srt(scenes_info, path):
    lines, n, t0 = [], 1, 0.0
    for narr, d in scenes_info:
        words = narr.split()
        chunks = [" ".join(words[i:i + 8]) for i in range(0, len(words), 8)] or [""]
        per = (d - 0.4) / max(1, len(words))
        t = t0
        for c in chunks:
            dt = per * len(c.split())
            lines += [str(n), f"{srt_time(t)} --> {srt_time(t + dt)}", c, ""]
            n, t = n + 1, t + dt
        t0 += d
    path.write_text("\n".join(lines), encoding="utf-8")


def finalize(wd, music, subs):
    style = "subtitles=subs.srt:force_style='FontSize=18,Outline=2,Shadow=0,MarginV=28'"
    cmd = ["ffmpeg", "-y", "-i", "joined.mp4"]
    if music:
        cmd += ["-stream_loop", "-1", "-i", str(Path(music).resolve())]
        v = f"[0:v]{style}[v];" if subs else "[0:v]null[v];"
        cmd += ["-filter_complex", v + "[1:a]volume=0.12[m];[0:a][m]amix=inputs=2:duration=first:dropout_transition=0[a]",
                "-map", "[v]", "-map", "[a]"]
    elif subs:
        cmd += ["-vf", style, "-map", "0:v", "-map", "0:a", "-c:a", "copy"]
    else:
        cmd += ["-c", "copy"]
    if subs or music:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
        if music:
            cmd += ["-c:a", "aac", "-b:a", "160k"]
    sh(cmd + ["final.mp4"], cwd=wd)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Video con IA 100% local a partir de un prompt")
    ap.add_argument("prompt", help="de quÃ© trata el video (contexto y estilo)")
    ap.add_argument("--text", help="texto (archivo .txt o texto) que la voz debe narrar, en orden y sin repetir")
    ap.add_argument("--rewrite", action="store_true", help="con --text: la IA reescribe cada fragmento en lenguaje hablado")
    ap.add_argument("--media", nargs="*", default=[], help="imÃ¡genes, videos o carpetas de referencia")
    ap.add_argument("--info", nargs="*", default=[], help="links, archivos .txt o texto con informaciÃ³n de fondo")
    ap.add_argument("--minutes", type=float, default=None, help="duraciÃ³n objetivo (sin --text); por defecto 3")
    ap.add_argument("--lang", default="es", choices=LANGS)
    ap.add_argument("--voice", help="voz Piper (ej. es_ES-davefx-medium) o voz edge-tts segÃºn --tts")
    ap.add_argument("--llm", default="qwen2.5:7b", help="modelo de Ollama para el guion")
    ap.add_argument("--vision-model", default="moondream", help="modelo de Ollama para describir tu material")
    ap.add_argument("--image-model", default="stabilityai/sd-turbo", help="p. ej. stabilityai/sdxl-turbo (mejor, mÃ¡s lento)")
    ap.add_argument("--tts", default="piper", choices=["piper", "edge"])
    ap.add_argument("--seg-seconds", type=float, default=6, help="tamaÃ±o de los fragmentos en que se analiza tu video")
    ap.add_argument("--comfy-workflow", help="workflow de ComfyUI (formato API) con {{PROMPT}} en el texto")
    ap.add_argument("--comfy-every", type=int, default=0, help="usar ComfyUI/Wan cada N escenas (0 = nunca)")
    ap.add_argument("--music", help="archivo de mÃºsica de fondo")
    ap.add_argument("--media-only", action="store_true", help="usar SOLO tu material como visuales (sin imÃ¡genes IA)")
    ap.add_argument("--no-subs", action="store_true")
    ap.add_argument("--allow-fallback", action="store_true", help="si falla la imagen IA, usar tarjetas de color")
    ap.add_argument("--out", default="salida")
    ap.add_argument("--resume", help="carpeta de una ejecuciÃ³n anterior")
    a = ap.parse_args()
    a.lang_name = LANGS[a.lang][0]
    global ALLOW_FALLBACK, IMAGE_MODEL
    ALLOW_FALLBACK, IMAGE_MODEL = a.allow_fallback, a.image_model

    wd = Path(a.resume) if a.resume else Path(a.out) / time.strftime("video_%Y%m%d_%H%M%S")
    (wd / "voces").mkdir(parents=True, exist_ok=True)
    (wd / "visuales").mkdir(exist_ok=True)
    (wd / "escenas").mkdir(exist_ok=True)

    log("1/5 Analizando material y contexto")
    text = read_text_arg(a.text)
    if text:
        log(f"  texto leÃ­do: {len(text.split())} palabras")
    info, extra_media = load_info(a.info, wd)
    media, transcript = analyze_media(expand_media(a.media) + extra_media, wd, a.vision_model, with_audio=not text, describe=not a.media_only)
    if a.media_only and not media:
        sys.exit("--media-only necesita material: pasa un video o imÃ¡genes con --media")
    if a.minutes is None and a.media_only:
        vsum = sum(duration(m["file"]) for m in media if m["type"] == "video")
        a.minutes = max(0.5, vsum / 60) if vsum > 0 else None
    a.minutes = a.minutes or 3
    mtxt = "\n".join(f"- {m['name']} ({m['type']}): {m['desc']}" for m in media) or "(ninguno)"
    ctx = f"TEMA: {a.prompt}\nIDIOMA: {a.lang_name}\nMATERIAL DEL USUARIO:\n{mtxt}"
    if info:
        ctx += f"\nINFORMACIÃ“N DE REFERENCIA:\n{info}"
    if transcript:
        ctx += f"\nAUDIO DE VIDEOS DE REFERENCIA:\n{transcript}"

    log("2/5 " + ("Preparando escenas con tu texto" if text else "Escribiendo guion"))
    script = make_script(a, ctx, text, wd)
    scenes = script["scenes"]
    vp = lambda s: f"{s['visual']}, {script.get('look', '')}".strip(", ")

    log("3/5 Generando voces")
    voices = []
    for i, sc in enumerate(scenes, 1):
        voices.append(make_voice(sc["narration"], wd / "voces" / f"s{i:03d}", a))
        log(f"  voz {i}/{len(scenes)}")
    durs = [duration(v) + 0.4 for v in voices]

    plan, clip_plan = [{"kind": "gen"} for _ in scenes], None
    if media:
        log("3b/5 Eligiendo quÃ© parte de tu material va en cada escena")
        segs = segment_media(media, wd, a.vision_model, a.seg_seconds, describe=not a.media_only)
        if a.media_only:
            clip_plan = plan_clips(scenes, durs, segs, a, wd)
        else:
            plan = match_segments(scenes, segs, a, wd, allow_none=True)
    unload_ollama(a.llm, a.vision_model)

    use_comfy = bool(a.comfy_workflow and a.comfy_every)
    log("4/5 Creando visuales" + (" (omitido: solo tu material, sin imÃ¡genes IA)" if a.media_only else ""))
    for i, s in enumerate(scenes, 1):  # pasada 1: imÃ¡genes IA
        if a.media_only or plan[i - 1]["kind"] == "seg" or find_visual(wd / "visuales", i) or (use_comfy and i % a.comfy_every == 0):
            continue
        gen_image(vp(s), wd / "visuales" / f"v{i:03d}.png", i)
        log(f"  imagen {i}/{len(scenes)}")
    free_gpu()
    if use_comfy and not a.media_only:  # pasada 2: clips animados con ComfyUI
        for i, s in enumerate(scenes, 1):
            if i % a.comfy_every or plan[i - 1]["kind"] == "seg" or find_visual(wd / "visuales", i):
                continue
            try:
                comfy_clip(vp(s), wd / "visuales" / f"v{i:03d}", a.comfy_workflow)
            except Exception as e:
                log(f"  ComfyUI fallÃ³ en escena {i} ({e}), uso imagen IA")
                gen_image(vp(s), wd / "visuales" / f"v{i:03d}.png", i)
            log(f"  clip IA {i}")
        free_gpu()

    log("5/5 Renderizando y uniendo")
    info_scenes, concat = [], []
    for i, s in enumerate(scenes, 1):
        d = durs[i - 1]
        out = wd / "escenas" / f"s{i:03d}.mp4"
        if clip_plan:
            render_multi(clip_plan[i - 1], d, voices[i - 1], out)
        else:
            pl = plan[i - 1]
            src, ss = (Path(pl["file"]), pl["ss"]) if pl["kind"] == "seg" else (find_visual(wd / "visuales", i), 0.0)
            render_scene(src, d, voices[i - 1], out, i, ss)
        info_scenes.append((s["narration"], d))
        concat.append(f"file 'escenas/{out.name}'")
        log(f"  escena {i}/{len(scenes)}")
    (wd / "lista.txt").write_text("\n".join(concat), encoding="utf-8")
    write_srt(info_scenes, wd / "subs.srt")
    sh(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "lista.txt", "-c", "copy", "joined.mp4"], cwd=wd)
    finalize(wd, a.music, not a.no_subs)
    total = sum(d for _, d in info_scenes)
    log(f"LISTO ({total / 60:.1f} min): {(wd / 'final.mp4').resolve()}")
    if not text and total < a.minutes * 60 * 0.85:
        log(f"  quedÃ³ mÃ¡s corto que los {a.minutes:g} min pedidos (la voz habla mÃ¡s rÃ¡pido de lo estimado)")


if __name__ == "__main__":
    main()