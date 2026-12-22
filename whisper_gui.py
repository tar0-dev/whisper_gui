import contextlib
import faulthandler
import gc
import importlib.util
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

VERSION = "v6"

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "whisper_gui")
try:
    os.makedirs(CACHE_DIR, exist_ok=True)
    _crash_log = open(os.path.join(CACHE_DIR, "crash.log"), "a", buffering=1)
    faulthandler.enable(_crash_log)
except Exception:
    pass


def log_error(text):
    try:
        with open(os.path.join(CACHE_DIR, "error.log"), "a", encoding="utf-8") as f:
            f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n{text}\n")
    except Exception:
        pass


APP_DIR = os.path.dirname(os.path.abspath(__file__))
if any(os.path.exists(os.path.join(APP_DIR, n)) for n in ("ffmpeg.exe", "ffmpeg")):
    os.environ["PATH"] = APP_DIR + os.pathsep + os.environ.get("PATH", "")

FFMPEG_HELP = (
    "Не найден ffmpeg — он нужен, чтобы читать аудио и видео из файлов.\n\n"
    "Как установить на Windows:\n"
    "1. Откройте PowerShell и выполните:\n"
    "       winget install Gyan.FFmpeg\n"
    "2. Закройте и заново откройте программу (и терминал), "
    "чтобы обновился PATH.\n\n"
    "Альтернатива: скачайте сборку с https://www.gyan.dev/ffmpeg/builds/ "
    "(ffmpeg-release-essentials.zip), возьмите из папки bin файл ffmpeg.exe "
    "и положите его рядом с whisper_gui.py.\n\n"
    "Проверка: в терминале команда  ffmpeg -version  должна выводить версию.\n"
    "(Запись с микрофона работает и без ffmpeg.)"
)

GPU_HELP = (
    "Чтобы Whisper работал на видеокарте NVIDIA, нужна версия PyTorch с CUDA. "
    "Сейчас, скорее всего, стоит версия только для процессора — "
    "на Windows pip ставит именно её по умолчанию.\n\n"
    "1. Обновите драйвер NVIDIA. Команда  nvidia-smi  в терминале "
    "должна показывать вашу видеокарту.\n\n"
    "2. Выполните в терминале:\n"
    "       pip uninstall -y torch torchvision torchaudio\n"
    "       pip install torch --index-url https://download.pytorch.org/whl/cu128\n\n"
    "   cu128 — для видеокарт RTX 20/30/40/50. Если не заработает "
    "(старые GTX 10xx и т. п.), попробуйте cu126 вместо cu128.\n\n"
    "3. Перезапустите программу.\n\n"
    "Проверка:\n"
    "       python -c \"import torch; print(torch.cuda.is_available())\"\n"
    "должно вывести True.\n\n"
    "Видеокарты AMD и Intel Whisper через PyTorch на Windows не поддерживает — "
    "останется работа на процессоре."
)

try:
    import numpy as np
except ImportError:
    np = None

try:
    import sounddevice as sd
except Exception:
    sd = None

SAMPLE_RATE = 16000

MODELS = ["tiny", "base", "small", "medium", "large-v2", "large-v3", "turbo"]
MODEL_HINTS = (
    "turbo — быстро и почти как large; large-v3/large-v2 — самая высокая точность, "
    "но тяжелее; small/medium — для слабых компьютеров. "
    "Пакетный режим ускоряет всё в разы, но только на видеокарте."
)

LANGUAGES = {
    "Автоопределение": None,
    "Русский": "ru",
    "English": "en",
    "Українська": "uk",
    "Беларуская": "be",
    "Қазақша": "kk",
    "Deutsch": "de",
    "Français": "fr",
    "Español": "es",
    "Italiano": "it",
    "Polski": "pl",
    "Türkçe": "tr",
    "中文": "zh",
    "日本語": "ja",
}

DEVICES = {
    "Авто (видеокарта, если есть)": "auto",
    "Видеокарта (CUDA)": "cuda",
    "Процессор": "cpu",
}

ENGINES = {
    "Пакетный (быстрее)": "batch",
    "Классический": "classic",
}

QUALITY = {
    "Быстро": None,
    "Точнее (beam 5)": 5,
}

PARAGRAPHS = {
    "Короткие": (10, 30, 0.7),
    "Средние": (25, 70, 1.0),
    "Длинные": (50, 140, 1.5),
}

MEDIA_TYPES = [
    ("Аудио и видео", "*.mp3 *.wav *.m4a *.flac *.ogg *.opus *.wma *.aac "
                      "*.mp4 *.mkv *.avi *.mov *.webm *.flv *.m4v"),
    ("Все файлы", "*.*"),
]

LINE_RE = re.compile(r"^\[([\d:.]+)\s*-->\s*([\d:.]+)\]\s*(.*)$")


class Cancelled(Exception):
    pass


class UserError(Exception):
    pass


def is_oom(e):
    low = str(e).lower()
    return isinstance(e, MemoryError) or "out of memory" in low or "not enough memory" in low


def load_audio_ffmpeg(path):
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise UserError(FFMPEG_HELP)
    cmd = [exe, "-nostdin", "-threads", "0", "-i", path,
           "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le",
           "-ar", str(SAMPLE_RATE), "-"]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        out = subprocess.run(cmd, capture_output=True, check=True,
                             creationflags=flags).stdout
    except FileNotFoundError:
        raise UserError(FFMPEG_HELP + f"\n\nПробовал запустить: {exe}")
    except subprocess.CalledProcessError as e:
        tail = e.stderr.decode("utf-8", "replace").strip().splitlines()[-5:]
        raise UserError("ffmpeg не смог прочитать файл:\n" + "\n".join(tail))
    if not out:
        raise UserError("В файле нет звуковой дорожки или он пуст.")
    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0


def parse_ts(text):
    seconds = 0.0
    for part in text.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def fmt_short(t):
    t = int(t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def fmt_srt(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


_CLOSERS = "\"'»”’)]}"


def ends_sentence(text):
    return text.rstrip().rstrip(_CLOSERS).endswith((".", "!", "?", "…"))


def ends_clause(text):
    return text.rstrip().rstrip(_CLOSERS).endswith((",", ";", ":", "—", "–"))


def join_words(words):
    return re.sub(r"\s+", " ", "".join(w[2] for w in words)).strip()


def extract_words(segments):
    words = []
    for seg in segments:
        parts = seg.get("text", "").split()
        if not parts:
            continue
        start, end = float(seg["start"]), float(seg["end"])
        weights = [len(p) + 1 for p in parts]
        total, acc = float(sum(weights)), 0.0
        for part, wt in zip(parts, weights):
            a = start + (end - start) * acc / total
            acc += wt
            words.append((a, start + (end - start) * acc / total, " " + part))
    return words


def group_words(words, min_words, max_words, pause):
    groups, cur = [], []

    def flush():
        if cur:
            groups.append({"start": cur[0][0], "end": cur[-1][1],
                           "text": join_words(cur)})

    for w in words:
        if cur:
            prev, n = cur[-1], len(cur)
            gap = w[0] - prev[1]
            brk = (
                gap >= pause * 2.5
                or (ends_sentence(prev[2]) and (n >= min_words or gap >= pause))
                or (n >= max_words and (ends_sentence(prev[2]) or ends_clause(prev[2])))
                or n >= max_words * 2
            )
            if brk:
                flush()
                cur = []
        cur.append(w)
    flush()
    return groups


_STRONG_HALLU = re.compile(
    r"(субтитры\s+(сделал|создавал|подготовил|предоставил)|редактор\s+субтитров|"
    r"корректор\s+[а-яa-z]\.|dimatorzok|amara\.org|subtitles?\s+by|"
    r"продолжение\s+следует|translated\s+by)", re.I)
_WEAK_HALLU = re.compile(
    r"^(спасибо\s+за\s+(просмотр|внимание)|подписывайтесь\s+на\s+(мой\s+)?канал|"
    r"ставьте\s+лайки|thanks?\s+for\s+watching|thank\s+you\s+for\s+watching|"
    r"до\s+новых\s+встреч|всем\s+пока)[\s.!]*$", re.I)


def _norm(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def clean_segments(segments, duration=None):
    kept = []
    for s in segments:
        text = s.get("text", "").strip()
        if not text:
            continue
        if _STRONG_HALLU.search(text):
            continue
        if _WEAK_HALLU.match(text) and (s.get("no_speech_prob", 0.0) > 0.2
                                        or s.get("avg_logprob", 0.0) < -0.8):
            continue
        if duration is not None and s["start"] >= duration:
            continue
        kept.append(s)

    result, i = [], 0
    while i < len(kept):
        j = i
        while j + 1 < len(kept) and _norm(kept[j + 1]["text"]) == _norm(kept[i]["text"]):
            j += 1
        result.extend(kept[i:i + 1] if j - i + 1 >= 3 else kept[i:j + 1])
        i = j + 1
    return result


def split_speech_chunks(audio, sr=SAMPLE_RATE, max_len=29.0, max_gap=2.0):
    total = len(audio) / sr
    hop = sr // 50
    n = len(audio) // hop
    if n < 5:
        return [(0.0, total)] if total > 0.3 else []

    frames = audio[: n * hop].reshape(n, hop).astype(np.float32)
    db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-10)
    db = np.convolve(db, np.ones(5) / 5, mode="same")
    peak, floor = float(np.percentile(db, 98)), float(np.percentile(db, 5))
    if peak < -65:
        return []

    if peak - floor < 10:
        regions = [(0.0, total)]
    else:
        idx = np.flatnonzero(db > max(floor + 6, peak - 40))
        if idx.size == 0:
            return []
        brk = np.flatnonzero(np.diff(idx) > 1)
        starts = idx[np.r_[0, brk + 1]]
        ends = idx[np.r_[brk, idx.size - 1]] + 1
        regions = []
        for a, b in zip(starts, ends):
            a_t, b_t = a * hop / sr, b * hop / sr
            if regions and a_t - regions[-1][1] < 0.8:
                regions[-1] = (regions[-1][0], b_t)
            else:
                regions.append((a_t, b_t))
        padded = [(max(0.0, a - 0.3), min(total, b + 0.3))
                  for a, b in regions if b - a >= 0.15]
        regions = []
        for a, b in padded:
            if regions and a <= regions[-1][1]:
                regions[-1] = (regions[-1][0], max(b, regions[-1][1]))
            else:
                regions.append((a, b))

    pieces = []
    for s, e in regions:
        while e - s > max_len:
            lo = int((s + max_len * 0.5) * sr / hop)
            hi = min(n, int((s + max_len) * sr / hop))
            cut = s + max_len if hi <= lo else (lo + int(np.argmin(db[lo:hi]))) * hop / sr
            pieces.append((s, cut))
            s = cut
        pieces.append((s, e))

    chunks = []
    for s, e in pieces:
        if chunks and s - chunks[-1][1] <= max_gap and e - chunks[-1][0] <= max_len:
            chunks[-1] = (chunks[-1][0], e)
        else:
            chunks.append((s, e))
    return [(s, e) for s, e in chunks if e - s >= 0.2]


def to_half_safe(model, torch, wh):
    try:
        model.half()
        for m in model.modules():
            if isinstance(m, torch.nn.LayerNorm):
                m.float()
        mel = torch.zeros((1, model.dims.n_mels, 3000), dtype=torch.float16,
                          device=model.device)
        wh.decode(model, mel, wh.DecodingOptions(language="en", fp16=True, sample_len=4))
        return True
    except Exception:
        return False


def auto_batch(model, torch, device, rows_per_item):
    if device != "cuda":
        return 1
    try:
        free = torch.cuda.mem_get_info()[0]
    except Exception:
        return 2
    d = model.dims
    per_row = d.n_text_layer * 2 * d.n_audio_ctx * d.n_text_state * 2
    rows = int(free * 0.55 / (per_row * 1.6))
    return max(1, min(16, rows // rows_per_item))


def tokens_to_segments(tokens, tokenizer, chunk_start, chunk_dur):
    tb = tokenizer.timestamp_begin
    segs, cur, start = [], [], 0.0
    for t in tokens:
        if t >= tb:
            ts = (t - tb) * 0.02
            if cur:
                text = tokenizer.decode(cur).strip()
                if text:
                    segs.append((start, max(ts, start + 0.1), text))
                cur = []
            start = ts
        elif t < tokenizer.eot:
            cur.append(t)
    if cur:
        text = tokenizer.decode(cur).strip()
        if text:
            segs.append((start, max(chunk_dur, start + 0.1), text))
    return [(chunk_start + a, chunk_start + min(b, chunk_dur), text) for a, b, text in segs]


def transcribe_batched(model, wh, torch, audio, language, prompt, beam,
                       device, cancel, emit, duration):
    chunks = split_speech_chunks(audio)
    if not chunks:
        return []
    fp16 = device == "cuda"
    n_samples = wh.audio.N_SAMPLES
    n_mels = model.dims.n_mels

    def mel_of(c):
        x = audio[int(c[0] * SAMPLE_RATE): int(c[1] * SAMPLE_RATE)]
        x = np.pad(x, (0, max(0, n_samples - len(x))))[:n_samples].astype(np.float32)
        m = wh.log_mel_spectrogram(torch.from_numpy(x).to(device), n_mels)
        return m.half() if fp16 else m

    def make_opts(lang, temperature=0.0, best_of=None, beam_size=None):
        return wh.DecodingOptions(language=lang, temperature=temperature,
                                  best_of=best_of, beam_size=beam_size,
                                  prompt=prompt or None, fp16=fp16)

    try:
        tokenizer = wh.tokenizer.get_tokenizer(
            model.is_multilingual, num_languages=model.num_languages)
    except TypeError:
        tokenizer = wh.tokenizer.get_tokenizer(model.is_multilingual)

    with torch.no_grad():
        if language is None:
            step = max(1, len(chunks) // 6)
            sample = chunks[::step][:6]
            _, probs = wh.detect_language(model, torch.stack([mel_of(c) for c in sample]))
            agg = {}
            for p in probs:
                for k, v in p.items():
                    agg[k] = agg.get(k, 0.0) + v
            language = max(agg, key=agg.get)
            emit("status", f"Определён язык: {language}")

        batch = auto_batch(model, torch, device, beam or 1)
        segments, i = [], 0
        while i < len(chunks):
            if cancel.is_set():
                raise Cancelled()
            sub = chunks[i:i + batch]
            try:
                mels = torch.stack([mel_of(c) for c in sub])
                results = wh.decode(model, mels, make_opts(language, beam_size=beam))
            except Exception as e:
                if is_oom(e) and batch > 1:
                    batch = max(1, batch // 2)
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    emit("status", f"Мало видеопамяти — уменьшаю пакет до {batch}")
                    continue
                raise

            for c, r in zip(sub, results):
                silent = r.no_speech_prob > 0.6 and r.avg_logprob < -1.0
                if not silent and (r.compression_ratio > 2.4 or r.avg_logprob < -1.0):
                    for temp in (0.2, 0.4, 0.6, 0.8, 1.0):
                        r = wh.decode(model, mel_of(c), make_opts(language, temp, 5))
                        if r.compression_ratio <= 2.4 and r.avg_logprob >= -1.0:
                            break
                    silent = r.no_speech_prob > 0.6 and r.avg_logprob < -1.0
                if silent:
                    continue
                for s, e, text in tokens_to_segments(r.tokens, tokenizer, c[0], c[1] - c[0]):
                    segments.append({"start": s, "end": e, "text": text,
                                     "avg_logprob": r.avg_logprob,
                                     "no_speech_prob": r.no_speech_prob,
                                     "compression_ratio": r.compression_ratio})
                    emit("seg", s, e, text, duration)
            i += len(sub)
            emit("prog", sub[-1][1], duration)
    return segments


def transcribe_classic(model, audio, language, prompt, beam, device,
                       cancel, emit, duration):
    def on_line(line):
        m = LINE_RE.match(line)
        if m:
            emit("seg", parse_ts(m.group(1)), parse_ts(m.group(2)), m.group(3).strip(), duration)
        elif line.startswith("Detected language"):
            emit("status", line)

    kwargs = {}
    if beam:
        kwargs["beam_size"] = beam
    writer = LineWriter(on_line, cancel)
    with contextlib.redirect_stdout(writer):
        result = model.transcribe(
            audio,
            language=language,
            verbose=True,
            fp16=(device == "cuda"),
            condition_on_previous_text=False,
            temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
            compression_ratio_threshold=2.4,
            logprob_threshold=-1.0,
            no_speech_threshold=0.6,
            initial_prompt=prompt or None,
            **kwargs,
        )
    return result.get("segments", [])


class LineWriter:
    encoding = "utf-8"

    def __init__(self, on_line, cancel_event):
        self.on_line = on_line
        self.cancel = cancel_event
        self.buf = ""

    def write(self, s):
        if self.cancel.is_set():
            raise Cancelled()
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                self.on_line(line.strip())
        return len(s)

    def flush(self):
        pass

    def isatty(self):
        return False


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"Whisper — речь в текст ({VERSION})")
        self.geometry("940x680")
        self.minsize(780, 520)

        self.q = queue.Queue()
        self.cancel = threading.Event()
        self.worker = None

        self.model = None
        self.model_key = None

        self.source = None
        self.raw = []
        self.seg_list = []
        self.words = []
        self.utts = []

        self.recording = False
        self.stream = None
        self.rec_chunks = []
        self.rec_started = 0.0

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._poll)
        threading.Thread(target=self._probe_gpu, daemon=True).start()

    def report_callback_exception(self, exc, val, tb):
        text = "".join(traceback.format_exception(exc, val, tb))
        log_error(text)
        messagebox.showerror(
            "Внутренняя ошибка",
            f"{exc.__name__}: {val}\n\nПодробности записаны в\n{os.path.join(CACHE_DIR, 'error.log')}")

    def _build_ui(self):
        pad = {"padx": 10, "pady": 4}
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)

        src = ttk.LabelFrame(self, text="Источник")
        src.grid(row=0, column=0, sticky="ew", **pad)
        src.columnconfigure(0, weight=1)

        self.path_var = tk.StringVar(value="Файл не выбран")
        ttk.Entry(src, textvariable=self.path_var, state="readonly").grid(
            row=0, column=0, sticky="ew", padx=6, pady=6)
        self.btn_browse = ttk.Button(src, text="Выбрать файл…", command=self.browse)
        self.btn_browse.grid(row=0, column=1, padx=3, pady=6)

        self.btn_rec = ttk.Button(src, text="● Запись с микрофона", command=self.toggle_record)
        self.btn_rec.grid(row=0, column=2, padx=(3, 6), pady=6)
        if sd is None or np is None:
            self.btn_rec.state(["disabled"])

        opt = ttk.LabelFrame(self, text="Настройки")
        opt.grid(row=1, column=0, sticky="ew", **pad)
        opt.columnconfigure(7, weight=1)

        def combo(row, col, label, var, values, width):
            ttk.Label(opt, text=label).grid(row=row, column=col, padx=(10, 2), pady=3, sticky="e")
            cb = ttk.Combobox(opt, textvariable=var, values=values, width=width, state="readonly")
            cb.grid(row=row, column=col + 1, padx=2, sticky="w")
            return cb

        self.model_var = tk.StringVar(value="turbo")
        combo(0, 0, "Модель:", self.model_var, MODELS, 10)
        self.lang_var = tk.StringVar(value="Русский")
        combo(0, 2, "Язык:", self.lang_var, list(LANGUAGES), 16)
        self.ts_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(opt, text="Таймкоды", variable=self.ts_var,
                        command=self._render).grid(row=0, column=4, padx=(12, 6))

        self.device_var = tk.StringVar(value=next(iter(DEVICES)))
        combo(1, 0, "Устройство:", self.device_var, list(DEVICES), 10)
        self.gpu_var = tk.StringVar(value="Проверяю видеокарту…")
        self.gpu_label = ttk.Label(opt, textvariable=self.gpu_var)
        self.gpu_label.grid(row=1, column=2, columnspan=2, padx=(12, 2), sticky="w")
        ttk.Button(opt, text="Как включить GPU?", command=self.show_gpu_help).grid(
            row=1, column=4, padx=(12, 6))

        self.engine_var = tk.StringVar(value=next(iter(ENGINES)))
        combo(2, 0, "Движок:", self.engine_var, list(ENGINES), 10)
        self.quality_var = tk.StringVar(value=next(iter(QUALITY)))
        combo(2, 2, "Качество:", self.quality_var, list(QUALITY), 16)
        self.para_var = tk.StringVar(value="Средние")
        para = combo(2, 4, "Абзацы:", self.para_var, list(PARAGRAPHS), 12)
        para.bind("<<ComboboxSelected>>", lambda _e: self._rebuild())

        ttk.Label(opt, text="Подсказка:").grid(row=3, column=0, padx=(10, 2), pady=3, sticky="e")
        self.prompt_var = tk.StringVar()
        ttk.Entry(opt, textvariable=self.prompt_var).grid(
            row=3, column=1, columnspan=6, padx=(2, 6), sticky="ew")
        ttk.Label(opt, text="(необязательно: имена, термины, названия — Whisper станет их узнавать)",
                  foreground="#666").grid(row=4, column=1, columnspan=6, padx=2, sticky="w")

        ttk.Label(opt, text=MODEL_HINTS, foreground="#666", wraplength=880,
                  justify="left").grid(row=5, column=0, columnspan=7, sticky="w",
                                       padx=10, pady=(2, 6))

        run = ttk.Frame(self)
        run.grid(row=2, column=0, sticky="ew", **pad)
        run.columnconfigure(2, weight=1)

        self.btn_start = ttk.Button(run, text="▶ Распознать", command=self.start)
        self.btn_start.grid(row=0, column=0, padx=(0, 6))
        self.btn_stop = ttk.Button(run, text="■ Стоп", command=self.stop, state="disabled")
        self.btn_stop.grid(row=0, column=1, padx=(0, 10))

        self.progress = ttk.Progressbar(run, mode="determinate", maximum=100)
        self.progress.grid(row=0, column=2, sticky="ew")

        self.status_var = tk.StringVar(value="Готово к работе")
        ttk.Label(run, textvariable=self.status_var, width=56, anchor="e").grid(
            row=0, column=3, padx=(10, 0))

        res = ttk.LabelFrame(self, text="Результат")
        res.grid(row=3, column=0, sticky="nsew", **pad)
        res.columnconfigure(0, weight=1)
        res.rowconfigure(0, weight=1)

        self.text = tk.Text(res, wrap="word", undo=True, font=("TkDefaultFont", 11), spacing3=3)
        scroll = ttk.Scrollbar(res, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        self.text.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=6)
        scroll.grid(row=0, column=1, sticky="ns", pady=6, padx=(0, 6))

        bottom = ttk.Frame(self)
        bottom.grid(row=4, column=0, sticky="ew", **pad)
        ttk.Button(bottom, text="Копировать", command=self.copy).pack(side="left")
        ttk.Button(bottom, text="Сохранить TXT…", command=self.save_txt).pack(side="left", padx=6)
        ttk.Button(bottom, text="Сохранить SRT…", command=self.save_srt).pack(side="left")
        ttk.Button(bottom, text="Очистить", command=self.clear).pack(side="right")

    def _probe_gpu(self):
        try:
            import torch
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                text = f"✔ {props.name}, {props.total_memory / 2**30:.0f} ГБ"
                ok = True
            elif getattr(torch.version, "cuda", None):
                text = "✖ CUDA недоступна — обновите драйвер NVIDIA"
                ok = False
            else:
                text = "✖ PyTorch без CUDA — работает процессор"
                ok = False
        except ImportError:
            text, ok = "PyTorch не установлен", False
        except Exception as e:
            text, ok = f"Не удалось проверить: {type(e).__name__}", False
        self.q.put(("gpu", ok, text))

    def show_gpu_help(self):
        messagebox.showinfo("Как включить видеокарту", GPU_HELP)

    def browse(self):
        path = filedialog.askopenfilename(title="Выберите аудио или видео", filetypes=MEDIA_TYPES)
        if path:
            self.source = ("file", path)
            self.path_var.set(path)

    def toggle_record(self):
        if self.recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self):
        if self.worker and self.worker.is_alive():
            return
        self.rec_chunks = []

        def callback(indata, frames, t_info, status):
            self.rec_chunks.append(indata[:, 0].copy())

        try:
            self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                                         dtype="float32", callback=callback)
            self.stream.start()
        except Exception as e:
            self.stream = None
            messagebox.showerror("Микрофон", f"Не удалось начать запись:\n{e}")
            return

        self.recording = True
        self.rec_started = time.time()
        self.btn_rec.configure(text="■ Остановить запись")
        self.btn_start.state(["disabled"])
        self.btn_browse.state(["disabled"])
        self._tick_record()

    def _tick_record(self):
        if self.recording:
            self.status_var.set(f"● Идёт запись {fmt_short(time.time() - self.rec_started)}")
            self.after(500, self._tick_record)

    def _stop_recording(self):
        self.recording = False
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass
        self.stream = None
        self.btn_rec.configure(text="● Запись с микрофона")
        self.btn_start.state(["!disabled"])
        self.btn_browse.state(["!disabled"])

        if not self.rec_chunks:
            self.status_var.set("Запись пуста")
            return
        audio = np.concatenate(self.rec_chunks)
        self.rec_chunks = []
        if len(audio) < SAMPLE_RATE // 2:
            self.status_var.set("Запись слишком короткая")
            return
        self.source = ("mic", audio)
        self.path_var.set(f"Запись с микрофона ({fmt_short(len(audio) / SAMPLE_RATE)})")
        self.start()

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        if self.source is None:
            messagebox.showinfo("Whisper", "Сначала выберите файл или запишите звук.")
            return
        if importlib.util.find_spec("whisper") is None:
            messagebox.showerror(
                "Whisper не установлен",
                "Выполните в терминале:\n\npip install -U openai-whisper")
            return

        self.cancel.clear()
        self.raw, self.seg_list, self.words, self.utts = [], [], [], []
        self.text.delete("1.0", "end")
        self._set_busy(True)
        self.progress.configure(mode="indeterminate")
        self.progress.start(12)

        opts = {
            "model": self.model_var.get(),
            "language": LANGUAGES[self.lang_var.get()],
            "device": DEVICES[self.device_var.get()],
            "engine": ENGINES[self.engine_var.get()],
            "beam": QUALITY[self.quality_var.get()],
            "prompt": self.prompt_var.get().strip(),
        }
        self.worker = threading.Thread(
            target=self._worker, args=(self.source[0], self.source[1], opts), daemon=True)
        self.worker.start()

    def stop(self):
        if self.worker and self.worker.is_alive():
            self.cancel.set()
            self.btn_stop.state(["disabled"])
            self.status_var.set("Останавливаю… (дождитесь конца текущего фрагмента)")

    def _worker(self, kind, source, opts):
        q = self.q

        def emit(*a):
            q.put(a)

        try:
            q.put(("status", "Загрузка Whisper и PyTorch…"))
            import torch
            import whisper

            model_name = opts["model"]
            if model_name not in whisper.available_models():
                raise UserError(
                    f"Модель «{model_name}» не поддерживается этой версией whisper.\n"
                    "Обновите: pip install -U openai-whisper")

            cuda_ok = torch.cuda.is_available()
            if opts["device"] == "cuda" and not cuda_ok:
                raise UserError("Выбрана видеокарта, но CUDA недоступна.\n\n" + GPU_HELP)
            device = "cuda" if (opts["device"] != "cpu" and cuda_ok) else "cpu"
            device_name = "видеокарта" if device == "cuda" else "процессор"

            key = (model_name, device)
            if self.model_key != key:
                self.model = None
                self.model_key = None
                gc.collect()
                if cuda_ok:
                    torch.cuda.empty_cache()
                q.put(("status", f"Загрузка модели «{model_name}» ({device_name})…"))
                self.model = whisper.load_model(model_name, device=device)
                if device == "cuda" and not to_half_safe(self.model, torch, whisper):
                    self.model = None
                    gc.collect()
                    torch.cuda.empty_cache()
                    self.model = whisper.load_model(model_name, device=device)
                self.model_key = key
            model = self.model
            if self.cancel.is_set():
                raise Cancelled()

            if kind == "file":
                if not os.path.isfile(source):
                    raise UserError(f"Файл не найден:\n{source}")
                q.put(("status", "Чтение аудио через ffmpeg…"))
                audio = load_audio_ffmpeg(source)
            else:
                audio = source
            duration = max(len(audio) / SAMPLE_RATE, 0.001)
            if self.cancel.is_set():
                raise Cancelled()

            warns = []
            q.put(("determinate", None))
            q.put(("status", f"Распознавание ({device_name})…"))
            started = time.time()

            segments = None
            if opts["engine"] == "batch":
                try:
                    segments = transcribe_batched(
                        model, whisper, torch, audio, opts["language"],
                        opts["prompt"], opts["beam"], device, self.cancel, emit, duration)
                except (Cancelled, UserError):
                    raise
                except Exception as e:
                    if is_oom(e):
                        raise
                    log_error("Пакетный режим:\n" + traceback.format_exc())
                    warns.append(f"Пакетный режим не сработал ({type(e).__name__}: {e}), "
                                 "текст распознан классическим способом.")
                    q.put(("reset", None))
                    q.put(("status", "Пакетный режим не сработал — распознаю классическим…"))
            if segments is None:
                segments = transcribe_classic(
                    model, audio, opts["language"], opts["prompt"],
                    opts["beam"], device, self.cancel, emit, duration)
            if device == "cuda":
                torch.cuda.empty_cache()

            segments = clean_segments(segments, duration)
            q.put(("done", segments, time.time() - started, "\n\n".join(warns)))

        except Cancelled:
            q.put(("cancelled",))
        except UserError as e:
            q.put(("error", str(e)))
        except Exception as e:
            tb = traceback.format_exc()
            log_error(tb)
            msg = f"{type(e).__name__}: {e}"
            low = msg.lower()
            msg += "\n\nГде произошло:\n" + "".join(tb.splitlines(True)[-8:])
            if "ffmpeg" in low:
                msg += "\n\nУстановите ffmpeg и добавьте его в PATH."
            if is_oom(e):
                self.model = None
                self.model_key = None
                gc.collect()
                if "cuda" in low:
                    msg = (
                        "Не хватает памяти видеокарты.\n\n"
                        "Выберите модель поменьше (turbo или small), закройте программы, "
                        "использующие видеокарту, или выберите устройство «Процессор».\n\n"
                        "Техническая причина:\n" + msg)
                else:
                    msg = (
                        "Не хватает памяти.\n\n"
                        "Что сделать:\n"
                        "• выберите модель поменьше: base или small;\n"
                        "• закройте браузер и другие тяжёлые программы;\n"
                        "• увеличьте файл подкачки Windows;\n"
                        "• убедитесь, что Python 64-битный.\n\n"
                        "Техническая причина:\n" + msg)
            q.put(("error", msg))

    def _poll(self):
        try:
            while True:
                self._handle(self.q.get_nowait())
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _handle(self, msg):
        kind = msg[0]

        if kind == "status":
            self.status_var.set(msg[1])

        elif kind == "gpu":
            self.gpu_var.set(msg[2])
            self.gpu_label.configure(foreground="#0a7d2c" if msg[1] else "#b00020")

        elif kind == "determinate":
            self.progress.stop()
            self.progress.configure(mode="determinate", value=0)

        elif kind == "reset":
            self.raw = []
            self.text.delete("1.0", "end")
            self.progress.configure(value=0)

        elif kind == "seg":
            _, start, end, text, duration = msg
            self.raw.append({"start": start, "end": end, "text": text})
            line = f"[{fmt_short(start)}] {text}" if self.ts_var.get() else text
            self.text.insert("end", line + "\n")
            self.text.see("end")
            self._progress_asr(end, duration)

        elif kind == "prog":
            self._progress_asr(msg[1], msg[2])

        elif kind == "done":
            _, segments, elapsed, warn = msg
            self.seg_list = [(s["start"], s["end"], s["text"].strip()) for s in segments]
            self.words = extract_words(segments)
            self._rebuild()
            if not self.words:
                self.text.delete("1.0", "end")
                self.text.insert("1.0", "(речь не найдена)\n")
            self._finish(f"Готово за {elapsed:.0f} с", 100)
            if warn:
                messagebox.showwarning("Внимание", warn)

        elif kind == "cancelled":
            if self.raw:
                self.seg_list = [(s["start"], s["end"], s["text"]) for s in self.raw]
                self.words = extract_words(self.raw)
                self._rebuild()
            self._finish("Остановлено (частичный результат сохранён)")

        elif kind == "error":
            self._finish("Ошибка")
            messagebox.showerror("Ошибка", msg[1])

    def _progress_asr(self, pos, duration):
        percent = min(100.0, pos / duration * 100)
        self.progress.configure(value=percent)
        self.status_var.set(f"Распознано {fmt_short(pos)} из {fmt_short(duration)} ({percent:.0f}%)")

    def _finish(self, status, progress=None):
        self.progress.stop()
        self.progress.configure(mode="determinate", value=progress or self.progress["value"])
        self.status_var.set(status)
        self._set_busy(False)

    def _set_busy(self, busy):
        self.btn_start.state(["disabled"] if busy else ["!disabled"])
        self.btn_stop.state(["!disabled"] if busy else ["disabled"])
        self.btn_browse.state(["disabled"] if busy else ["!disabled"])
        if sd is not None and np is not None:
            self.btn_rec.state(["disabled"] if busy else ["!disabled"])

    def _rebuild(self):
        if not self.words:
            self.utts = []
            return
        min_w, max_w, pause = PARAGRAPHS[self.para_var.get()]
        self.utts = group_words(self.words, min_w, max_w, pause)
        self._render()

    def _render(self):
        if not self.utts:
            return
        ts = self.ts_var.get()
        blocks = [(f"[{fmt_short(u['start'])}] " if ts else "") + u["text"] for u in self.utts]
        self.text.delete("1.0", "end")
        self.text.insert("1.0", "\n\n".join(blocks) + "\n")

    def _current_text(self):
        return self.text.get("1.0", "end").strip()

    def copy(self):
        text = self._current_text()
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)
            self.status_var.set("Скопировано в буфер обмена")

    def clear(self):
        if self.worker and self.worker.is_alive():
            return
        self.raw, self.seg_list, self.words, self.utts = [], [], [], []
        self.text.delete("1.0", "end")
        self.progress.configure(value=0)
        self.status_var.set("Готово к работе")

    def _default_name(self):
        if self.source and self.source[0] == "file":
            return os.path.splitext(os.path.basename(self.source[1]))[0]
        return "recording"

    def save_txt(self):
        text = self._current_text()
        if not text:
            messagebox.showinfo("Сохранение", "Нет текста для сохранения.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".txt", initialfile=self._default_name() + ".txt",
            filetypes=[("Текст", "*.txt")])
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text + "\n")
            self.status_var.set(f"Сохранено: {os.path.basename(path)}")

    def save_srt(self):
        cues = [(s, e, t) for s, e, t in self.seg_list if t]
        if not cues:
            messagebox.showinfo("Сохранение", "Нет сегментов для субтитров.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".srt", initialfile=self._default_name() + ".srt",
            filetypes=[("Субтитры SRT", "*.srt")])
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            for i, (start, end, text) in enumerate(cues, 1):
                f.write(f"{i}\n{fmt_srt(start)} --> {fmt_srt(end)}\n{text}\n\n")
        self.status_var.set(f"Сохранено: {os.path.basename(path)}")

    def _on_close(self):
        self.cancel.set()
        if self.recording:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
