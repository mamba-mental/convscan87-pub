#!/usr/bin/env python3
# Fast S3 conversation (img + small pdf) credential scanner for GH Actions.
# env: KIND(img|pdf500), START, END (line range in manifest), THREADS, BUDGET_MIN, OUTDIR
# v3: OMP_THREAD_LIMIT=1 to stop tesseract CPU starvation; single OCR pass + cheap fallback;
#     empty/undecodable objects count as done; errors recorded in processed for resume dedupe.
import os, sys, io, re, json, time, base64, subprocess, tempfile, threading
os.environ.setdefault('OMP_THREAD_LIMIT', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
from concurrent.futures import ThreadPoolExecutor

KIND = os.environ.get('KIND', 'img')
MAN = os.environ.get('MANIFEST', 'manifests/img_sorted.txt')
START = int(os.environ.get('START', '0'))
END = int(os.environ.get('END', '60'))
THREADS = int(os.environ.get('THREADS', '4'))
BUDGET_MIN = float(os.environ.get('BUDGET_MIN', '100'))
OUT = os.environ.get('OUTDIR', 'out')
os.makedirs(OUT, exist_ok=True)
T0 = time.time(); DEADLINE = T0 + BUDGET_MIN * 60
lock = threading.Lock()
hits_f = open(os.path.join(OUT, 'hits.jsonl'), 'a')
proc_f = open(os.path.join(OUT, 'processed.txt'), 'a')
counts = {'done': 0, 'bytes': 0, 'errors': 0, 'hit_objs': 0, 'ocr_pages': 0, 'empty': 0}
errors = []

KEY_RE = re.compile(r'(sk-ant-[A-Za-z0-9_\-]{20,}|sk-proj-[A-Za-z0-9_\-]{20,}|sk-svcacct-[A-Za-z0-9_\-]{20,}|sk-admin-[A-Za-z0-9_\-]{20,}|sk-or-v1-[A-Za-z0-9_\-]{20,}|xai-[A-Za-z0-9_\-]{20,}|AIzaSy[A-Za-z0-9_\-]{30,}|gsk_[A-Za-z0-9_\-]{20,}|pplx-[A-Za-z0-9_\-]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|GOCSPX-[A-Za-z0-9_\-]{20,}|ya29\.[A-Za-z0-9_\-\.]{20,})')
ASSIGN_RE = re.compile(r'(?i)([A-Za-z0-9_\-]{0,40}(?:API_?KEY|APIKEY|ACCESS_?TOKEN|AUTH_?TOKEN|_TOKEN|_SECRET|BASE_?URL|ENDPOINT)[A-Za-z0-9_\-]{0,20})\s*[=:]\s*["\']?([^\s"\'<>,;]{12,300})')
BEARER_RE = re.compile(r'Authorization\s*[:=]\s*["\']?Bearer\s+([A-Za-z0-9_\-\.~+/=]{16,})')
SA_RE = re.compile(r'(type\s*["\']?\s*[:=]\s*["\']?service_account|private_key_id|BEGIN (?:RSA )?PRIVATE KEY|client_email|iam\.gserviceaccount\.com|aiplatform\.googleapis\.com)')
B64_RE = re.compile(r'(?<![A-Za-z0-9+/=])([A-Za-z0-9+/]{48,}={0,2})(?![A-Za-z0-9+/=])')
HEX_RE = re.compile(r'(?<![0-9a-fA-F])([0-9a-fA-F]{40,})(?![0-9a-fA-F])')
NOISE = re.compile(r'(?i)(example|placeholder|your[_\-]?key|xxxx|sample|test[_\-]?key|\.\.\.|\$\{|%s|%d|base64,|/images/|avatar)')
SUSP = re.compile(r'(?i)(api[_\-]?key|apikey|token|secret|sk-|sk_|AIza|xai-|gsk_|pplx|hf_|bearer|openai|anthropic|moonshot|deepseek|gemini|vertex|service_account|private_key|password|AccountKey)')
PRINT_RE = re.compile(rb'[\x20-\x7e]{12,}')


def match(text, name):
    out = []; t = text or ''
    def add(v, ctx): out.append((v[:400], name, ctx[:600].replace('\n', ' ')))
    for m in KEY_RE.finditer(t): add(m.group(1), t[max(0, m.start()-120):m.end()+120])
    for m in ASSIGN_RE.finditer(t):
        v = m.group(2)
        if len(v) >= 12 and not v.lower().startswith(('http', 'true', 'false', 'none', 'null', 'urn')):
            add(m.group(1)+'='+v, t[max(0, m.start()-100):m.end()+100])
    for m in BEARER_RE.finditer(t): add('Bearer:'+m.group(1), t[max(0, m.start()-100):m.end()+100])
    mm = SA_RE.search(t)
    if mm: add('SA_JSON_FEATURE', t[max(0, mm.start()-200):mm.start()+400])
    for rx, dec in ((B64_RE, lambda s: base64.b64decode(s+'='*(-len(s) % 4))), (HEX_RE, lambda s: bytes.fromhex(s))):
        for m in list(rx.finditer(t))[:40]:
            try: s2 = dec(m.group(1)).decode('utf-8', 'ignore')
            except Exception: continue
            m2 = KEY_RE.search(s2)
            if m2: add(m2.group(1)+' [decoded]', s2[max(0, m2.start()-80):m2.end()+80])
    return [o for o in out if not NOISE.search(o[0])]


TD = tempfile.mkdtemp(prefix='cf')
_heif = None


def _pil():
    global _heif
    from PIL import Image, ImageOps
    if _heif is None:
        try:
            import pillow_heif; pillow_heif.register_heif_opener(); _heif = True
        except Exception:
            _heif = False
    return Image, ImageOps


def ocr_bytes(b, maxdim, psm, timeout=25):
    Image, ImageOps = _pil()
    im = Image.open(io.BytesIO(b)); im = ImageOps.exif_transpose(im)
    if im.mode not in ('RGB', 'L'): im = im.convert('RGB')
    w, h = im.size; mx = max(w, h)
    if mx > maxdim:
        r = float(maxdim)/mx; im = im.resize((max(1, int(w*r)), max(1, int(h*r))))
    p = os.path.join(TD, 'x%d.png' % (threading.get_ident() % 991))
    im.save(p)
    pr = subprocess.run(['tesseract', p, 'stdout', '-l', 'eng', '--psm', psm],
                        capture_output=True, timeout=timeout)
    return pr.stdout.decode('utf-8', 'ignore')


def img_text(b):
    try:
        txt = ocr_bytes(b, 1600, '3', 25)
        with lock: counts['ocr_pages'] += 1
    except subprocess.TimeoutExpired:
        raise
    except Exception:
        # undecodable by PIL (corrupt / unsupported); cheap raw strings only
        return b'\n'.join(PRINT_RE.findall(b)).decode('utf-8', 'ignore')
    if len(txt.strip()) < 5:
        try:
            txt += '\n' + ocr_bytes(b, 1200, '6', 25)
            with lock: counts['ocr_pages'] += 1
        except Exception:
            pass
    # cheap raw printable strings always (catches embedded text in odd containers)
    return txt + '\n' + b'\n'.join(PRINT_RE.findall(b)[:20000]).decode('utf-8', 'ignore')


def pdf_text(b):
    import pymupdf
    doc = pymupdf.open(stream=b, filetype='pdf'); n = doc.page_count; parts = []
    for i in range(min(n, 60)):
        try: parts.append(doc[i].get_text())
        except Exception: pass
    txt = '\n'.join(parts)
    if len(txt.strip()) < 40 and n > 0:
        for i in range(min(n, 2)):
            try:
                pix = doc[i].get_pixmap(dpi=120); txt += '\n' + ocr_bytes(pix.tobytes('png'), 1700, '3', 40)
                with lock: counts['ocr_pages'] += 1
            except Exception as ex: errors.append('pdfocr:'+repr(ex)[:70])
    doc.close()
    return txt


def main():
    import boto3
    from botocore.config import Config
    lines = []
    for line in open(MAN):
        line = line.rstrip('\n')
        if not line: continue
        p = line.split('\t'); lines.append((p[0], int(p[1]) if len(p) > 1 and p[1].isdigit() else 0))
    lines = lines[START:END]
    print('kind', KIND, 'start', START, 'end', END, 'target', len(lines), 'threads', THREADS, flush=True)
    s3 = boto3.client('s3', region_name='us-west-2',
                      config=Config(retries={'max_attempts': 4}, max_pool_connections=32, read_timeout=120))

    def process(name, size):
        if time.time() > DEADLINE: return
        if size < 128:
            with lock:
                counts['done'] += 1; counts['empty'] += 1
                proc_f.write(name+'\n'); proc_f.flush()
            return
        try:
            b = s3.get_object(Bucket='agentx-resources', Key=name)['Body'].read()
            if len(b) < 128:
                with lock:
                    counts['done'] += 1; counts['empty'] += 1
                    proc_f.write(name+'\n'); proc_f.flush()
                return
            txt = img_text(b) if KIND.startswith('img') else pdf_text(b)
            ms = match(txt, name)
            with lock:
                counts['done'] += 1; counts['bytes'] += len(b); proc_f.write(name+'\n'); proc_f.flush()
                if ms:
                    counts['hit_objs'] += 1
                    hits_f.write(json.dumps({'object': name, 'size': size, 'hits': ms, 'text_head': txt[:3000]}, ensure_ascii=False)+'\n'); hits_f.flush()
        except Exception as ex:
            with lock:
                counts['errors'] += 1; errors.append(repr(ex)[:100]+' '+name[-40:])
                proc_f.write(name+'\n'); proc_f.flush()

    with ThreadPoolExecutor(max_workers=THREADS) as ex:
        fs = [ex.submit(process, n, s) for n, s in lines]
        for i, f in enumerate(fs):
            f.result()
            if (i+1) % 20 == 0: print('progress %d/%d %.0fs' % (i+1, len(lines), time.time()-T0), flush=True)
    summary = {'kind': KIND, 'start': START, 'end': END, 'target': len(lines), 'counts': counts, 'errors': errors[:30], 'secs': round(time.time()-T0, 1)}
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(summary)[:2000], flush=True)


main()
