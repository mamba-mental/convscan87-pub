#!/usr/bin/env python3
# Slow/robust variant: single object range, long OCR timeout, smaller resize, psm 6 then 3.
import os, sys, io, re, json, time, base64, subprocess, tempfile, threading
os.environ.setdefault('OMP_THREAD_LIMIT', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
KIND = os.environ.get('KIND', 'img')
MAN = os.environ.get('MANIFEST', 'manifests/img_sorted.txt')
START = int(os.environ.get('START', '0'))
END = int(os.environ.get('END', '1'))
OUT = os.environ.get('OUTDIR', 'out')
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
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


TD = tempfile.mkdtemp(prefix='cs')


def ocr(path_png, timeout, psm):
    pr = subprocess.run(['tesseract', path_png, 'stdout', '-l', 'eng', '--psm', psm],
                        capture_output=True, timeout=timeout)
    return pr.stdout.decode('utf-8', 'ignore')


def img_text(b):
    from PIL import Image, ImageOps
    try:
        import pillow_heif; pillow_heif.register_heif_opener()
    except Exception:
        pass
    im = Image.open(io.BytesIO(b)); im = ImageOps.exif_transpose(im)
    if im.mode not in ('RGB', 'L'): im = im.convert('RGB')
    texts = []
    for maxdim, psm, to in ((1400, '6', 180), (1000, '3', 180)):
        im2 = im.copy(); w, h = im2.size; mx = max(w, h)
        if mx > maxdim:
            r = float(maxdim)/mx; im2 = im2.resize((max(1, int(w*r)), max(1, int(h*r))))
        p = os.path.join(TD, 's%s.png' % psm)
        im2.save(p)
        try:
            texts.append(ocr(p, to, psm)); counts['ocr_pages'] += 1
        except subprocess.TimeoutExpired:
            errors.append('timeout psm'+psm)
        except Exception as ex:
            errors.append('ocrerr:'+repr(ex)[:60])
    texts.append(b'\n'.join(PRINT_RE.findall(b)[:20000]).decode('utf-8', 'ignore'))
    return '\n'.join(texts)


lines = []
for line in open(MAN):
    line = line.rstrip('\n')
    if not line: continue
    p = line.split('\t'); lines.append((p[0], int(p[1]) if len(p) > 1 and p[1].isdigit() else 0))
lines = lines[START:END]
print('slow scan start', START, 'end', END, 'target', len(lines), flush=True)
import boto3
from botocore.config import Config
s3 = boto3.client('s3', region_name='us-west-2', config=Config(retries={'max_attempts': 4}, read_timeout=180))
for name, size in lines:
    try:
        b = s3.get_object(Bucket='agentx-resources', Key=name)['Body'].read()
        txt = img_text(b) if KIND.startswith('img') else ''
        ms = match(txt, name)
        counts['done'] += 1; counts['bytes'] += len(b); proc_f.write(name+'\n'); proc_f.flush()
        if ms:
            counts['hit_objs'] += 1
            hits_f.write(json.dumps({'object': name, 'size': size, 'hits': ms, 'text_head': txt[:3000]}, ensure_ascii=False)+'\n'); hits_f.flush()
    except Exception as ex:
        counts['errors'] += 1; errors.append(repr(ex)[:120]); proc_f.write(name+'\n'); proc_f.flush()
summary = {'kind': KIND, 'start': START, 'end': END, 'target': len(lines), 'counts': counts, 'errors': errors[:30], 'secs': round(time.time()-T0, 1)}
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), ensure_ascii=False, indent=1)
print(json.dumps(summary)[:2000], flush=True)
