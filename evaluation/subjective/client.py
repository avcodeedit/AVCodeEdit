"""Gemini-native streaming transport. Credentials are read from the environment."""
from __future__ import annotations
import base64
import json
import os
from pathlib import Path
import shlex
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen
from evaluation.common.io import write


def load_env(path):
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.removeprefix('export ').strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        if key.strip() not in os.environ:
            parsed = shlex.split(value)
            os.environ[key.strip()] = parsed[0] if parsed else ''


def configuration(model=None):
    return dict(model=model or os.environ.get('JUDGE_MODEL'), fps=2.0, temperature=0,
        max_output_tokens=int(os.environ.get('JUDGE_MAX_OUTPUT_TOKENS', '24000')),
        thinking_level=os.environ.get('JUDGE_THINKING_LEVEL', 'medium'),
        base_url=os.environ.get('GEMINI_API_BASE', 'https://generativelanguage.googleapis.com/v1beta').rstrip('/'))


def usage_fields(metadata):
    def integer(key):
        value = metadata.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
    answer, thinking = integer('candidatesTokenCount'), integer('thoughtsTokenCount')
    total, prompt = integer('totalTokenCount'), integer('promptTokenCount')
    output = answer + thinking if answer is not None and thinking is not None else None
    if output is None and total is not None and prompt is not None and total >= prompt:
        output = total - prompt
    return dict(input_tokens=integer('promptTokenCount'), cached_input_tokens=integer('cachedContentTokenCount'),
        answer_tokens=answer, thinking_tokens=thinking, output_tokens=output,
        total_tokens=total, thinking_included_in_output=True)


def payload(prompt, videos, config):
    parts = [{'text': prompt}]
    for label, path in videos:
        parts.extend([{'text': label}, {'inlineData': {'mimeType': 'video/mp4',
            'data': base64.b64encode(Path(path).read_bytes()).decode('ascii')},
            'videoMetadata': {'fps': config['fps']}}])
    generation = dict(responseMimeType='application/json', temperature=config['temperature'],
                      maxOutputTokens=config['max_output_tokens'])
    if config.get('thinking_level'):
        generation['thinkingConfig'] = {'thinkingLevel': config['thinking_level']}
    return {'contents': [{'role': 'user', 'parts': parts}], 'generationConfig': generation}


def request(prompt, videos, config, directory):
    key = os.environ.get('GEMINI_API_KEY')
    if not key or not config.get('model'):
        raise ValueError('Set GEMINI_API_KEY and JUDGE_MODEL before --execute')
    base = config['base_url']
    parsed = urlparse(base)
    if parsed.scheme != 'https' or parsed.username or parsed.password or parsed.query:
        raise ValueError('GEMINI_API_BASE must be an HTTPS API root without embedded credentials')
    if not base.endswith('/v1beta'):
        base += '/v1beta'
    url = base + '/models/' + quote(config['model'], safe='.-_') + ':streamGenerateContent?alt=sse'
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write(directory / 'request.json', dict(model=config['model'], generation_config={
        k: v for k, v in config.items() if k not in ('base_url', 'model')},
        prompt=prompt, video_files=[{'label': label, 'file': str(path)} for label, path in videos]))
    body = json.dumps(payload(prompt, videos, config)).encode()
    req = Request(url, data=body, headers={'Content-Type': 'application/json', 'x-goog-api-key': key})
    text, finish, usage, events, warnings = [], None, {}, [], []

    def accept(event):
        nonlocal finish
        events.append(event)
        for name, value in event.get('usageMetadata', {}).items():
            if isinstance(value, int) and not isinstance(value, bool):
                usage[name] = max(usage.get(name, 0), value)
        for candidate in event.get('candidates', []):
            if candidate.get('index', 0) != 0:
                continue
            for part in candidate.get('content', {}).get('parts', []):
                if 'text' in part and not part.get('thought', False):
                    text.append(part['text'])
            if candidate.get('finishReason'):
                finish = candidate['finishReason']

    malformed = False
    # Drain the HTTP body after STOP, including trailing usage metadata.
    try:
        with urlopen(req, timeout=600) as response:
            if 'event-stream' in response.headers.get('Content-Type', ''):
                data = []
                def flush():
                    nonlocal malformed
                    if not data:
                        return
                    raw = '\n'.join(data)
                    data.clear()
                    if raw.strip() == '[DONE]':
                        return
                    try:
                        accept(json.loads(raw))
                    except json.JSONDecodeError:
                        if finish == 'STOP':
                            warnings.append('Malformed trailer after a completed response')
                        else:
                            malformed = True
                            warnings.append('Malformed JSON before response completion')
                for raw_line in response:
                    line = raw_line.decode('utf-8').rstrip('\r\n')
                    if not line:
                        flush()
                    elif line.startswith('data:'):
                        data.append(line[5:].lstrip())
                flush()
            else:
                accept(json.loads(response.read().decode('utf-8')))
    finally:
        answer = ''.join(text)
        (directory / 'answer.txt').write_text(answer, encoding='utf-8')
        write(directory / 'raw_response.json', events)
        write(directory / 'usage.json', dict(raw=usage, normalized=usage_fields(usage), warnings=warnings))
    normalized = usage_fields(usage)
    if malformed:
        raise ValueError('Malformed JSON in response stream')
    if finish != 'STOP':
        raise ValueError('Response did not finish normally: ' + str(finish))
    return answer, normalized, warnings
