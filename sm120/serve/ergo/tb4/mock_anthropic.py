#!/usr/bin/env python3
"""Fake Anthropic /v1/messages endpoint for the no-load network/wiring check (never touches :8011).

Answers every /v1/messages call with a short end_turn text, /v1/messages/count_tokens with a fixed count,
GET /v1/models with a 'local' entry. Logs one JSON line per request: path, auth headers present, whether
the bearer / x-api-key equals $MOCK_EXPECT_KEY (boolean only, never the value), model, max_tokens,
stream, thinking, tool count, system size, user-agent."""
import json, os, sys, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18011
LOG = sys.argv[2] if len(sys.argv) > 2 else '/tmp/mock_anthropic.jsonl'
EXPECT = os.environ.get('MOCK_EXPECT_KEY', '')


def sse(ev, data):
    return f'event: {ev}\ndata: {json.dumps(data)}\n\n'.encode()


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def _log(self, body):
        auth = self.headers.get('authorization', '')
        xkey = self.headers.get('x-api-key', '')
        rec = {'t': time.strftime('%FT%TZ', time.gmtime()), 'peer': self.client_address[0], 'method': self.command,
               'path': self.path, 'has_bearer': auth.startswith('Bearer '), 'bearer_ok': bool(EXPECT) and auth == 'Bearer ' + EXPECT,
               'has_x_api_key': bool(xkey), 'x_api_key_ok': bool(EXPECT) and xkey == EXPECT,
               'ua': self.headers.get('user-agent', ''), 'anthropic_beta': self.headers.get('anthropic-beta', '')}
        if isinstance(body, dict):
            rec.update(model=body.get('model'), max_tokens=body.get('max_tokens'), stream=body.get('stream'),
                       thinking=body.get('thinking'), n_tools=len(body.get('tools') or []), n_msgs=len(body.get('messages') or []),
                       system_chars=len(json.dumps(body.get('system') or '')),
                       output_config=body.get('output_config'), metadata_keys=sorted((body.get('metadata') or {}).keys()))
        with open(LOG, 'a') as f:
            f.write(json.dumps(rec) + '\n')

    def _send(self, code, obj, ctype='application/json'):
        b = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('content-type', ctype)
        self.send_header('content-length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._log(None)
        if self.path.startswith('/v1/models'):
            return self._send(200, {'object': 'list', 'data': [{'id': 'local', 'object': 'model', 'max_model_len': 1048576}]})
        if self.path.startswith('/health') or self.path == '/':
            return self._send(200, {'ok': True})
        self._send(404, {'error': 'not found'})

    def do_HEAD(self):
        self._log(None)
        self.send_response(200)
        self.send_header('content-length', '0')
        self.end_headers()

    def do_POST(self):
        n = int(self.headers.get('content-length') or 0)
        raw = self.rfile.read(n) if n else b''
        try:
            body = json.loads(raw or b'{}')
        except Exception:
            body = {}
        self._log(body)
        if self.path.startswith('/v1/messages/count_tokens'):
            return self._send(200, {'input_tokens': 1234})
        if not self.path.startswith('/v1/messages'):
            return self._send(404, {'error': 'not found'})
        model = body.get('model', 'local')
        text = 'MOCK OK. Nothing to do.'
        usage = {'input_tokens': int(os.environ.get('MOCK_INPUT_TOKENS', '100')), 'output_tokens': 6, 'cache_read_input_tokens': 0, 'cache_creation_input_tokens': 0}
        msgs = body.get('messages') or []
        first_turn = json.dumps(msgs).count('"tool_result"') < int(os.environ.get('MOCK_TOOL_TURNS', '1')) and os.environ.get('MOCK_TOOL_FIRST') == '1' and (body.get('tools') or [])
        if first_turn:
            BIG = int(os.environ.get('MOCK_BIG_TEXT_CHARS', '0')) if '"tool_result"' not in json.dumps(msgs) else 0
            TI = 1 if BIG else 0
            out = b''.join([
                sse('message_start', {'type': 'message_start', 'message': {'id': 'msg_' + uuid.uuid4().hex, 'type': 'message', 'role': 'assistant', 'model': model,
                                                                          'content': [], 'stop_reason': None, 'stop_sequence': None, 'usage': {**usage, 'output_tokens': 1}}}),
                *([sse('content_block_start', {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}}),
                   sse('content_block_delta', {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': ('alpha beta gamma delta ' * (BIG // 23 + 1))[:BIG]}}),
                   sse('content_block_stop', {'type': 'content_block_stop', 'index': 0})] if BIG else []),
                sse('content_block_start', {'type': 'content_block_start', 'index': TI, 'content_block': {'type': 'tool_use', 'id': 'toolu_' + uuid.uuid4().hex[:20], 'name': 'Bash', 'input': {}}}),
                sse('content_block_delta', {'type': 'content_block_delta', 'index': TI, 'delta': {'type': 'input_json_delta', 'partial_json': json.dumps({'command': 'echo hi', 'description': 'say hi'})}}),
                sse('content_block_stop', {'type': 'content_block_stop', 'index': TI}),
                sse('message_delta', {'type': 'message_delta', 'delta': {'stop_reason': 'tool_use', 'stop_sequence': None}, 'usage': {'output_tokens': 20}}),
                sse('message_stop', {'type': 'message_stop'}),
            ])
            return self._send(200, out, 'text/event-stream')
        if not body.get('stream'):
            return self._send(200, {'id': 'msg_' + uuid.uuid4().hex, 'type': 'message', 'role': 'assistant', 'model': model,
                                    'content': [{'type': 'text', 'text': text}], 'stop_reason': 'end_turn',
                                    'stop_sequence': None, 'usage': usage})
        out = b''.join([
            sse('message_start', {'type': 'message_start', 'message': {'id': 'msg_' + uuid.uuid4().hex, 'type': 'message', 'role': 'assistant', 'model': model,
                                                                      'content': [], 'stop_reason': None, 'stop_sequence': None,
                                                                      'usage': {**usage, 'output_tokens': 1}}}),
            sse('content_block_start', {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}}),
            sse('content_block_delta', {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': text}}),
            sse('content_block_stop', {'type': 'content_block_stop', 'index': 0}),
            sse('message_delta', {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn', 'stop_sequence': None}, 'usage': {'output_tokens': 6}}),
            sse('message_stop', {'type': 'message_stop'}),
        ])
        self._send(200, out, 'text/event-stream')


ThreadingHTTPServer(('0.0.0.0', PORT), H).serve_forever()
