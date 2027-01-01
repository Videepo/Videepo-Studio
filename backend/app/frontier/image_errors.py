"""Stable, prompt-free image diagnostics for the existing jobs.error_message field."""
import json
import re

import httpx

_REFUSAL = re.compile(
    r'safety[ _-](?:system|reje|filter|block|policy|violation|refus)|image_safety|'
    r'(?:blocked|rejected|refused).{0,60}safety|moderation.blocked|content.policy|content.filter|prohibited.content|'
    r'blocked.by.policy|policy.violation|image.recitation|blocklist|responsible.ai|rai.filtered',
    re.IGNORECASE,
)


class ImageEditError(RuntimeError):
    def __init__(self, kind: str, status: int | None = None):
        self.kind = kind
        action = 'Hold for operator review. Check existing takes; do not resubmit.'
        if kind in ('transient', 'rate_limited'):
            action = 'Check job and take IDs first. Only with approval: single flux2_dev with local_fallback=true.'
        super().__init__(json.dumps({
            'kind': kind, 'http_status': status, 'auto_retry': False, 'action': action,
        }))

    @classmethod
    def from_response(cls, response: httpx.Response, reason: str = ''):
        status = response.status_code
        try:
            body = response.json()
        except ValueError:
            body = {'error': response.text[:1024]}
        error = body.get('error', body) if isinstance(body, dict) else {}
        if isinstance(error, dict):
            error = ' '.join(str(error.get(k, '')) for k in ('code', 'type', 'status', 'message', 'detail'))
        if str(reason).upper() == 'SAFETY' or _REFUSAL.search(f'{reason} {error}'):
            return cls('safety_refusal', status)
        if status in (401, 403):
            return cls('access_denied', status)
        if status == 429:
            return cls('rate_limited', status)
        if status == 408 or 500 <= status < 600:
            return cls('transient', status)
        if 400 <= status < 500:
            return cls('invalid_request', status)
        return cls('no_output', status)

    @classmethod
    def from_exception(cls, exc: Exception):
        if isinstance(exc, httpx.HTTPStatusError):
            return cls.from_response(exc.response)
        if isinstance(exc, (httpx.TransportError, TimeoutError)):
            return cls('transient')
        if isinstance(exc, (AttributeError, KeyError, IndexError, TypeError, ValueError)):
            return cls('no_output')
        if _REFUSAL.search(str(exc)[:1024]):
            return cls('safety_refusal')
        return cls('provider_error')
