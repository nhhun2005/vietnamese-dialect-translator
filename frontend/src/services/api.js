export class ApiError extends Error {
  constructor(status, detail) {
    super(detail?.message || 'Không xử lý được yêu cầu. Vui lòng thử lại.')
    this.code = detail?.code
    this.status = status
  }
}

async function request(path, options) {
  const response = await fetch(path, options)
  const data = await response.json().catch(() => null)
  if (!response.ok || data === null) {
    throw new ApiError(response.status, data?.detail)
  }
  return data
}

export function getDialects(signal) {
  return request('/api/dialects', { signal })
}

export function analyzeAudio(audio, target, signal) {
  const form = new FormData()
  form.append('audio', audio, 'audio')
  form.append('target_dialect', target)
  return request('/api/analyze', { method: 'POST', body: form, signal })
}

export function translateTranscript(result, target, signal) {
  return request('/api/translate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text: result.transcript,
      source_dialect: result.detected_dialect,
      target_dialect: target,
    }),
    signal,
  })
}
