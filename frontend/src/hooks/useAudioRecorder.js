import { useCallback, useEffect, useRef, useState } from 'react'

const MIME_TYPES = [
  'audio/webm;codecs=opus',
  'audio/mp4;codecs=mp4a.40.2',
  'audio/mp4',
  'audio/ogg;codecs=opus',
]
const MAX_RECORDING_MS = 120_000
const MAX_AUDIO_BYTES = 50 * 1024 * 1024
const rejectionCodes = new Set([
  'gate_rejected', 'insufficient_agreement', 'audio_too_short', 'audio_too_long',
  'audio_too_large', 'invalid_audio', 'unsupported_audio', 'decode_failed',
])

function releaseAudio(session) {
  clearTimeout(session.limit)
  cancelAnimationFrame(session.frame)
  session.stream?.getTracks().forEach((track) => track.stop())
  if (session.context && session.context.state !== 'closed') {
    void session.context.close().catch(() => {})
  }
}

function microphoneError(error) {
  if (error.name === 'NotAllowedError' || error.name === 'SecurityError') {
    return 'Quyền sử dụng micrô bị từ chối. Hãy cấp quyền rồi thử lại.'
  }
  if (error.name === 'NotFoundError' || error.name === 'NotReadableError') {
    return 'Không truy cập được micrô. Hãy kiểm tra thiết bị rồi thử lại.'
  }
  return 'Không thể bắt đầu ghi âm trên trình duyệt này.'
}

function showWaveform(session, canvas, updateSeconds) {
  const analyser = session.context.createAnalyser()
  analyser.fftSize = 512
  session.context.createMediaStreamSource(session.stream).connect(analyser)
  const samples = new Float32Array(analyser.fftSize)
  const amplitudes = Array(43).fill(0)
  let lastSample = 0
  let lastSecond = 0
  const pen = canvas?.getContext('2d')

  function draw(now) {
    const seconds = Math.floor((now - session.started) / 1000)
    if (seconds > lastSecond) {
      lastSecond = seconds
      updateSeconds(seconds)
    }
    if (pen && now - lastSample >= 38) {
      lastSample = now
      analyser.getFloatTimeDomainData(samples)
      const rms = Math.sqrt(samples.reduce((sum, sample) => sum + sample * sample, 0) / samples.length)
      amplitudes.shift()
      amplitudes.push(Math.min(1, rms * 5))
      pen.clearRect(0, 0, canvas.width, canvas.height)
      pen.lineCap = 'round'
      pen.lineWidth = 3
      amplitudes.forEach((amplitude, index) => {
        const x = 4 + index * 7
        const height = Math.max(1, amplitude * 22)
        pen.strokeStyle = 'rgba(23, 105, 240, ' + (0.22 + 0.78 * amplitude) + ')'
        pen.beginPath()
        pen.moveTo(x, 26 - height)
        pen.lineTo(x, 26 + height)
        pen.stroke()
      })
    }
    session.frame = requestAnimationFrame(draw)
  }

  session.frame = requestAnimationFrame(draw)
}

export function useAudioRecorder(onAudio) {
  const sessionRef = useRef(null)
  const canvasRef = useRef(null)
  const [phase, setPhase] = useState('idle')
  const [seconds, setSeconds] = useState(0)
  const [message, setMessage] = useState('')

  useEffect(() => () => {
    const session = sessionRef.current
    if (!session) return
    sessionRef.current = null
    session.abort.abort()
    releaseAudio(session)
  }, [])

  const stop = useCallback(() => {
    const session = sessionRef.current
    if (session?.recorder?.state !== 'recording') return
    setPhase('processing')
    clearTimeout(session.limit)
    cancelAnimationFrame(session.frame)
    session.recorder.stop()
  }, [])

  function fail(session, reason, kind = 'error') {
    if (sessionRef.current !== session) return
    sessionRef.current = null
    releaseAudio(session)
    setMessage(reason)
    setPhase(kind)
  }

  async function processAudio(session, audio) {
    if (!audio.size) {
      fail(session, 'Tệp âm thanh trống. Hãy thử lại.', 'rejected')
      return
    }
    if (audio.size > MAX_AUDIO_BYTES) {
      fail(session, 'Tệp âm thanh vượt quá 50 MiB.', 'rejected')
      return
    }
    setPhase('processing')
    try {
      await onAudio(audio, session.abort.signal)
      if (sessionRef.current === session) {
        sessionRef.current = null
        setPhase('success')
      }
    } catch (error) {
      const reason = error instanceof TypeError
        ? 'Không kết nối được máy chủ. Hãy thử lại.'
        : error.message
      fail(session, reason, rejectionCodes.has(error.code) ? 'rejected' : 'error')
    }
  }

  function submitFile(file) {
    if (sessionRef.current) return
    const session = { abort: new AbortController() }
    sessionRef.current = session
    setMessage('')
    setSeconds(0)
    void processAudio(session, file)
  }

  async function start() {
    if (sessionRef.current) return
    setSeconds(0)
    setMessage('')
    const AudioContext = window.AudioContext || window.webkitAudioContext
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder || !AudioContext) {
      setMessage('Ghi âm cần trình duyệt hỗ trợ và kết nối HTTPS hoặc localhost.')
      setPhase('error')
      return
    }

    const session = { abort: new AbortController(), chunks: [] }
    sessionRef.current = session
    setPhase('requesting')

    try {
      session.context = new AudioContext()
      void session.context.resume().catch(() => {})
      session.stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      if (sessionRef.current !== session) {
        releaseAudio(session)
        return
      }
      const mimeType = MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type))
      const recorder = new MediaRecorder(session.stream, mimeType ? { mimeType } : undefined)
      session.recorder = recorder

      recorder.ondataavailable = ({ data }) => {
        if (data.size && sessionRef.current === session) session.chunks.push(data)
      }
      recorder.onerror = () => fail(session, 'Không thể thu âm. Hãy kiểm tra micrô và thử lại.')
      for (const track of session.stream.getAudioTracks()) {
        track.addEventListener('ended', () => fail(session, 'Micrô đã ngắt kết nối. Hãy thử lại.'), { once: true })
      }
      recorder.onstop = () => {
        if (sessionRef.current !== session) return
        releaseAudio(session)
        const blob = new Blob(session.chunks, { type: recorder.mimeType || session.chunks[0]?.type })
        session.chunks.length = 0
        void processAudio(session, blob)
      }

      recorder.start(1000)
      session.started = performance.now()
      showWaveform(session, canvasRef.current, setSeconds)
      session.limit = setTimeout(stop, MAX_RECORDING_MS)
      setPhase('recording')
    } catch (error) {
      fail(session, microphoneError(error))
    }
  }

  return { canvasRef, phase, seconds, message, start, stop, submitFile }
}
