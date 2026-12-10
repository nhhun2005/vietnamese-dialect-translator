import { FolderOpen, LoaderCircle, Mic, Square } from 'lucide-react'
import { useRef } from 'react'

function formatTime(seconds) {
  return [Math.floor(seconds / 60), seconds % 60].map((unit) => String(unit).padStart(2, '0')).join(':')
}

export function AudioRecorder({ detectedName, recorder, ready, onStart, onFile }) {
  const fileInput = useRef(null)
  const { canvasRef, phase, seconds, message, stop } = recorder
  const recording = phase === 'recording'
  const busy = phase === 'processing' || phase === 'requesting'
  const action = recording ? 'Dừng ghi âm' : 'Ghi âm'
  const progress = phase === 'processing' ? 'Đang phân tích âm thanh…' : 'Đang mở micrô…'

  return (
    <>
      <div className="detection" role="status">
        {detectedName ? <>Đã nhận diện: <strong>{detectedName}</strong></> : 'Chưa nhận diện'}
      </div>
      <div className="recording">
        <canvas className="waveform" ref={canvasRef} width="302" height="52" hidden={!recording} aria-hidden="true" />
        <div className="recording-status">
          {recording && (
            <div className="recording-timer">
              <span className="recording-dot" aria-hidden="true" />
              <span role="status">Đang ghi âm…</span>
              <time aria-label="Thời gian ghi âm">{formatTime(seconds)}</time>
            </div>
          )}
          {busy && <span role="status">{progress}</span>}
        </div>
        <div className="audio-actions">
          <button
            className="record-button"
            type="button"
            onClick={recording ? stop : onStart}
            aria-label={busy ? progress : action}
            disabled={busy || !ready}
          >
            {busy ? <LoaderCircle className="spinner" aria-hidden="true" /> : recording
              ? <Square fill="currentColor" aria-hidden="true" /> : <Mic aria-hidden="true" />}
          </button>
          <button
            className="file-button"
            type="button"
            onClick={() => fileInput.current?.click()}
            disabled={!ready || busy || recording}
          >
            <FolderOpen aria-hidden="true" />
            Chọn tệp audio
          </button>
          <input
            ref={fileInput}
            type="file"
            accept=".wav,.mp3,.m4a,.mp4,.flac,.ogg,.opus,.webm"
            aria-label="Tệp audio"
            disabled={!ready || busy || recording}
            hidden
            onChange={(event) => {
              const file = event.currentTarget.files[0]
              event.currentTarget.value = ''
              if (file) onFile(file)
            }}
          />
        </div>
        <div className="recording-caption">{recording ? action : 'Âm thanh từ 5 đến 120 giây'}</div>
        {message && <p className="feedback error" role="alert">{message}</p>}
      </div>
    </>
  )
}
