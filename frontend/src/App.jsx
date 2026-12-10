import { ChevronDown, Mic } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { AudioRecorder } from './components/AudioRecorder'
import { TranslationPanel } from './components/TranslationPanel'
import { useAudioRecorder } from './hooks/useAudioRecorder'
import { analyzeAudio, getDialects, translateTranscript } from './services/api'
import './App.css'

const defaultTarget = 'Da Nang'

export default function App() {
  const [dialects, setDialects] = useState([])
  const [dialectsError, setDialectsError] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const [target, setTarget] = useState(defaultTarget)
  const targetRef = useRef(defaultTarget)
  const [result, setResult] = useState(null)
  const [updating, setUpdating] = useState(false)
  const [translationError, setTranslationError] = useState('')
  const translationRequest = useRef(null)

  useEffect(() => {
    const controller = new AbortController()
    getDialects(controller.signal).then((items) => { if (!controller.signal.aborted) setDialects(items) }).catch(() => {
      if (!controller.signal.aborted) setDialectsError(true)
    })
    return () => controller.abort()
  }, [attempt])

  useEffect(() => () => translationRequest.current?.abort(), [])

  const recorder = useAudioRecorder(async (blob, signal) => {
    const result = await analyzeAudio(blob, targetRef.current, signal)
    if (!signal.aborted) setResult(result)
  })

  function clearResult() {
    translationRequest.current?.abort()
    setTranslationError('')
    setUpdating(false)
    setResult(null)
  }

  async function chooseTarget(event) {
    const next = event.target.value
    targetRef.current = next
    setTarget(next)
    if (!result) return

    translationRequest.current?.abort()
    const controller = new AbortController()
    translationRequest.current = controller
    setUpdating(true)
    setTranslationError('')
    setResult({ ...result, target_dialect: next, translation: null })
    try {
      const translation = await translateTranscript(result, next, controller.signal)
      if (!controller.signal.aborted) {
        setResult({ ...result, target_dialect: next, translation })
      }
    } catch {
      if (!controller.signal.aborted) setTranslationError('Không cập nhật được bản dịch. Hãy thử lại.')
    } finally {
      if (!controller.signal.aborted) setUpdating(false)
    }
  }

  const detectedName = dialects.find(({ label }) => label === result?.detected_dialect)?.display_name

  return (
    <>
      <header className="header">
        <div className="header-inner">
          <Mic className="brand-icon" aria-hidden="true" />
          <h1>Dịch phương ngữ</h1>
        </div>
      </header>
      <main className="workspace">
        <section className="panel source-panel" aria-label="Âm thanh nguồn">
          <AudioRecorder
            detectedName={detectedName}
            recorder={recorder}
            ready={dialects.length > 0}
            onStart={() => {
              clearResult()
              void recorder.start()
            }}
            onFile={(file) => {
              clearResult()
              recorder.submitFile(file)
            }}
          />
          <section className="transcript" aria-labelledby="transcript-heading">
            <h2 id="transcript-heading">Bản chép lời</h2>
            <p className="transcript-surface result-text" aria-live="polite">{result?.transcript}</p>
          </section>
        </section>

        <section className="panel target-panel" aria-label="Phương ngữ đích và bản dịch">
          <label className="section-title" htmlFor="target-dialect">Dịch sang</label>
          <div className="select-wrapper">
            <select
              id="target-dialect"
              value={dialects.length ? target : ''}
              disabled={!dialects.length || recorder.phase === 'processing'}
              onChange={chooseTarget}
            >
              {!dialects.length && <option value="">{dialectsError ? 'Chưa tải được' : 'Đang tải…'}</option>}
              {dialects.map(({ label, display_name }) => <option key={label} value={label}>{display_name}</option>)}
            </select>
            <ChevronDown aria-hidden="true" />
          </div>
          {dialectsError && (
            <p className="feedback error" role="alert">
              Không tải được danh sách phương ngữ.{' '}
              <button type="button" className="retry" onClick={() => {
                setDialectsError(false)
                setAttempt(attempt + 1)
              }}>Thử lại</button>
            </p>
          )}
          <TranslationPanel
            key={result?.target_dialect}
            translation={result?.translation}
            updating={updating}
            error={translationError}
          />
        </section>
      </main>
    </>
  )
}
