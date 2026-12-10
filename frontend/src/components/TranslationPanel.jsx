import { Check, Copy } from 'lucide-react'
import { useState } from 'react'

export function TranslationPanel({ translation, updating, error }) {
  const [copyState, setCopyState] = useState('')
  const actualText = translation?.status === 'available' ? translation.text : null
  const copyNotice = copyState === 'done' ? 'Đã sao chép' : copyState === 'failed' ? 'Không sao chép được' : ''

  async function copy() {
    try {
      await navigator.clipboard.writeText(actualText)
      setCopyState('done')
    } catch {
      setCopyState('failed')
    }
  }

  return (
    <section className="translation" aria-labelledby="translation-heading">
      <h2 id="translation-heading">Bản dịch</h2>
      <div className="translation-surface" aria-busy={updating}>
        <p className="result-text" aria-live="polite">
          {updating ? 'Đang cập nhật bản dịch…' : actualText ||
            (translation?.status === 'model_unavailable' ? 'Đợi model của cp' : '')}
        </p>
        {actualText && !updating && (
          <div className="translation-actions">
            <span role="status">{copyNotice}</span>
            <button type="button" className="copy-button" aria-label="Sao chép bản dịch" onClick={copy}>
              {copyState === 'done' ? <Check aria-hidden="true" /> : <Copy aria-hidden="true" />}
            </button>
          </div>
        )}
        {error && <p className="feedback error" role="alert">{error}</p>}
      </div>
    </section>
  )
}
