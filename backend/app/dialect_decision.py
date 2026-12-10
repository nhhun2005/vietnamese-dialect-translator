def decide_dialect(audio_predictions, text_predictions):
    """Provisional policy: use audio Top-1 while fusion is still under research."""
    return audio_predictions[0].label
