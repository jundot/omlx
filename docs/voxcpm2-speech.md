# VoxCPM2 speech generation

`POST /v1/audio/speech` supports optional controls for VoxCPM2 models loaded by oMLX.

| Request field | Default | Behavior |
| --- | --- | --- |
| `cloning_mode` | omitted | Select `reference` for style-controllable cloning or `hifi` for transcript-aligned continuation. Both require `ref_audio` and `ref_text`. |
| `inference_timesteps` | model default | Diffusion steps (4–30). |
| `cfg_scale` | model default | Guidance scale. Explicit VoxCPM2 cloning modes use the model's `cfg_value`. |
| `retry_badcase` | `false` | Retry audio with abnormal duration, silence, or invalid values. |
| `retry_badcase_max_times` | `3` | Total generation attempts (1–5). |
| `retry_badcase_ratio_threshold` | `6.0` | Maximum audio patches per text token, with a minimum allowance for short expressive lines. |

The `hifi` mode uses the decoded reference audio both as a reference and as a continuation prompt, paired with the transcript. Use `reference` with the `instructions` field for style control. The output WAV uses the model's native sample rate.

Requests with retries buffer each segment before sending it. They do not identify all unintelligible speech of otherwise plausible duration. Other speech models continue to support their existing request fields; options that the selected model does not support return a request error.
