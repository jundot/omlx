# Looped Qwen3.8 Flash-Next in oMLX (native, no Splash)

Doel: **Looped Qwen3.8 Flash-Next** (`qwen4_exp`, 48-laags Sparse-MoE + PLE +
4-stream Hyper-Connections) recursief-diep serveren in **oMLX' eigen MLX-engine**,
in het adapter-model van splash PR #921: een stock checkpoint + een losse
`loop_adapter.safetensors` die erbovenop ligt. Geen Splash-proces: de recurrence
leeft in `omlx/`.

## Waarom dit kan: de onderdelen bestaan al

| Principe | Status in deze repo | Bron |
|---|---|---|
| Hyper-Connections (4-stream) | staat al in de qwen4_exp-forward | `vendor/mlx_vlm/models/qwen4_exp/language.py` (`hc_count`, `hc_fused`, "residual streams ... `[B,L,hc_count*hidden]`") |
| Multi-pass over kern-lagen + per-pass state | patroon bestaat (andere familie) | `omlx/patches/inkling2/model.py` (`layer_schedule()`, `loop_core`) |
| LoopCD contrastive exit | bestaat (Logits) | `omlx/patches/inkling2/loopcd.py` |
| Adapter = `base(x)+B.A(x)`, safetensors laden | bestaat | `omlx/lora_adapters.py` |

De wiskunde van de adapter-projecties kijken we af uit de PR-kernels
(`runtime/metal/kernels/shared/looped_qwen.metal`, `runtime/ops/LoopedQwen.{hpp,cpp}`).
Zij zijn puur elementwise + kleine low-rank — dus in MLX uit te drukken zonder
custom Metal-kernel. We kopiëren niet de Metal-structuur maar vertalen de semantiek,
en bewijzen gelijkenis met een CPU-vs-GPU-pariteitstest (analoog Splash maxErr 1.19e-7).

## Exacte gerefereerde formules (uit de Metal-kernels)

`hc` = aantal streams (Flash-Next: 4), `hidden` = 2560, `streamWidth = hc*hidden`.

1. WorkspaceEntry prep (`looped_rms_norm_concat_bf16` / `_f32`), per stream.
   De veldvolgorde komt uit `LoopedQwen.h` (`norm_eps` vóór `match_eps`) en de
   bf16-invulling uit `LoopedQwen.cpp` (`{rows, hidden, 1e-5F, 1e-6F}`), dus
   `norm_eps=1e-5`, `match_eps=1e-6`:
   ```
   ns    = rms_norm(s_prev, norm_s, norm_eps)
   na    = rms_norm(anchor,  norm_a, norm_eps)
   s_hat = ns * sqrt(mean(anchor^2)+match_eps) / sqrt(mean(ns^2)+match_eps)
   concat = [ns, na]              # ingang van de entry-LoRA
   ```
   HC-f32-variant (`LoopedHcNormParams`, één gedeelde `eps=1e-6`):
   `s_hat = ns * rms_a` met `rms_a = sqrt(mean_a2+eps)`.
2. WorkspaceEntry combine (`..._combine_bf16/_f32`):
   `out = anchor + gs_eff*(s_hat-anchor) + gm_eff*delta`,
   `delta = (concat @ entryA^T) @ entryB^T`.
3. CrossPassMixer (`..._cross_pass_*`):
   `delta = (rms_norm(m_prev, norm) @ mixA^T) @ mixB^T`,
   `out = x * one_plus_dk + g_eff * delta`.
4. LoopCD-Hidden (`looped_cd_hidden_*`), ratio-preserving:
   `h = m_final + omega*(m_final - m_ref)`;
   als rms_match: `h *= sqrt(mean(m_final^2)+1e-6)/sqrt(mean(h^2)+1e-6)`.
5. LoRA-slice in-place optellen (`looped_lora_b_add_*`):
   `dst[:, off:off+w] += (x @ a^T) @ b_eff^T` (b_eff al geschaald met alpha/rank,
   bij core-pass ook met de pass/remaining-gate `1+pass_delta+rem_delta`).
6. GDN tiled-head herordening: `linear_attn.out_proj.lora_a` kolommen Grouped->Tiled;
   vals = stil verkeerde outputs. Referentie in de PR-target-laag.
7. MoE shared-expert gate: `extract_shared_gate` haalt de shared-slot uit
   `routing_weights` en nult die; stock-MoE telt alleen routed, de LoRA-shared-expert
   wordt apart opgeteld met `* shared_gate_out[row]` (`looped_scaled_add_bf16`).

Gates per pass p (T=passes, r=remaining):
`gs_eff = tanh(g_state_base + g_state_pass[p] + g_state_rem[r])`,
`gm_eff = g_mix_base + ...`, `one_plus_dk = 1 + delta_kappa + ...`, `g_eff = gamma + ...`.

## Geverifieerde adapter-config (uit HF `ckpt_final.json`, geen gok)

Flash-Next (`alesha-pro/Looped-Qwen3.8-Flash-Next`, arch `qwen4_exp`):

| veld | waarde | consequentie |
|---|---|---|
| `core_start`/`core_end` | 16 / 32 | alleen lagen [16,32) worden geloopt |
| `num_passes` | **4** (niet 2) | de PR-docs toonden T=2 als voorbeeld; de getrainde adapter is T=4 |
| `mixer_rank`/`entry_rank` | 128 / 128 | `_low_rank` werkt met elke rank; vastgelegd |
| `lora_rank`/`lora_alpha` | 16 / 32.0 | `b_eff`-schaal = alpha/rank = **2.0** |
| `lora_targets` | `routing_and_out` + `lora_moe_router` | LoRA op `mlp.gate` (router) en `linear_attn.out_proj` |
| `coda_lora_rank`/`layers` | 16 / 8 | extra coda-LoRA op de laatste 8 lagen |
| `loop_cd_omega` | **0.0** (`ref=prev`, `rms_match=true`) | default staat de contrastive exit feitelijk UIT |
| `per_pass_conditioning` | true | de per-pass gate-tensors bestaan (pass[p]+rem[r]) |
| `enable_dflash_bridges` | true | **n.v.t. in native** (eigen draft/MTP) |

27B (`sliderforthewin`, referentie): `core 24..40`, `num_passes=4`, `omega` niet gezet
(de PR-docs zeggen auto 0.25 voor 27B). We bouwen voor Flash-Next.

**Vertrouwensregel voor de settings:** default `num_passes`, `omega`, `core`-waaier
komen uit `ckpt_final.json`, niet hard coded.

## Open: tensor-sleutelnamen in `ckpt_final.safetensors`

De 281 MB safetensors is LFS-back; de interne sleutelnamen zijn via de HF-API niet te
zien. De PR-structs (`LoopedQwen.hpp`) geven de **vormen** (normS/normA `[hidden]`,
entryA `[rank,2*hidden]`, entryB `[hidden,rank]`, mixA `[rank,hidden]`, mixB
`[hidden,rank]`, lora a `[rank,in]`, bEff `[out,rank]`), niet de **naamconventie**.
De loader leest daarom de echte header (eerste bytes, stdlib) vóórdat roles worden
getoetst; role-mapping (Slice B2) wordt vastgezet op een header-dump van de Mac, niet
gegokt. Geen valse groen: ontbrekende roles falen expliciet.

## Aannames die nog geverifieerd moeten worden (eerlijk)

- Adapter-tensorstructuur: exacte safetensors-sleutelnamen/-ranks komen uit het echte
  checkpoint (`alesha-pro/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors`, ~268 MB)
  zodra beschikbaar. Slice A definieert een verwachting uit de PR-structs.
- Per-pass cache-isolatie (KV/GDN/QSA pending-keys, 48->64) tegenover streaming-experts
  en de PLE-tabel: het risicovolste deel, in de vendored qwen4-forward, niet in de
  wiskunde. Vraagt een checkpoint om correct te valideren.

## Aan/uit-schakelaar (opt-in, altijd om te zetten)

De loop staat standaard **UIT**; zonder vlag draait de stock qwen4-forward met nul
overhead en wordt de adapter niet eens geladen. Dit volgt het bestaande patroon in
`omlx/patches/inkling2/loopcd.py` (`if not getattr(settings, "loopcd_enabled", False):
return`). Contract:

- instellingsveld `loop_adapter_enabled: bool = False` (global en per-model, naar
  voorbeeld van `loopcd_enabled`), + `loop_adapter_path` en `loop_passes`/`loop_omega`.
- De loop-host (Slice C) vraagt die vlag af vóór elke extra werk: uit => de huidige
  forward, bit-identiek aan vandaag (T=1 == stock is het acceptcriterium).
- De wiskunde-kern (Slice A) is stateless en los van de vlag; de vlag leeft op de
  engine-/settings-laag (Slice D), zodat uitschakelen niets aan `math.py` raakt.
- Guard: alleen familias `qwen4_exp`; een pad gezet zonder vlag, of een onbekende
  familie, negeert de adapter met een logregel (nooit stil falen op verkeerde output).

## Uitvoering in slices

Slice A - gedocumenteerde wiskunde-kern + pariteitstest (NU gebouwd).
  `omlx/patches/qwen4_loop/math.py` met de formules hierboven, als zuivere mx-functies.
  Deterministische unit-tests met een naakte numpy-CPU-referentie, dus pariteit is nu
  bewijsbaar zonder model of GPU. Geen aanraking van bestaande paden -> geen regressie.

Slice B1 - `loader.py`: `ckpt_final.json`-parser (LoopConfig), stdlib
  safetensors-header-lezer, en de `b_eff`-schaal (alpha/rank). Gefundeerd op de echte
  HF-config, getest zonder GPU. **Geverifieerd: 8/8 (met Slice A: 22/22) op Mac.**
Slice B2 - role-mapping + GDN tiled-head-remap: safetensors-sleutels -> LoopAdapter
  rollen. Vastgezet op een header-dump van de echte ckpt (geen gok), test met
  synthetische fixtures die die conventie nabootsen. Alleen na B1.

Slice C - loop-host in de qwen4-forward: `layer_schedule()`- achtige visitlijst,
  per-pass geisoleerde caches. Alleen na B. Checkpoint vereist.

Slice D - settings/engine-draadje: de `loop_adapter_enabled`-vlag (default uit,
  loopcd-patroon) + `loop_adapter_path`/passes/omega, familie-guard (alleen
  qwen4_exp), en de aan/uit-contracttest: uit == stock-forward bit-identiek,
  aan == geladen adapter. End-to-end pariteit vs een gemergde Splash-build.

## Verificatie-hi'erarchie

A pure-math pariteit (nu) -> B loader rondereis -> C CPU-vs-GPU per-pass
state-identiteit + end-to-end logit-pariteit vs stock (T=1 == stock) -> D
token-pariteit vs Splash-build op dezelfde adapter.

## Sandbox-beperking

Deze sandbox draait geen Python (Apple `python3` faalt op geblokkeerde `libxcrun`).
Slice A-tests worden op de Mac uitgevoerd (`pytest tests/test_qwen4_loop_math.py`).
De wiskunde is deterministisch en constructief-getrouw aan de Metal-kernels.
