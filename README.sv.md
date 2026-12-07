<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/icon-rounded-dark.svg" width="140">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/icon-rounded-light.svg" width="140">
    <img alt="oMLX" src="docs/images/icon-rounded-light.svg" width="140">
  </picture>
</p>

<h1 align="center">oMLX</h1>
<p align="center"><b>LLM-inferens, optimerad för din Mac</b><br>Kontinuerlig batchning och nivåindelad KV-cache, hanterad direkt från din menyrad.</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License">
  <img src="https://img.shields.io/badge/python-3.11--3.13-green" alt="Python 3.11-3.13">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple" alt="Apple Silicon">
</p>

<p align="center">
  <a href="mailto:junkim.dot@gmail.com">junkim.dot@gmail.com</a> · <a href="https://omlx.ai/me">https://omlx.ai/me</a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#features">Features</a> ·
  <a href="#models">Models</a> ·
  <a href="#cli-configuration">CLI Configuration</a> ·
  <a href="https://omlx.ai/benchmarks">Benchmarks</a> ·
  <a href="https://omlx.ai">oMLX.ai</a>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README.zh.md">中文</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.it.md">Italiano</a> ·
  <b>Svenska</b>
</p>

---

<p align="center">
  <img src="docs/images/omlx_dashboard.png" alt="oMLX Admin Dashboard" width="800">
</p>

> *Varje LLM-server jag provade tvingade mig att välja mellan bekvämlighet och kontroll. Jag ville kunna fästa vardagsmodeller i minnet, byta in tyngre modeller automatiskt vid behov, sätta kontextgränser – och hantera allt från en menyrad.*
>
> *oMLX bevarar KV-cache över en het minnesnivå och en kall SSD-nivå – även när kontexten ändras mitt i en konversation förblir all tidigare kontext cachad och återanvändbar över förfrågningar, vilket gör lokala LLM:er praktiska för riktigt kodningsarbete med verktyg som Claude Code. Det är därför jag byggde det.*

## Install

### macOS-app

Ladda ner `.dmg` från [Releases](https://github.com/jundot/omlx/releases), dra till Program, klart. Appen har inbyggd automatisk uppdatering, så framtida uppgraderingar är bara ett klick. macOS-appen installerar också en lättviktig `~/.omlx/bin/omlx` CLI-shim så att terminalkommandon och Apple Genvägar kan styra den app-hanterade servern.

### Homebrew

```bash
brew tap jundot/omlx https://github.com/jundot/omlx
brew install jundot/omlx/omlx --with-custom-kernel   # Med nativa anpassade kernlar (kräver full Xcode)
# Ingen full Xcode? brew install jundot/omlx/omlx installerar utan kernlarna

# Uppgradera till senaste versionen
brew update && brew upgrade omlx

# Kör som bakgrundstjänst (startar automatiskt om vid krasch)
omlx start

# Valfritt: MCP-stöd (Model Context Protocol), starta sedan om för att ladda det
/opt/homebrew/opt/omlx/libexec/bin/pip install mcp
omlx restart
```

### Från källkod

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make install                # Editable-installation med webb-UI och nativa anpassade kernlar
# Ingen full Xcode? make install-no-kernels installerar utan kernlarna
make mcp                    # Valfritt: MCP-stöd, starta om `omlx serve` för att ladda det
```

Kräver macOS 15.0+ (Sequoia), Python 3.11–3.13 och Apple Silicon (M1/M2/M3/M4/M5).

> **Obs om nativa anpassade kernlar:** GLM-5.2, MiniMax M3 och Qwen3.5 behöver dem.
> Utan dem faller dessa familjer tyst tillbaka på mycket långsammare generiska vägar –
> för GLM-5.2 är den sammanslagna DSA-prefillen ungefär 30x snabbare med kernlarna
> (uppmätt 845 mot ~29 tok/s på en M3 Ultra), och reservvägen använder dessutom mer
> minne (#2137). `make install` bygger dem och kontrollerar att var och en laddas. Det
> kräver full Xcode med Metal-verktygskedjan (`xcodebuild -downloadComponent
> MetalToolchain`); Command Line Tools räcker inte (`xcrun: error:
> unable to find utility "metal"`). Utan Xcode, använd den officiella DMG:n, som
> levereras med förkompilerade kernlar, eller `make install-no-kernels`. En vanlig
> `pip install -e .` hoppar också över dem. `make kernels` bygger om bara kernlarna
> från grunden. Homebrew bygger dem med `--with-custom-kernel`, vilket också kräver
> full Xcode. För att verifiera en installation:
>
> ```bash
> python -c "from omlx.custom_kernels import native_kernel_status; print(native_kernel_status())"
> ```

## Quickstart

### macOS-app

Starta oMLX från din Program-mapp. Välkomstskärmen guidar dig genom tre steg – modellkatalog, serverstart och första modellnedladdningen. Det är allt. För att ansluta OpenClaw, OpenCode, Codex, Hermes Agent, Copilot eller DeepSeek Harness, se [Integrationer](#integrations).

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.36.32.png" alt="oMLX Welcome Screen" width="360">
  <img src="docs/images/Screenshot 2026-02-10 at 00.34.30.png" alt="oMLX Menubar" width="240">
</p>

### CLI

```bash
# Hanterad bakgrundsserver (macOS-app eller Homebrew-installation)
omlx start
omlx stop
omlx restart

# Server i förgrunden kopplad till denna terminal
omlx serve --model-dir ~/models
```

Servern upptäcker LLM:er, VLM:er, inbäddningsmodeller och omrankare från underkataloger automatiskt. Varje OpenAI-kompatibel klient kan ansluta till `http://localhost:8000/v1`. Ett inbyggt chatt-UI finns också på `http://localhost:8000/admin/chat`.

### Homebrew-tjänst

Om du installerade via Homebrew kan du köra oMLX som en hanterad bakgrundstjänst:

```bash
omlx start                    # Starta via brew services
omlx stop                     # Stoppa
omlx restart                  # Starta om

brew services start omlx    # Starta (startar automatiskt om vid krasch)
brew services stop omlx     # Stoppa
brew services restart omlx  # Starta om
brew services info omlx     # Kontrollera status
```

Tjänsten kör `omlx serve` med nollkonfigurationsstandarder (`~/.omlx/models`, port 8000). `omlx start`, `omlx stop` och `omlx restart` är de portabla livscykelkommandona; Homebrew-installationer delegerar dem till `brew services`. För att anpassa, kör `omlx serve --model-dir /din/sökväg` en gång för att spara inställningar till `~/.omlx/settings.json`.

Loggar skrivs till två platser:
- **Tjänstlogg**: `$(brew --prefix)/var/log/omlx.log` (stdout/stderr)
- **Serverlogg**: `~/.omlx/logs/server.log` (strukturerad applikationslogg)

## Features

Stödjer text-LLM:er, vision-språkmodeller (VLM), OCR-modeller, inbäddningar och omrankare på Apple Silicon.

### Adminpanel

Webb-UI på `/admin` för realtidsövervakning, modellhantering, chatt, benchmark och per-modell-inställningar. Stödjer engelska, koreanska, japanska, kinesiska, franska, ryska, spanska och brasiliansk portugisiska. Alla CDN-beroenden är levererade med paketet för helt offline-drift.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.45.34.png" alt="oMLX Admin Dashboard" width="720">
</p>

### Experimentell multi-Mac-inferens

Källkodsbyggen kan dela en nedladdad språkmodell över Mac-datorer med olika minne
med MLX-pipelineranker över Ring eller Thunderbolt RDMA/JACCL. Cluster-
instrumentpanelen hanterar skrivskyddad peer-upptäckt, strikt SSH-/runtime-
verifiering, bytemedveten ojämn shard-planering, uppmätt ombalansering av
beräkning/länk, headroom-medveten exekveringsjustering, aktivering och en
levande shard-/prestandakarta på båda Macarna. Interaktiva, balanserade och
genomströmningsprofiler exponerar sammanslagen batchning, prompt-cache-affinitet,
roterande-KV-gränser, Ring-anslutningsjustering och en kapabilitetsgrindad
experimentell token-only-utdataväg. Se
[Distribuerad inferens över Macar](docs/experimental/distributed-cluster.md) för installation,
säkerhetsgränser, nuvarande begränsningar och checklistan för validering på
fysisk hårdvara.

En parad Mac kan också snabba upp prefill utan att dela modellen:
[Prefill-acceleratorn](docs/experimental/prefill-accelerator.md) kör de första
lagren av långa prompts på den andra Macen medan modellen, dess cache och
avkodning stannar på den här (DeepSeek V4.1, GLM-5.3, Qwen3.8 Flash-Next,
Qwen3.8 27B, MiniMax M3 och Inkling 2). Hjälparen kan också vara en Linux-maskin med
NVIDIA-GPU:er som kör [omlx-cuda-helper](apps/omlx-cuda-helper/README.md).

### Vision-språkmodeller

Kör VLM:er med samma kontinuerliga batchning och nivåindelade KV-cache-stack som text-LLM:er. Stödjer chatt med flera bilder, bildinmatning via base64/URL/fil och verktygsanrop med visuell kontext. MiMo V2.6-checkpoints med medföljande sidovagnar accepterar också samplade bildrutevideo och 24 kHz-ljud. Qwen3.5-, Qwen3.6- och Qwen3.8-checkpoints (dense och MoE) accepterar nativ videoinmatning som base64 `video_url` / `input_video`-data-URI:er; video kräver OpenCV (`opencv-python-headless`). oQ-konvertering av officiella MiMo V2.6-checkpoints bevarar bild- och ljudstöd. OCR-modeller (DeepSeek-OCR, DOTS-OCR, GLM-OCR) autodetekteras med optimerade prompts.

### Nivåindelad KV-cache (het + kall)

Blockbaserad KV-cachehantering inspirerad av vLLM, med prefixdelning och Copy-on-Write. Cachen arbetar över två nivåer:

- **Het nivå (RAM)**: Frekvent åtkomna block stannar i minnet för snabb åtkomst.
- **Kall nivå (SSD)**: När den heta cachen fylls avlastas block till SSD i safetensors-format. Vid nästa förfrågan med matchande prefix återställs de från disk istället för att beräknas om från grunden – även efter en serveromstart.

Valfri [Affine4](docs/affine4.md)- och [Affine8](docs/affine8.md)-KV-komprimering lägger till signerade 4-bitars- och 8-bitars-cacheformat med Metal TensorOps-avkodningsattention och en portabel reservväg. Välj under **Modellinställningar → Minnesbesparing → Komprimering av KV-cache**.

<p align="center">
  <img src="docs/images/omlx_hot_cold_cache.png" alt="oMLX Hot & Cold Cache" width="720">
</p>

### Kontinuerlig batchning

Hanterar samtidiga förfrågningar via mlx-lm:s BatchGenerator. Max antal samtidiga förfrågningar konfigureras via CLI eller adminpanelen.

### Claude Code-optimering

Kör modeller med mindre kontext med Claude Code genom att rapportera modellens riktiga kontextfönster till auto-compact istället för att skala tokenantal, och SSE keep-alive förhindrar läs-timeout under lång prefill.

### Servering av flera modeller

Ladda LLM:er, VLM:er, inbäddningsmodeller och omrankare inom samma server. Modeller hanteras genom en kombination av automatiska och manuella kontroller:

- **LRU-utträngning**: Minst nyligen använda modeller trängs ut automatiskt när minnet tar slut.
- **Manuell laddning/urladdning**: Interaktiva statusmärken i adminpanelen låter dig ladda eller ladda ur modeller vid behov.
- **Modellfästning**: Fäst frekvent använda modeller för att hålla dem alltid laddade.
- **Per-modell-TTL**: Sätt en timeout för inaktivitet per modell för att automatiskt ladda ur efter en period av inaktivitet.
- **Processminnestvång**: Total minnesgräns (standard: system-RAM - 8GB) förhindrar systemövergripande OOM.

### Per-modell-inställningar

Konfigurera samplingsparametrar, chattmall-kwargs, TTL, modellalias, åsidosättande av modelltyp och mer per modell direkt från adminpanelen. Ändringar tillämpas omedelbart utan serveromstart.

- **Modellalias**: sätt ett anpassat API-synligt namn. `/v1/models` returnerar aliaset, och förfrågningar accepterar både aliaset och katalognamnet.
- **Åsidosättande av modelltyp**: sätt manuellt en modell som LLM eller VLM oavsett autodetektion.
- **Extern motor**: servera modellerna som [Splash](https://github.com/incoai/splash) stödjer, inklusive GGUF-filer, från dina modellkataloger på Splash:s Metal-motor i sin egen process. Se [docs/Splash.md](docs/Splash.md) för modeller och Splash-versioner som stöds.
- **Profiler**: spara namngivna paket av per-modell-inställningar och växla mellan dem från adminpanelen. En profil kan valfritt exponeras som sin egen modell: `/v1/models` listar då också `<modell>:<profil>` (t.ex. `qwen3-8b:thinking`), som serveras på samma motor som basmodellen med profilens inställningar överlagrade per förfrågan – inget extra minne, ingen omladdning. När basmodellen har ett alias annonseras det exponerade ID:t som `<alias>:<profil>`; katalognamnsformen fortsätter fungera, precis som för basmodellen.

<p align="center">
  <img src="docs/images/omlx_ChatTemplateKwargs.png" alt="oMLX Chat Template Kwargs" width="480">
</p>

### Inbyggd chatt

Chatta direkt med valfri laddad modell från adminpanelen. Stödjer konversationshistorik, modellbyte, mörkt läge, utdata från resonemangsmodeller och bilduppladdning för VLM/OCR-modeller.

Dokumentbilagor stödjer PDF, DOCX, PPTX, TXT och MD. Bilagor accepteras via filnamnsändelse. Om klienten rapporterar en MIME-typ som oMLX inte känner igen, som `application/octet-stream`, härleds konverterarens MIME-typ från ändelsen.

<p align="center">
  <img src="docs/images/ScreenShot_2026-03-14_104350_610.png" alt="oMLX Chat" width="720">
</p>


### Modellnedladdare

Sök och ladda ner modeller från HuggingFace direkt i adminpanelen, i MLX-, GGUF- eller alla format. Bläddra bland modellkort, välj sedan filerna att ladda ner: en MLX-checkpoint behåller filerna den behöver, och en GGUF tar med sin visionsprojektor.

<p align="center">
  <img src="docs/images/downloader_omlx.png" alt="oMLX Model Downloader" width="720">
</p>

### Integrationer

Konfigurera OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, Pi, Mistral Vibe och DeepSeek Harness direkt från adminpanelen med ett enda klick. Ingen manuell konfigurationsredigering krävs.

<p align="center">
  <img src="docs/images/omlx_integrations.png" alt="oMLX Integrations" width="720">
</p>

`omlx launch codex` och `omlx launch codex_app` ger Codex en katalog över varje chattmodell på servern, så du byter modell med `/model` eller appens modellväljare. `--model`, den sparade Codex-modellen eller serverstandarden väljer startmodellen. Detta kräver Codex 0.148 eller nyare; starta om efter att du lagt till eller tagit bort modeller.

`omlx launch copilot` ger Copilot CLI en katalog över varje chattmodell på servern, så du byter modell med `/model`. `--model`, den sparade Copilot-modellen eller serverstandarden väljer startmodellen. Katalogen hamnar i Copilots `providers.json` bredvid dina andra providers, och filen hålls som `0600` eftersom den innehåller serverns API-nyckel. Detta kräver Copilot CLI 1.0.83 eller nyare; starta om efter att du lagt till eller tagit bort modeller.

Installera [Mistral Vibe](https://github.com/mistralai/mistral-vibe) 2.26.0 eller nyare med `uv tool install mistral-vibe`, kör sedan `omlx launch vibe` för att välja en lokal modell, eller `omlx launch vibe --model <modell-id>`. Vibes provider, modell, API-nyckelreferens och kontextfönster konfigureras för den processen via dess `VIBE_*`-miljööverskridanden. Befintlig `config.toml`, `VIBE_HOME`, verktygsbehörigheter och molnkonfiguration bevaras. Skicka Vibe-argument efter `--`, till exempel `omlx launch vibe --model <modell-id> -- --resume`.

### Prestandabenchmark

Benchmarking med ett klick från adminpanelen. Mäter prefill (PP) och textgenerering (TG) tokens per sekund, med partiella prefix-cacheträfftester för realistiska prestandasiffror.

<p align="center">
  <img src="docs/images/benchmark_omlx.png" alt="oMLX Benchmark Tool" width="720">
</p>

### macOS-menyradsapp

Nativ Swift / SwiftUI-menyradsapp (inte Electron). Starta, stoppa och övervaka servern utan att öppna en terminal. Inkluderar [lokal användningshistorik](docs/usage-analytics.md) med per-modell-totaler och en timvis värmekarta, beständiga serveringsstatistik (överlever omstarter), automatisk omstart vid krasch och inbyggd autouppdatering.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.51.54.png" alt="oMLX Menubar Stats" width="400">
</p>

### API-kompatibilitet

Drop-in-ersättning för OpenAI- och Anthropic-API:er. Stödjer strömmande användningsstatistik (`stream_options.include_usage`), llama.cpp-liknande prefill-förlopp (`return_progress`), Anthropic adaptivt tänkande och visuella inmatningar (bilder som base64 eller URL, video som base64).

| Ändpunkt | Beskrivning |
|----------|-------------|
| `POST /v1/chat/completions` | Chattkompletteringar (strömmande) |
| `POST /v1/completions` | Textkompletteringar (strömmande) |
| `POST /v1/messages` | Anthropic Messages API |
| `POST /v1/embeddings` | Textinbäddningar |
| `POST /v1/rerank` | Dokumentomrankning |
| `POST /v1/systemone` | Typade beslut med beslutsmodeller eller chattmodeller (TypeSafe System One) |
| `GET /v1/models` | Lista tillgängliga modeller |
| `GET /v1/models/{model_id}` | Hämta en modell |
| `POST /v1/audio/transcriptions` | Tal-till-text, inklusive talaetiketter när det stöds |
| `POST /tokenize`, `POST /detokenize` | vLLM-kompatibelt tokenizer-API (även under `/v1`); inbäddningsmodeller tar endast `prompt` |

Admin-API:t för inställningar, modeller, nedladdningar, kvantisering och benchmarks tar huvud-API-nyckeln som Bearer-token och fungerar även i headless-läge. Se [Admin API](docs/admin-api.md).

#### Transkribering med talaetiketter

Välj en installerad talmodell som stödjer tidsattribution av talare, som VibeVoice-ASR eller Nemotron 3.5 Transcribe. Skicka en multipart-förfrågan med modell-ID:t från `GET /v1/models`:

```sh
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer $OMLX_API_KEY" \
  -F "file=@meeting.wav" \
  -F "model=$MODEL_ID" \
  -F "response_format=diarized_json" \
  -F "chunking_strategy=auto"
```

Svaret inkluderar text, ljudets varaktighet och ett segment per talarväxling med `speaker`, `start`, `end` och `text`. Talaetiketter är lokala för inspelningen.

Strömning stöds inte, och `chunking_strategy` måste vara `auto` eller utelämnas; hela filen går till modellen. Modeller utan tidsatta talaetiketter, inklusive Nemotron-checkpoints utan CTC-justeringsfilerna, returnerar HTTP 400.

### Verktygsanrop & strukturerad utdata

Stödjer alla funktionsanropsformat tillgängliga i mlx-lm, JSON-schemavalidering och MCP-verktygsintegration. Verktygsanrop kräver att modellens chattmall stödjer `tools`-parametern. Följande modellfamiljer autodetekteras:

| Modellfamilj | Format |
|---|---|
| Llama, Qwen, DeepSeek, etc. | JSON `<tool_call>` |
| Qwen3.5-serien, Raon-1 mini | XML `<function=...>` |
| Gemma | `<start_function_call>` |
| GLM (4.7, 5) | `<arg_key>/<arg_value>` XML |
| MiniMax | Namnrymds-<minimax:tool_call> |
| Mistral | `[TOOL_CALLS]` |
| IFM K2 Horizon | XML eller JSON inuti `<ifm\|tool_calls>`. Kräver `omlx[grammar]` |
| Kimi K2 | `<\|tool_calls_section_begin\|>` |
| Longcat | `<longcat_tool_call>` |

Modeller som inte listas ovan kan fortfarande fungera om deras chattmall accepterar `tools` och deras utdata använder ett igenkänt `<tool_call>`-XML-format. För verktygsaktiverad strömning emitts assistenttext inkrementellt medan känt verktygsanropskontrollmarkup undertrycks från synligt innehåll; strukturerade verktygsanrop emitts efter att det slutförda turet parsats.

En bar JSON-, EBNF- eller regex-grammatik begränsar svaret från den första genererade token, så `thinking_budget` ignoreras. Konfigurera en kompatibel `reasoning_parser` för att kombinera begränsad utdata med en separat, budgeterad resonemangsfas. Qwen4 (`qwen4_moe`) använder automatiskt sin nativa `qwen4`-strukturella tagg när ingen parser är konfigurerad. Den stänger resonemangsblocket som redan öppnats av chattkodaren, inklusive tomt resonemang, och begränsar svaret omedelbart efter `</think>` utan att kräva utfyllnads-radbrytningar. `enable_thinking=false` eller `reasoning_effort="off"` begränsar svaret direkt eftersom kodaren fyller i det stängda blocket i förskott. Explicita parserval har företräde.

## Models

Rikta `--model-dir` mot en katalog som innehåller modellunderkataloger i MLX-format. Tvånivå-organisationsmappar (t.ex. `mlx-community/model-name/`) stöds också. GGUF-filer i dessa mappar listas en modell per fil och körs på en [extern motor](docs/Splash.md#gguf-models).

```
~/models/
├── Step-3.5-Flash-8bit/
├── Qwen3-Coder-Next-8bit/
├── gpt-oss-120b-MXFP4-Q8/
├── Qwen3.5-122B-A10B-4bit/
└── bge-m3/
```

Modeller autodetekteras efter typ. Du kan också ladda ner modeller direkt från adminpanelen.

| Typ | Modeller |
|------|--------|
| LLM | Vilken modell som helst som stöds av [mlx-lm](https://github.com/ml-explore/mlx-lm) |
| VLM | Qwen3.5-serien, GLM-4V, Pixtral och andra [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm)-modeller |
| OCR | DeepSeek-OCR, DOTS-OCR, GLM-OCR |
| Inbäddning | BERT, BGE-M3, ModernBERT, EmbeddingGemma 2 |
| Omrankare | ModernBERT, XLM-RoBERTa |
| Beslut | Clef, Clef-Flash, OpenJev, Decision 3.0 (d3, d3-flash, d3-mini, d3-nano, d3-lite, d3-edge) |

## CLI Configuration

```bash
# Hanterad bakgrundsserver (macOS-app eller Homebrew-installation)
omlx start
omlx stop
omlx restart

# Starta med standardinställningar (minnesvaktnivå = balanserad, hantera via admin-UI)
omlx serve --model-dir ~/models

# Välj en minnesvaktnivå vid start
omlx serve --model-dir ~/models --memory-guard safe

# Sätt ett anpassat minnesvakttak i GB
omlx serve --model-dir ~/models --memory-guard-gb 48

# Aktivera SSD-cache för KV-block
omlx serve --model-dir ~/models --paged-ssd-cache-dir ~/.omlx/cache

# Sätt storlek på het cache i minne
omlx serve --model-dir ~/models --hot-cache-max-size 20%

# Justera max samtidiga förfrågningar (standard: 8)
omlx serve --model-dir ~/models --max-concurrent-requests 16

# Med MCP-verktyg
omlx serve --model-dir ~/models --mcp-config mcp.json

# HuggingFace-spegeländpunkt (för begränsade regioner)
omlx serve --model-dir ~/models --hf-endpoint https://hf-mirror.com

# API-nyckelautentisering
omlx serve --model-dir ~/models --api-key din-hemliga-nyckel
# Endast localhost: hoppa över verifiering via adminpanelens globala inställningar

# Nätverksåtkomst kräver autentisering
omlx serve --model-dir ~/models --host 0.0.0.0 --api-key din-hemliga-nyckel

# Servera API:t och instrumentpanelen över HTTPS på konfigurerad värd
omlx serve --model-dir ~/models \
  --host 0.0.0.0 --api-key din-hemliga-nyckel \
  --tls-port 8443 \
  --tls-cert ~/certs/chain.pem \
  --tls-key ~/certs/key.pem

# Endast inferens- och admin-API:er, utan webb-UI (sparas inte i inställningar)
omlx serve --model-dir ~/models --headless
```

Med TLS aktiverat serverar `--host` och `--tls-port` (standard `8443`) HTTPS, och vanlig HTTP på `--port` flyttas till `127.0.0.1` för macOS-appen och andra lokala verktyg. `chain.pem` börjar med servercertifikatet, sedan eventuella mellanliggande. Certifikatet måste lista varje DNS-namn eller IP som fjärrklienter använder, och dessa klienter behöver dess CA i sitt förtroendelager. TLS kan ännu inte kombineras med distribuerad inferens.

Standard-SSD-cachegränsen, `auto`, använder 50% av summan av ledigt diskutrymme och befintliga SSD-cachefiler, inklusive GDN-sidovagnar. Budgeten uppdateras under användning och krymper inte bara för att cachen växer eller servern startas om. Annan diskanvändning kan ändra budgeten. Sätt `--paged-ssd-cache-max-size 20GB` för en fast gräns.


De flesta inställningar kan också konfigureras från webbadminpanelen på `/admin`. Inställningar sparas till `~/.omlx/settings.json`, och CLI-flaggor har företräde.
Sätt huvud-API-nyckeln innan du ändrar servervärden till en LAN-adress eller `0.0.0.0`, eller spara båda inställningarna tillsammans. oMLX vägrar starta på någon icke-loopback-adress utan en huvud-API-nyckel. "Inaktivera all autentisering" (`skip_api_key_verification`) stänger av både inferens- och adminautentisering, så den förblir begränsad till enbart loopback-bindningar.

För nyckelfri inferens på en nätverksbindning, slå på "Tillåt inferens utan API-nyckel" i webbadmininställningarna eller säkerhetsskärmen i macOS-appen. Den sätter `auth.allow_unauthenticated_inference`, standardvärdet är `false`, och tillämpas utan omstart. Detta tillåter alla som kan nå servern att använda inferens (inklusive lagrade Responses och ljud), MCP-verktyg och webbsökning. Hanteringsändpunkter kräver fortfarande huvud-API-nyckeln eller en admininloggning.

<details>
<summary>Arkitektur</summary>

```
FastAPI Server (OpenAI / Anthropic API)
    │
    ├── EnginePool (multi-model, LRU eviction, TTL, manual load/unload)
    │   ├── BatchedEngine (LLMs, continuous batching)
    │   ├── VLMEngine (vision-language models)
    │   ├── EmbeddingEngine
    │   ├── RerankerEngine
    │   └── DecisionEngine
    │
    ├── ProcessMemoryEnforcer (total memory limit, TTL checks)
    │
    ├── Scheduler (FCFS, configurable concurrency)
    │   └── mlx-lm BatchGenerator
    │
    └── Cache Stack
        ├── PagedCacheManager (GPU, block-based, CoW, prefix sharing)
        ├── Hot Cache (in-memory tier, write-back)
        └── PagedSSDCacheManager (SSD cold tier, safetensors format)
```

</details>

## Development

### Byggkommandon

| Kommando | Vad den gör |
|---|---|
| `make install` | Editable-installation av servern och webb-UI:t, sedan de nativa anpassade kernlarna |
| `make install-no-kernels` | Samma utan kernlarna, för maskiner utan full Xcode |
| `make mcp` | Lägg till MCP-stöd (Model Context Protocol) |
| `make dev` | Samma som `make install`, med utvecklingsverktyg (`make dev-no-kernels` hoppar över kernlarna) |
| `make kernels` | Ta bort byggda nativa anpassade kernlar, kompilera om dem på plats och kontrollera att var och en laddas |
| `make web` | Bygg om webb-UI:ts CSS och normalisera översättningsfilerna |
| `make app` | Scenställ en körbar `oMLX.app` med färskt kompilerade nativa anpassade kernlar |

De nativa anpassade kernlarna kräver full Xcode med Metal-verktygskedjan (`xcodebuild -downloadComponent MetalToolchain`).

### CLI-server

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make dev
pytest
```

### Webb-UI

Webbadmin-UI:t ligger i `apps/omlx-web/` och levereras i samma paket, så `make dev` installerar det också. Efter att ha redigerat dess mallar, JavaScript eller översättningar, kör `make web` för att bygga om CSS och normalisera översättningsfilerna.

### macOS-app

Den nativa SwiftUI-appen ligger i `apps/omlx-mac/`. Kräver Xcode 26.5+ och Python 3.11+. venvstacks deklareras som ett dev-beroende så `make dev` (eller `uv sync --dev`) tar med den pinnade versionen. Byggskriptet faller också tillbaka på `uvx venvstacks` eller `pipx run venvstacks` om du föredrar en global verktygskörare.

```bash
# Scenställ en körbar oMLX.app (xcodebuild + venvstacks Python-lager + nativa kernlar + ad-hoc-signering)
make app

# Resultatet hamnar i apps/omlx-mac/build/Stage/oMLX.app
open apps/omlx-mac/build/Stage/oMLX.app

# Tvinga en färsk venvstacks-ombyggnad (annars är den cachad per fingeravtryck)
apps/omlx-mac/Scripts/build.sh release --rebuild-donor
```

Första kalla bygget tar 10–20 minuter (venvstacks Python-lagerassemblering). Efterföljande byggen återanvänder den cachade `packaging/_export/` och tar cirka 4 minuter. Se [packaging/README.md](packaging/README.md) för lagerkonfigurationen och [apps/omlx-mac/](apps/omlx-mac/) för Swift-källorna.

## Contributing

Bidrag är välkomna! Se [Contributing Guide](docs/CONTRIBUTING.md) för detaljer.

- Buggfixar och förbättringar
- Prestandaoptimeringar
- Dokumentationsförbättringar

## License

[Apache 2.0](LICENSE)

## Acknowledgments

- [MLX](https://github.com/ml-explore/mlx) och [mlx-lm](https://github.com/ml-explore/mlx-lm) av Apple
- [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) - Vision-språkmodellinferens på Apple Silicon
- [vllm-mlx](https://github.com/waybarrios/vllm-mlx) - oMLX startade från vllm-mlx v0.1.0 och utvecklades avsevärt med multi-modellservering, nivåindelad KV-cachning, VLM med full paged-cache-stöd, en adminpanel och en macOS-menyradsapp
- [venvstacks](https://venvstacks.lmstudio.ai) - Portabel Python-miljölagerhantering för macOS-appbundle
- [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings) - Inbäddningsmodellstöd för Apple Silicon
- [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) - Blockdiffusion spekulativ avkodning på Apple Silicon
- [MTPLX](https://github.com/youssofal/mtplx) - Lightning MTP:s verify-shape Metal-kernlar drivs av MTPLX av Youssof Altoukhi, som också inspirerade depth-k-pipelinen
- [mlx-serve](https://github.com/ddalcu/mlx-serve) - Qwen GDN- och QSA-kernlar (en via dess mlxfast-challenge-port) och Linux-hjälparens expertkernlar och MLX CUDA-patchar är anpassade från dess MIT-licenserade kod
- [TensorFold](https://github.com/ashhart/TensorFold) - Linux-hjälparens gles-attention- och Gated DeltaNet-CUDA-kernlar för MiniMax M3, GLM-5.3 och Qwen3.8 Flash-Next är anpassade från dess Apache-2.0-kernlar
- [Splash](https://github.com/incoai/splash) - Verify-shape-linjära och attention-kernlar och GGUF-tokenizer-laddning är anpassade från dess Apache-2.0-kod, och den kan servera modeller som en extern motor
- [SiliconScope](https://github.com/kennss/SiliconScope) - Menyradsstatistiken tar sin design och renderingsmetod från SiliconScope av Kennt Kim, som också inspirerade den energieffektiva omrenderingsgrindningen
- [m5gpu](https://github.com/beamivalice/m5gpu) - GPU-strömgränsen skriver det AGX GPU-strömmål som m5gpu av beamivalice dokumenterade (`SetMaxGPUAbsolutePower` med `AbsoluteTarget`, och `-1000` för att ta bort det)
- [ming-tts-serve](https://github.com/sbusso/ming-tts-serve) - Ming-3.0-tts:s pipelineade avkodningsslinga följer Stéphane Bussos ming-tts-serve, och dess sammanslagna DiT-kernlar är anpassade från ming-tts-serve:s MIT-licenserade `ming_fused.zig`
- [Wikipedia](https://www.wikipedia.org) - Delar av den inbyggda oQ- och oQe-kalibreringstexten är trunkerade utdrag ur Wikipedia-artiklar, licensierade under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
