# omlx-cuda-helper

Status: experimental

A Prefill Accelerator helper for oMLX on Linux with NVIDIA GPUs.

The Mac that runs oMLX keeps the whole model, the KV cache and the API. This helper holds the first layers of a model on its GPUs, runs them for each long prompt and sends the result to the Mac, which runs the remaining layers. The helper has no UI and no settings of its own: oMLX finds it, pairs with it, copies the model files it needs, and starts and stops it.

It can also take part of the trellis search of an oQh conversion (**Search on CUDA helpers** on the oQ page), with the same results as the Mac's own search, but not while it runs a prefill session.

See `docs/experimental/prefill-accelerator.md` for the feature as a whole.

## Run with Docker

`jundot/omlx-cuda-helper` has images for linux/amd64 (Linux, and Docker Desktop on Windows) and linux/arm64 (DGX Spark); Docker picks the one for the machine. They need an NVIDIA driver of version 580 or later (CUDA 13) and GPU access for containers: the NVIDIA Container Toolkit on Linux (DGX OS has it), the WSL 2 backend on Windows.

Linux and DGX Spark:

```bash
docker run -d --name omlx-helper --restart unless-stopped --gpus all --network host \
  -v omlx-helper:/data jundot/omlx-cuda-helper
docker logs -f omlx-helper
```

Host networking lets the oMLX Cluster tab find the helper. Arguments after the image name go to `serve` (see the options below), for example `--name gpu-box`.

Windows (Docker Desktop):

```powershell
docker run -d --name omlx-helper --restart unless-stopped --gpus all `
  -p 8850-8852:8850-8852 -v omlx-helper:/data jundot/omlx-cuda-helper `
  --name gpu-box --no-mdns --pair MAC_ADDRESS
```

Docker Desktop does not pass discovery through to the container, so the helper asks the Mac to pair (`MAC_ADDRESS` is the Mac's address, with `:PORT` when oMLX does not listen on 8000). Type the code from `docker logs omlx-helper` in the Cluster tab. The Mac then reaches the helper at the Windows machine's address on the published ports, which the Windows firewall must let in.

When that address is not the one the Mac can connect to (another subnet, NAT), add `--advertise-address IPV4` with the address that answers from the Mac. The helper sends it with its pairing request, and the Mac keeps it only when that address answers as the helper.

Layers that do not fit on the GPU wait in the memory Windows gives to Docker (WSL 2), by default half of the PC's. To give it more, create the file `%UserProfile%\.wslconfig`, for example on a PC with 64 GB:

```ini
[wsl2]
memory=48GB
```

Then run `wsl --shutdown` and start Docker Desktop again. Leave about 8 to 16 GB for Windows itself.

The volume holds the helper's identity, its pairings, the model files oMLX copies to it and the compiled kernels. To use model folders already on the machine, mount them at `/data/models`. Other commands run in the container, for example `docker exec omlx-helper omlx-cuda-helper --state-dir /data status`.

To update, run `docker pull jundot/omlx-cuda-helper`, then `docker rm -f omlx-helper` and the same `docker run` command. The volume keeps the pairing and the model files. The Prefill Accelerator checks warn when the helper is older than the one the Mac's oMLX comes with.

The amd64 image runs on GPUs from the Ampere generation on (RTX 30, 40 and 50, RTX A and Ada, A100, H100), the arm64 image on GB10. Only 2x RTX A6000 on Linux has been tested so far, not Windows or DGX Spark.

To build the image yourself, run `docker buildx build --platform linux/amd64 -t omlx-cuda-helper .` in this folder (about an hour on 6 cores; MLX is built from source). Build the arm64 image on an arm64 machine, such as a Mac with Apple silicon or the DGX Spark itself: under emulation it takes many hours.

## Requirements

- One or two NVIDIA GPUs. Tested on 2x RTX A6000 (48 GB each), Ubuntu 26.04, driver 595.
- Without Docker: Python 3.11 or later (tested with 3.12) and the patched MLX CUDA wheel built by `mlx-build/` (tested with the CUDA 12.9 toolchain; MLX refuses CUDA 13.1).
- The Mac and the helper on the same network. The link carries each chunk's hidden state and cache rows back to the Mac, so it limits the speedup on short prompts and on models that send a lot per token.
- Optional: a direct Ethernet cable between the Mac and the helper. When it is faster than the shared network, the Mac moves the helper's traffic to it. The cable needs no addresses: without them the Mac reaches the helper at its IPv6 link-local address, and static IPv4 addresses work too. Discovery and pairing still run on the shared network, so keep both machines on it.
- On the Mac: an oMLX version with helper support, with **Global Settings > Advanced > Enable Distributed Inference** turned on.

## Build the MLX wheel

The helper needs MLX with a few CUDA changes (expert gather kernels for affine weights, single rounding in 16-bit products and affine dequantization, a kernel disk cache). `mlx-build/` pins the MLX commit and carries the patches.

```bash
# The toolchain, in a conda environment (see mlx-build/environment.txt).
conda create -p ./env -c conda-forge --file mlx-build/environment.txt
conda activate ./env
export CUDA_HOME="$CONDA_PREFIX/targets/x86_64-linux"

git clone https://github.com/ml-explore/mlx.git
mlx-build/apply_patches.sh mlx
mlx-build/build_wheel.sh mlx wheels
pip install wheels/mlx-*.whl
```

The build targets `sm_86` GPUs (RTX 30 series, RTX A6000). Set `MLX_CUDA_ARCHITECTURES` for another generation; only `sm_86` is tested.

A worker refuses to start on an MLX build without these changes.

## Install and run

```bash
pip install .
omlx-cuda-helper serve --name gpu-box --models-dir /data/omlx-models
```

| Option | Default | Meaning |
|---|---|---|
| `--state-dir` | `~/.omlx-cuda-helper` | Identity, pairing keys and runtime files |
| `--models-dir` | `<state-dir>/models` | Where model files are looked up and copied to |
| `--name` | host name | Name shown in the oMLX Cluster tab |
| `--gpus` | all | GPU indices to use, for example `0,1` |
| `--bind` | all addresses | Address to listen on |
| `--http-port` | 8850 | Discovery and pairing invites |
| `--control-port` | 8851 | Control channel |
| `--data-port` | 8852 | Prefill data while a model is in use |
| `--no-mdns` | off | Do not announce on the network |
| `--pair HOST[:PORT]` | none | Ask this oMLX to pair at start, for networks without mDNS |
| `--advertise-address IPV4` | this machine's LAN IPv4 addresses | Address the Mac uses to reach this helper; repeatable. Set it when the helper is behind NAT or in Docker Desktop. |

A model folder you put in the models folder yourself is used in place. oMLX lists and deletes only the copies it made there.

`omlx-cuda-helper status` lists the paired Macs and `omlx-cuda-helper unpair NODE_ID` forgets one.

Compiled CUDA kernels are cached under `<state-dir>/cache`, one folder per MLX build, so the first start of a model after a new build takes longer.

## Pair and use

1. Start the helper. It appears under discovered devices in the Cluster tab of oMLX.
2. Press **Pair** on it. The helper prints a line like `PAIRING CODE 123456` in its log; type the code on the Mac. The code expires after 10 minutes.
3. Run the Prefill Accelerator checks for the helper in the Cluster tab (control channel, link, model families, GPU memory, free disk).
4. In a model's settings, under **Acceleration**, choose the helper as **Prefill Accelerator**. Missing model files are copied to the helper's models folder over the control channel; a stopped copy resumes.
5. When the model is loaded the helper loads its layers and reports **Ready**. It frees its GPU memory when the Mac unloads the model, turns the accelerator off, or goes away.

No SSH is involved: pairing gives both sides a key, and the Mac proves that key on the control channel before the helper accepts a command.

## Supported models

The same families as the Mac helper. A helper and a Mac work together when they agree on the family's contract version, not on the oMLX version.

| Family | `model_type` | Layers that fit on 2x 48 GB |
|---|---|---|
| Qwen3.8 27B (Qwen3.5 architecture) | `qwen3_5` | 58 of 64 |
| Qwen3.8 Flash-Next | `qwen4_exp` | 42 of 48 |
| MiniMax M3 / M3.1 | `minimax_m3_vl` | 22 of 60 |
| GLM-5.3 Flash | `glm5_next` | 21 of 45 |
| DeepSeek V4.1 | `deepseek_v41` | 12 of 40 (10 for oQ4e) |
| Ling 3.3 Flash | `bailing_moe_v3_vl` | 34 of 72 on a DGX Spark (not measured on 2x 48 GB) |
| Inkling 2 Small | `inkling2` | 10 of 48 |
| Muse Glimmer 1.5 30B | `muse_glimmer` | 50 of 52 |

oQh checkpoints run on the Qwen3.8 27B, Flash-Next, GLM-5.3 and DeepSeek V4.1 families, with one expert kernel for their 2- to 5-bit routed experts; MiniMax, Inkling and Muse Glimmer have no oQh format. oQh format version 2 (trellis-coded) checkpoints run on the same four families and on Ling 3.3. The Qwen3.8 27B linears unpack to bf16 like oQe weights, or stay coded and decode in the matrix multiply when that holds more layers; trellis-coded routed experts, and the Qwen MoE shared expert, run coded in one expert path. Trellis-coded trunk linears of the MoE families unpack to bf16 on Flash-Next and stay coded on GLM-5.3, Ling 3.3 and DeepSeek V4.1.

Layer counts are for the oQ4e checkpoints (oQ2.5e for Ling 3.3, oQ3e for DeepSeek V4.1, the published NVFP4 checkpoint for Inkling 2, a 4-bit MLX conversion of the INT4 checkpoint for Muse Glimmer 1.5, whose 50 layers also fit on one GPU with 24 GB). Inkling 2 oQ conversions below 4 bits keep their experts in affine 2- or 3-bit codes, 4.2 to 5.2 GiB a layer, so more layers fit. How many of them a prompt uses is chosen per prompt from the measured speed of both machines and of the link.

## Two GPUs

Two GPUs run as a pipeline, not as one large GPU: each GPU has its own worker process and holds a contiguous range of layers, and the second worker continues from the first worker's output. With more than two GPUs, the two with the most free memory are used. If layers have to move, the GPU with the fastest PCIe link is always one of the two.

## Layers that do not fit in GPU memory

For Qwen3.8 27B, Flash-Next, MiniMax, GLM-5.3, Ling 3.3 and Muse Glimmer the helper can take more layers than its GPUs hold, even when no layer can stay on the GPU. On **Auto**, the helper starts with every layer whose weights reach the GPU faster than it computes: those in system RAM, and on DGX Spark those on the disk. Each prompt then uses as many of them as save time, and a short one uses only layers that stay on the GPU. While files are missing, the helper starts with the layers that fit, oMLX copies the rest in the background and restarts the helper once between two prompts. Layers that a slower disk or link would have to deliver are added only when that would have saved more time than a restart takes, and at least 10%. The weights of the layers that do not fit move to the GPU for every group of prompt chunks: from system RAM, and from the disk when the RAM is too small. The output is the same, bit for bit, as with all layers on the GPU.

- These layers stay in pinned system RAM for as long as the model is in use. The helper leaves 12 GiB of the RAM that was free at the start alone, or of the container's memory limit if that is lower. On DGX Spark the GPU shares the RAM, so these layers always come from the disk.
- The GPU needs this much free memory at the start: 8.9 GiB for Flash-Next at 4 bits, 7.7 GiB for the 27B at 8 bits, 13.9 GiB for MiniMax at 4 bits, 15.7 GiB for GLM-5.3 at 5 bits and 7.0 GiB for Muse Glimmer 1.5 at 4 bits.
- The start takes longer, because the RAM is filled from the disk.
- With two GPUs, the one with the faster PCIe link takes these layers. The other GPU holds only layers that stay.
- The disk is read without the page cache, so the models folder must be on a file system with direct I/O (`O_DIRECT`), such as ext4 or XFS. Without it the helper holds only layers that fit, and its log says so at the start.
- On Windows this is on too, but not tested on a Windows machine yet. WSL 2 may allow less pinned RAM than it has; the layers that do not get any come from the disk.

## Numerics

The helper computes in the checkpoint's 16-bit float type like the Mac does, but CUDA and Metal do not round every sum in the same order. A helper's output therefore matches the Mac's own output to rounding noise per layer, not bit for bit. Models with discrete steps (expert routing, sparse attention block selection) can amplify that noise into a different but equivalent continuation, the same way they do when the Mac itself takes a different kernel path. See the measurements in `docs/experimental/prefill-accelerator.md`.

## Security

- The pairing exchange uses plain HTTP on the local network, and the helper answers every pairing invite by printing a code. Run the helper only on a network you trust.
- A paired Mac can use the helper's GPUs and write model files under the models folder. It gets no shell and no access outside that folder.

## Limits

- At most two GPUs per model.
- INT8 Activation Prefill is not available on the helper.
- DeepSeek V4.1 and Inkling 2 layers must fit in GPU memory: the number of layers the helper can take, and with it the speedup, is set by the GPU memory. For the other families, see [Layers that do not fit in GPU memory](#layers-that-do-not-fit-in-gpu-memory). Qwen3.5-family and Muse Glimmer checkpoints in affine quantization keep their weights packed when that holds more layers.
- A long prompt's cache takes GPU memory too. When the next chunk would not fit, the helper drops its last layers one at a time and the Mac runs them from that chunk on. The helper loads them again while no prompt waits. The limit is the GPU memory that was free when the helper loaded, less 5% of the GPU's memory or 2 GiB, whichever is more. On a GPU that shares the system RAM (DGX Spark) it is the RAM that was free then, less 16 GiB.

## Third-party code

Some CUDA kernels are adapted from other projects. Their sources, licenses and provenance notes are under `omlx_cuda_helper/third_party/`, and the MLX patches taken from another project are marked in `mlx-build/series` with the license in `mlx-build/LICENSE.mlx-serve`.
