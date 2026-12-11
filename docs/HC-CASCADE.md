# HC-Cascade v4 for Qwen4-35B-A3B

HC-Cascade v4 is 0xBakeer's phase-gated MoE adapter. It refines the router in layers 12–39 and runs
a second routed-only expert hop in layers 12–27. Layers are numbered from zero. The second hop writes
to hyper-connection streams 2 and 3. Each token runs the original attention and Gated DeltaNet
layers once, so their KV and recurrent-state allocations are the same as for the base model.
[Upstream model card and reference implementation](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B/tree/445767e4)

## Source preview

Use `main` or a tagged [Looper release](RELEASES.md) and follow the
[source build instructions](../.github/README.md#build-from-source).
This preview supports Qwen4-35B-A3B at TP1 on gfx12. It accepts either upstream safetensors file
and uses FP32 for adapter arithmetic. Keep the matching same-stem JSON beside the weights.

| Component | Verified input |
|---|---|
| Base model (16 concurrent requests) | [Davetha Qwen4-35B-A3B IQ4R-V4 with DFlash2](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2/tree/7cec5d629cdc6d933266bef30302212e95e1ba53), `qwen4-35b-a3b-iq4r-v4-df2.rad` |
| Base model (TP1 smoke test) | [StillDeadcode Qwen4-35B-A3B IQ8R RTN with DFlash2](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn/tree/7e3f4bfd8a), `qwen4-35b-a3b-iq8r-df2.rad` |
| Adapter | [0xBakeer HC-Cascade v4.0](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B/tree/445767e4), `hc_cascade_v40_qwen4_35b_fp32.safetensors` or `hc_cascade_v40_qwen4_35b_bf16.safetensors` |
| Benchmark build and hardware | Radiance Looper on Radiance 2.8.0, ABI 50, ROCm 10.2, one Radeon AI PRO R9700 (gfx1201) |

## Launch

Save the example YAML as `qwen4.yaml` and set the paths to the Davetha model and FP32 adapter.
This profile reserves KV for 16 requests at up to 32,768 tokens each.

```bash
export RADIANCE_HOME="$PWD/build/radiance_home"
build/bin/radiance --config qwen4.yaml
```

```yaml
server:
  host: 127.0.0.1
  port: 8000
cards: [0]
memory:
  gpu-headroom-mib: 768
models:
  qwen4-35b:
    model: /path/to/qwen4-35b-a3b-iq4r-v4-df2.rad
    tp: 1
    max-model-len: 32768
    max-num-seqs: 16
    max-num-batched-tokens: 1024
    kv-cache-dtype: i8
    checkpoint-slots: 4
    ngram-placement: ram
    mm-max-patches: 0
    num-speculative-tokens: 7
    draft-window: adaptive
    draft-hybrid: "off"
    spec-ngram: 0
    checkpoint-draft-window: true
    plugin-options:
      qwen4exp_fp8:
        looper-mode: hc-cascade
        looper-adapter: /path/to/hc_cascade_v40_qwen4_35b_fp32.safetensors
```

The adapter runs during a chat completion's recognized reasoning span. Prompt prefill, vision
encoding, and tokens after the closing marker follow the base graph. A speculative verification
uses the phase of each proposed token's own path. While the phase can still change, the host commits
the preceding step before issuing the next target forward pass. Raw completions without a
recognized reasoning span follow the base graph.

If your deployment explicitly lists kernel libraries, include `loopk`. The executable and all
plugins must come from the same ABI 51 build because the batch now carries the reasoning-row mask.

## Runtime settings

HC-Cascade uses a fixed execution schedule. `looper-passes` applies to Flash Next mode.
Set `looper-mode: off` in the same model entry for a matched stock run.

## Verification

With the Davetha profile above, all 16 arithmetic requests were generating together and
returned the correct products. Every request reported accepted DFlash2 tokens. One unprofiled
batch generated 1,253 completion tokens in 1.53 seconds wall-clock, or about 818 aggregate
tokens per second including reasoning. DFlash2 accepted 939 of 1,163 drafts (80.7%). These
figures describe this short request batch.

At model load, Radiance held 25.48 GiB on the card, including a 7.39 GiB INT8 KV reservation.
The PLE n-gram table used about 19.07 GiB of pinned host RAM. A second run with
`profile-ops: true` reached the same concurrency and recorded 15,688 HC-Cascade operations on
rank 0.

The smaller TP1 smoke test with the StillDeadcode IQ8R RTN container also returned reasoning and
parsed tool calls. A concurrent chat with thinking disabled matched the reply with
`looper-mode: off`.

## BigCodeBench on four R9700s

The Radiance 2.8 benchmark tested the Davetha IQ4R-V4 DFlash2 model and 0xBakeer FP32 adapter across four TP1
replicas, 32 slots each, with GPU-RAID0 and one shared 19.07 GiB pinned n-gram table per run.
The local subset used 500 matched BigCodeBench Instruct tasks and a 4,096-token output cap.

| Looping | Pass@1 | Output tokens | Reasoning tokens/task | Tokens/sec | Wall time | Hit cap (blank) |
|:---|---:|---:|---:|---:|---:|---:|
| Off | 42.6% (213/500) | 921,344 | 1,106 | 4,390 | 209.9 s | 54 (35) |
| On | 46.8% (234/500) | 774,377 | 876 | 3,005 | 257.7 s | 21 (14) |

The elapsed request run starts after loading and is timed separately from grading. Output tokens
include reasoning. Looping solved 21 more tasks, used 16% fewer output tokens, and reduced
aggregate throughput by 31.5%. [GPU-RAID0 benchmark setup and task selection](https://github.com/adamczhang/GPU-RAID0/blob/main/docs/bigcodebench.md)

## Run the 16-request check

With the server running, use Python 3 to send the arithmetic prompts together. The script
checks each final answer and reads DFlash2 acceptance from the response timing fields.

```sh
python3 - <<'PYTHON'
from concurrent.futures import ThreadPoolExecutor
import json
import re
from threading import Barrier
from urllib.request import Request, urlopen

problems = [(17, 23), (19, 27), (23, 29), (28, 35), (31, 24), (37, 26),
            (41, 23), (43, 32), (47, 28), (53, 36), (57, 31), (61, 39),
            (67, 42), (71, 28), (73, 37), (79, 43)]
start = Barrier(len(problems))

def check(problem):
    a, b = problem
    prompt = f"Compute {a} times {b} mentally. In the final answer, output only the decimal number."
    payload = dict(model="qwen4-35b", temperature=0, seed=17,
                   enable_thinking=True, max_tokens=512,
                   messages=[dict(role="user", content=prompt)])
    request = Request("http://127.0.0.1:8000/v1/chat/completions",
                      data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    start.wait(timeout=15)
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    choice = result["choices"][0]
    message = choice["message"]
    numbers = re.findall(r"(?<!\w)[+-]?\d+(?!\w)", message.get("content") or "")
    if not numbers or int(numbers[-1]) != a * b or choice["finish_reason"] != "stop":
        raise RuntimeError(f"Unexpected answer for {a} times {b}: {message}")
    timing = result["timings"]
    accepted, drafted = timing.get("draft_n_accepted", 0), timing.get("draft_n", 0)
    if not message.get("reasoning_content") or not 0 < accepted <= drafted:
        raise RuntimeError(f"Missing reasoning or accepted drafts for {a} times {b}")
    return accepted, drafted

with ThreadPoolExecutor(max_workers=len(problems)) as pool:
    results = list(pool.map(check, problems))
accepted, drafted = map(sum, zip(*results))
print(f"{len(results)} correct responses. DFlash2 accepted {accepted} of {drafted} drafts.")
PYTHON
```
