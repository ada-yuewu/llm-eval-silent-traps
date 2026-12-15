"""Offline live benchmark. Invoke through flock -F. See the live audit note."""

import argparse
import fcntl
import gc
import hashlib
import json
import os
import platform
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

if __package__:
    from .prompts import COUNT, SEED, panel
else:
    from prompts import COUNT, SEED, panel

for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
    os.environ[name] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def require_lock(lock):
    """Verify the process inherited the shared lock descriptor from flock -F."""
    for file in Path("/proc/self/fd").iterdir():
        try:
            if file.samefile(lock):
                fcntl.flock(int(file.name), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
        except FileNotFoundError:
            continue
    raise RuntimeError("run via flock -F using the specified shared lock")


def utc():
    return datetime.now(UTC).isoformat()


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


class Thermal:
    """Poll during load, inference and cleanup. Fail closed on a sensor error."""

    def __init__(self, path):
        self.file = path.open("x", buffering=1)
        self.file.write("utc,temp_c,used_mib\n")
        self.max_c = self.max_used = self.current = self.pauses = self.samples = 0
        self.abort = None
        self.done = threading.Event()
        self.worker = threading.Thread(target=self.watch, daemon=True)

    def read(self):
        reading = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=temperature.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        c, used = map(int, reading.strip().split(","))
        self.file.write(f"{utc()},{c},{used}\n")
        self.samples += 1
        self.current = c
        self.max_c = max(c, self.max_c)
        self.max_used = max(used, self.max_used)
        if c >= 86:
            self.abort = f"thermal abort at {c} C"

    def watch(self):
        try:
            while not self.done.wait(0.45):
                self.read()
        except Exception as exc:
            self.abort = f"temperature monitor failed: {exc}"

    def check(self):
        if self.abort:
            raise RuntimeError(self.abort)
        if self.current >= 80:
            self.pauses += 1
            print("Cooling", self.current, flush=True)
            while self.current > 75:
                time.sleep(0.25)
                if self.abort:
                    raise RuntimeError(self.abort)

    def __enter__(self):
        self.read()
        self.worker.start()
        self.check()
        return self

    def __exit__(self, *args):
        self.done.set()
        self.worker.join()
        self.read()
        self.file.close()
        if self.abort:
            raise RuntimeError(self.abort)


def experiment(model, rows, output, monitor, meta, *, stress=False):
    import numpy as np
    import torch
    from transformers import DynamicCache

    count = len(rows)

    class Replay(DynamicCache):
        """Supply cached prefix K/V inside an otherwise square causal pass."""

        def __init__(self, pairs, index):
            super().__init__()
            self.pairs = pairs
            self.index = index
            self.calls = 0

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            assert layer_idx == self.calls
            self.calls += 1
            assert key_states.shape[-2] == length == value_states.shape[-2]
            k, v = self.pairs[layer_idx]
            # Replace all dummy-prefix K/V after rotary encoding at every layer.
            return (
                torch.cat((k[self.index : self.index + 1], key_states[:, :, split:]), dim=2),
                torch.cat((v[self.index : self.index + 1], value_states[:, :, split:]), dim=2),
            )

    ids = torch.tensor([r["ids"] for r in rows], device="cuda")
    split, length = rows[0]["split"], ids.size(1)
    vocab = model.config.vocab_size
    assert model.lm_head.bias is None
    head32 = model.lm_head.weight.float()
    assert not torch.backends.cuda.matmul.allow_tf32
    assert torch.is_inference_mode_enabled()
    layers = len(model.model.layers)

    def forward(x, **kwargs):
        monitor.check()
        # An explicit all-valid 2D mask prevents the no-cache packed-sequence
        # heuristic from materializing a different SDPA mask for direct passes.
        past = kwargs.get("past_key_values")
        seen = past.get_seq_length() if past is not None else 0
        valid = torch.ones(x.size(0), seen + x.size(1), device=x.device, dtype=torch.bool)
        return model.model(input_ids=x, attention_mask=valid, **kwargs)

    def fp32(h):
        # Fix the head geometry at one row, including for batched backbones.
        return torch.cat(
            [torch.nn.functional.linear(row.float(), head32) for row in h.split(1)],
            dim=0,
        )

    def native(h):
        z = model.lm_head(h)
        assert z.dtype == torch.bfloat16
        return z.float()

    # Probe the three real SDPA geometries, including the rectangular offset.
    def check_mask(_module, _args, kwargs):
        q = kwargs["hidden_states"].size(1)
        mask = kwargs["attention_mask"]
        if q == length - split:
            expected = torch.ones(q, length, device="cuda", dtype=torch.bool).tril(split)
            assert mask is not None and tuple(mask.shape[-2:]) == (q, length)
            if not meta.get("rect_mask_verified"):
                allowed = mask if mask.dtype == torch.bool else mask == 0
                assert torch.equal(allowed, expected.expand_as(allowed))
                meta["rect_mask_verified"] = True
        else:
            assert q in (split, length) and mask is None, (q, split, length, type(mask))
            meta["square_causal_verified"] = True

    hook = model.model.layers[0].self_attn.register_forward_pre_hook(
        check_mask, with_kwargs=True
    )
    raw = {}
    hidden = {}

    def save(name, first, h, scores):
        assert scores.dtype == torch.float32 and scores.shape[1] == vocab
        if name not in raw:
            raw[name] = np.lib.format.open_memmap(
                output / (name + ".npy"),
                mode="w+",
                dtype="float32",
                shape=(count, vocab),
            )
            hidden[name] = np.empty((count, h.size(1)), dtype="float32")
        dest = slice(first, first + len(scores))
        raw[name][dest] = scores.cpu().numpy()
        hidden[name][dest] = h.float().cpu().numpy()

    def direct(x):
        return forward(x, use_cache=False).last_hidden_state[:, -1, :].contiguous()

    def run_batches(batch, step, name):
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for i in range(0, count, batch):
            step(i, ids[i : i + batch])
            if (i + batch) % 32 == 0:
                print(
                    meta["model"],
                    name,
                    i + batch,
                    "of",
                    count,
                    "temp",
                    monitor.current,
                    "peak GiB",
                    round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    flush=True,
                )
        torch.cuda.synchronize()
        monitor.check()
        meta["passes"][name] = dict(
            batch=batch,
            seconds=time.perf_counter() - start,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        dump(output / "progress.json", meta)

    def base(i, x):
        h = direct(x)
        save("gold", i, h, fp32(h))
        save("batch_1", i, h, native(h))

    def batched(i, x):
        h = direct(x)
        save(f"batch_{len(x)}", i, h, native(h))
        save(f"batch_{len(x)}_fp32", i, h, fp32(h))

    run_batches(1, base, "reference_and_native")
    run_batches(4, batched, "batch_4")
    batch = 8
    try:
        run_batches(8, batched, "batch_8")
    except torch.cuda.OutOfMemoryError as exc:
        if stress:
            raise
        meta["oom_batch_8"] = dict(
            reason=type(exc).__name__,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
        print("Batch 8 OOM, falling back to 4", flush=True)
        batch = 4
    if batch == 4:
        for name in ("batch_8", "batch_8_fp32"):
            hidden.pop(name, None)
            raw.pop(name, None)
            (output / (name + ".npy")).unlink(missing_ok=True)
        gc.collect()
        torch.cuda.empty_cache()

    def cache_pair(i, x, *, aligned):
        # Both paths use the very same prefix tensors. For the aligned prefill,
        # future slots contain a constant token, never the real question.
        if aligned:
            stored = []
            for row in x.split(1):
                prefill = row.clone()
                prefill[:, split:] = 0
                cache = forward(prefill, use_cache=True).past_key_values
                stored.append(
                    [
                        (k[:, :, :split].contiguous(), v[:, :, :split].contiguous())
                        for k, v in cache
                    ]
                )
            pairs = [
                (torch.cat(ks), torch.cat(vs))
                for group in zip(*stored, strict=True)
                for ks, vs in [zip(*group, strict=True)]
            ]
            del stored, cache
            rect, exact = "naive_rect_kv", "exact_fullshape_kv"
        else:
            # Additional literal prefix-only prefill at the rectangular batch size.
            pairs = list(forward(x[:, :split], use_cache=True).past_key_values)
            rect, exact = "prefix_only_rect", "prefix_only_fullshape"
        assert len(pairs) == layers and all(k.size(2) == v.size(2) == split for k, v in pairs)
        past = DynamicCache.from_legacy_cache(tuple(pairs))
        assert past.get_seq_length() == split
        # Transformers creates its standard, offset rectangular causal mask.
        h = (
            forward(x[:, split:], past_key_values=past, use_cache=True)
            .last_hidden_state[:, -1, :]
            .contiguous()
        )
        assert past.get_seq_length() == length
        save(rect, i, h, native(h))
        if aligned:
            save("rect_fp32", i, h, fp32(h))
        del past
        for j, row in enumerate(x.split(1)):
            replay = Replay(pairs, j)
            dummy = row.clone()
            dummy[:, :split] = 0
            h = (
                forward(dummy, past_key_values=replay, use_cache=True)
                .last_hidden_state[:, -1, :]
                .contiguous()
            )
            assert replay.calls == layers
            save(exact, i + j, h, fp32(h))

    run_batches(batch, lambda i, x: cache_pair(i, x, aligned=True), "shared_cache")
    if not stress:
        run_batches(
            batch, lambda i, x: cache_pair(i, x, aligned=False), "short_prefill_control"
        )
    hook.remove()
    assert meta["rect_mask_verified"]
    assert np.array_equal(hidden["gold"], hidden["batch_1"])
    assert np.array_equal(hidden["naive_rect_kv"], hidden["rect_fp32"])
    meta["same_hidden_rows"] = {}
    for name, arr in raw.items():
        arr.flush()
        assert np.isfinite(arr).all() and np.isfinite(hidden[name]).all()
        same = (hidden[name] == hidden["gold"]).all(axis=1)
        meta["same_hidden_rows"][name] = int(same.sum())
    np.savez(output / "hidden.npz", **hidden)
    meta["batch"] = batch
    meta["layers"] = layers
    meta["vocab"] = vocab
    meta["paths"] = list(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "llama", "qwen", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    require_lock(args.lock)
    print(utc(), "GPU lock acquired", flush=True)
    import signal

    signal.alarm(7200)
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    props = torch.cuda.get_device_properties(0)
    print(props, flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    for key, model_id, path in (
        ("L", "Llama-3-8B-Instruct", args.llama),
        ("Q", "Qwen2.5-7B-Instruct", args.qwen),
    ):
        output = args.out / key
        if (output / "complete.json").exists():
            raise RuntimeError(f"completed data already exist for {key}")
        output.mkdir()
        tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        rows, letters = panel(tokenizer)
        dump(output / "panel.json", rows)
        meta = dict(
            model=model_id,
            n=COUNT,
            seed=SEED,
            prefix=rows[0]["split"],
            suffix=len(rows[0]["ids"]) - rows[0]["split"],
            candidates=letters,
            panel_sha256=hashlib.sha256((output / "panel.json").read_bytes()).hexdigest(),
            hardware=props.name,
            capacity_bytes=props.total_memory,
            python=platform.python_version(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            transformers=transformers.__version__,
            driver=subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=driver_version",
                    "--format=csv,noheader",
                ],
                text=True,
            ).strip(),
            dtype="bfloat16",
            attention="sdpa",
            tf32=False,
            passes={},
            start_utc=utc(),
        )
        print(meta, flush=True)
        start = time.perf_counter()
        with Thermal(output / "thermal.csv") as monitor, torch.inference_mode():
            torch.cuda.reset_peak_memory_stats()
            model = AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                torch_dtype=torch.bfloat16,
                device_map={"": 0},
                attn_implementation="sdpa",
            ).eval()
            try:
                assert model.config._attn_implementation == "sdpa"
                assert model.config.model_type == {"L": "llama", "Q": "qwen2"}[key]
                assert all(p.is_cuda and p.dtype == torch.bfloat16 for p in model.parameters())
                assert not getattr(model, "is_quantized", False)
                meta["parameters"] = sum(p.numel() for p in model.parameters())
                meta["load_peak_bytes"] = torch.cuda.max_memory_allocated()
                meta["load_seconds"] = time.perf_counter() - start
                monitor.check()
                experiment(model, rows, output, monitor, meta)
            finally:
                del model
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                meta["after_cleanup_bytes"] = torch.cuda.memory_allocated()
                print(
                    "Cleanup",
                    key,
                    meta["after_cleanup_bytes"],
                    "bytes allocated",
                    flush=True,
                )
        meta.update(
            peak_allocated_bytes=max(
                [meta["load_peak_bytes"]]
                + [p["peak_allocated_bytes"] for p in meta["passes"].values()]
            ),
            peak_temp_c=monitor.max_c,
            peak_device_mib=monitor.max_used,
            sensor_samples=monitor.samples,
            cooldowns=monitor.pauses,
            seconds=time.perf_counter() - start,
            end_utc=utc(),
        )
        dump(output / "complete.json", meta)
        print("Completed", key, meta, flush=True)
    print(utc(), "Both models complete. Exiting shared lock.", flush=True)


if __name__ == "__main__":
    main()
