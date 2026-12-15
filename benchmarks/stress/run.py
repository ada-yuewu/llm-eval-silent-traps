"""Run under flock -F from the checkout. Only --dev inspects development data."""

import argparse
import gc
import hashlib
import platform
import signal
import subprocess
import time
from pathlib import Path

from ..live_m0.gpu import Thermal, dump, experiment, require_lock, utc
from .prompts import SEED, SIZES, panel


class Monitor(Thermal):
    """Latch a hot reading until a sample at or below 75 C."""

    cooling = False

    def read(self):
        super().read()
        if self.current >= 80:
            self.cooling = True
        elif self.current <= 75:
            self.cooling = False
        if self.abort:
            signal.raise_signal(signal.SIGUSR1)

    def check(self):
        if self.cooling:
            self.pauses += 1
            print(utc(), "Cooling", self.current, flush=True)
            while self.cooling and not self.abort:
                time.sleep(0.2)
        if self.abort:
            raise RuntimeError(self.abort)


def abort(_sig, _frame):
    raise RuntimeError("thermal hard stop")


def margins(model, rows, monitor):
    """No cache, native head, batching comparisons or saved scores in this check."""
    import torch

    assert len(rows) == 16
    head = model.lm_head.weight.float()
    values = []
    for row in rows:
        monitor.check()
        ids = torch.tensor([row["ids"]], device="cuda")
        h = (
            model.model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids, dtype=torch.bool),
                use_cache=False,
            )
            .last_hidden_state[:, -1, :]
            .contiguous()
        )
        scores = torch.nn.functional.linear(h.float(), head)
        a, b = scores[0].topk(2).values.tolist()
        values.append(a - b)
    return dict(
        margins=values,
        below_half=sum(x < 0.5 for x in values),
        below_one=sum(x < 1 for x in values),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "llama", "qwen", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--frozen", type=Path, help="check panel bytes before loading weights")
    args = parser.parse_args()
    require_lock(args.lock)
    if args.out.exists():
        raise FileExistsError(args.out)
    print(utc(), "Acquired GPU lock", flush=True)
    signal.signal(signal.SIGUSR1, abort)
    signal.alarm(7200)
    import accelerate
    import numpy as np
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
    args.out.mkdir(parents=True)
    for key, model_id, path in (
        ("L", "Llama-3-8B-Instruct", args.llama),
        ("Q", "Qwen2.5-7B-Instruct", args.qwen),
    ):
        dest = args.out / key
        dest.mkdir()
        tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        panels = {}
        for name in ["dev"] if args.dev else SIZES:
            rows, letters = panel(tokenizer, name)
            output = dest / name
            output.mkdir()
            filename = output / "panel.json"
            dump(filename, rows)
            if args.frozen:
                assert (
                    filename.read_bytes() == (args.frozen / f"{key}_{name}.json").read_bytes()
                )
            panels[name] = (
                rows,
                dict(
                    model=model_id,
                    panel=name,
                    n=len(rows),
                    seed=SEED,
                    prefix=rows[0]["split"],
                    suffix=len(rows[0]["ids"]) - rows[0]["split"],
                    candidates=letters,
                    panel_sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),
                    passes={},
                ),
            )
        run = dict(
            model=model_id,
            dev=args.dev,
            hardware=props.name,
            capacity_bytes=props.total_memory,
            python=platform.python_version(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            transformers=transformers.__version__,
            accelerate=accelerate.__version__,
            numpy=np.__version__,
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
            start_utc=utc(),
        )
        print(run, flush=True)
        start = time.perf_counter()
        with Monitor(dest / "thermal.csv") as monitor, torch.inference_mode():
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
                assert torch.is_inference_mode_enabled()
                assert not torch.backends.cuda.matmul.allow_tf32
                assert not torch.backends.cudnn.allow_tf32
                run["parameters"] = sum(p.numel() for p in model.parameters())
                run["load_peak_bytes"] = torch.cuda.max_memory_allocated()
                run["load_seconds"] = time.perf_counter() - start
                for name, (rows, meta) in panels.items():
                    monitor.check()
                    began = time.perf_counter()
                    print(utc(), key, name, "starting", flush=True)
                    if args.dev:
                        meta.update(margins(model, rows, monitor))
                        print(key, "reference margins only", meta["margins"], flush=True)
                    else:
                        experiment(model, rows, dest / name, monitor, meta, stress=True)
                        assert meta["batch"] == 8
                    torch.cuda.synchronize()
                    meta["seconds"] = time.perf_counter() - began
                    dump(dest / name / "complete.json", meta)
                    gc.collect()
                    torch.cuda.empty_cache()
            finally:
                run["last_peak_bytes"] = torch.cuda.max_memory_allocated()
                del model
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                run["after_cleanup_bytes"] = torch.cuda.memory_allocated()
                print(utc(), "Cleanup", key, run["after_cleanup_bytes"], flush=True)
        run.update(
            peak_allocated_bytes=max(
                [run["load_peak_bytes"], run["last_peak_bytes"]]
                + [
                    p["peak_allocated_bytes"]
                    for _, m in panels.values()
                    for p in m["passes"].values()
                ]
            ),
            peak_temp_c=monitor.max_c,
            peak_device_mib=monitor.max_used,
            sensor_samples=monitor.samples,
            cooldowns=monitor.pauses,
            seconds=time.perf_counter() - start,
            end_utc=utc(),
        )
        dump(dest / "complete.json", run)
        print(utc(), run, flush=True)
    print(utc(), "Both models complete", flush=True)


if __name__ == "__main__":
    main()
