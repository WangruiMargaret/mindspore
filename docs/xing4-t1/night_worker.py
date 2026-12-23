# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""Observe a three-step T1 run without replacing kernels, models or data."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys


def main():
    """Run one real trainer worker and capture the inputs and local shards."""
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 8 and rank == int(os.environ["RANK"])
    with open(f"rank{rank}.log", "x", encoding="utf8") as log:
        for fd in (1, 2):
            os.dup2(log.fileno(), fd)
    route = sys.argv[1]
    print("START", route, rank)
    if route == "A":
        os.environ.update(MASTER_ADDR=os.environ["MS_SCHED_HOST"], MASTER_PORT=os.environ["MS_SCHED_PORT"],
                          RANK_SIZE="8", MS_WORKER_NUM="8", RANK_ID=str(rank), DEVICE_ID=str(rank), MS_NODE_ID=str(rank))
        ms = importlib.import_module("mindspore")
        assert Path(ms.__file__).resolve().is_relative_to(Path(os.environ["T1_SIDE"]) / "runtime")
        print(ms.__file__, ms.__version__)
        ms.set_device("Ascend", rank)
        importlib.import_module("mindspore.msadapter")
    else:
        assert route == "r1"
        importlib.import_module("torch_npu")
    torch = importlib.import_module("torch")
    if route == "r1":
        torch.npu.set_device(rank)
    print("TORCH", torch.__file__)
    hp = importlib.import_module("hyper_parallel")
    assert Path(hp.__file__).resolve().parents[1] == Path(os.environ["HP_SITE"])
    parser = importlib.import_module("hyper_parallel.trainer.config.parser")
    trainer_type = importlib.import_module("hyper_parallel.trainer.text_trainer").TextTrainer
    cfg = parser.parse_training_args(["t1-full-wiki-3steps.yaml"])
    assert cfg.training.seed == 42 and cfg.training.train_iters == 3 and cfg.checkpoint.restore_from is None
    cfg.training.enable_full_determinism = True
    cfg.checkpoint.save_ckpt = False
    cfg.checkpoint.save_hf_weights = False
    print("CONFIG_OK")
    trainer = trainer_type(cfg)
    base = trainer.base
    print("BUILT", torch.are_deterministic_algorithms_enabled())

    def record(name, data):
        with Path(f"rank{rank}-{name}.json").open("x", encoding="utf8") as output:
            json.dump(data, output, sort_keys=True, allow_nan=False)

    def snapshot(name, tensors):
        result = {}
        for key, tensor in tensors:
            if tensor is None:
                result[key] = None
                continue
            local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
            raw = local.detach().contiguous().reshape(-1).view(torch.uint8)
            assert raw.numel() == local.numel() * local.element_size()
            digest = hashlib.sha256()
            block = 32 * 1024 * 1024
            for start in range(0, raw.numel(), block):
                part = raw[start:start + block].cpu().numpy()
                assert part.nbytes == min(block, raw.numel() - start)
                digest.update(part)
            result[key] = [list(tensor.shape), list(local.shape), str(local.dtype).lower().split(".")[-1],
                           [str(p) for p in getattr(tensor, "placements", ())], digest.hexdigest()]
        record(name, result)

    batch, prepare, update = base.get_batch, base.prepare_optimizer_step, base.step_optimizers_and_schedulers
    micro = 0
    step = 0

    def get_batch(*args, **kwargs):
        nonlocal micro
        if not micro:
            snapshot("init", base.model.named_parameters())
        values = batch(*args, **kwargs)
        micro += 1
        snapshot(f"input{micro}", ((f"{i}.{k}", v) for i, group in enumerate(values)
                                   for k, v in group.items() if torch.is_tensor(v)))
        return values

    normalize = base.loss_normalize

    def observe_gradients(*args, **kwargs):
        snapshot(f"grad{step + 1}", ((k, getattr(p, "main_grad", None)) for k, p in base.model.named_parameters()))
        return normalize(*args, **kwargs)

    def optimizer_step(*args, **kwargs):
        values = prepare(*args, **kwargs)
        loss, norm = values
        record(f"metric{step + 1}", {"loss": float(loss), "grad_norm": float(norm)})
        return values

    def after_update(*args, **kwargs):
        nonlocal step
        result = update(*args, **kwargs)
        step += 1
        snapshot(f"weight{step}", base.model.named_parameters())
        return result

    base.get_batch = get_batch
    base.loss_normalize = observe_gradients
    base.prepare_optimizer_step = optimizer_step
    base.step_optimizers_and_schedulers = after_update
    trainer.train()
    assert step == 3 and base.state.global_step == 3 and micro >= 3
    record("finished", {"steps": step, "micro": micro})


if __name__ == "__main__":
    main()
