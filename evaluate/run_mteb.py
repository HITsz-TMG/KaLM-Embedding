"""Example script for benchmarking all datasets constituting the MTEB English leaderboard & average scores"""

from __future__ import annotations

import os
import functools
import logging
import argparse
from importlib import import_module
from queue import Empty

import sklearn
import torch
import torch.multiprocessing as mp
from sentence_transformers import SentenceTransformer

import mteb
from mteb import MTEB, get_tasks

from utils import DRESModel, get_task_instruct_by_task_name, model_encode
from tasks.en import TASK_LIST_EN
from tasks.zh import TASK_LIST_ZH
from tasks.fr import TASK_LIST_FR
from tasks.pl import TASK_LIST_PL
from tasks.ru import TASK_LIST_RU


logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("main")


def get_benchmark_tasks(name):
    get_benchmark = getattr(mteb, "get_benchmark", None)
    if get_benchmark is None:
        raise ValueError("--benchmark requires MTEB with benchmark support (for example, mteb==1.38.9).")
    tasks = list(get_benchmark(name).tasks)
    if not tasks:
        raise ValueError(f"Benchmark {name!r} has no tasks.")
    return tasks


def main_worker(rank, args, task_queue, languages):
    os.environ['RANK'] = str(rank)
    # torch.distributed.init_process_group(backend="hccl",rank=rank)

    try:
        import torch_npu
        if torch.npu.is_available():  
            model = SentenceTransformer(args.model_name_or_path, trust_remote_code=args.trust_remote_code, truncate_dim=args.truncate_dim, device=f"npu:{rank}")
        elif torch.cuda.is_available():
            model = SentenceTransformer(args.model_name_or_path, trust_remote_code=args.trust_remote_code, truncate_dim=args.truncate_dim, device=f"cuda:{rank}")
        else:
            raise ValueError("No GPU available")
    except:
        model = SentenceTransformer(args.model_name_or_path, trust_remote_code=args.trust_remote_code, truncate_dim=args.truncate_dim, device=f"cuda:{rank}")
    
    model.max_seq_length = args.max_seq_length
    model.encode = functools.partial(model.encode, normalize_embeddings=True, batch_size=args.batch_size, show_progress_bar=True,)
    encoder = model
    benchmark_tasks = get_benchmark_tasks(args.benchmark) if args.benchmark else None
    use_legacy_adapter = model_encode is not None and benchmark_tasks is None
    if use_legacy_adapter:
        model = DRESModel(encoder)

    while True:
        try:
            item = task_queue.get_nowait()
        except Empty:
            break

        if benchmark_tasks is not None:
            # Keep the benchmark's task objects and their configured splits/subsets.
            tasks = [benchmark_tasks[item]]
            task = tasks[0].metadata.name
            eval_splits = None
        else:
            task = item
            tasks = get_tasks(tasks=[task], languages=languages)
            eval_splits = (["dev"] if task == "MSMARCO" else ["test"]) if args.eval_lang == "en" else None

        if args.use_instruct:
            instruct = get_task_instruct_by_task_name(task)
            if use_legacy_adapter:
                encoder.prompts[task] = instruct
            elif instruct and tasks:
                prompt_name = f"{task}-query" if tasks[0].metadata.type == "Retrieval" else task
                encoder.prompts[prompt_name] = instruct
            print(f"Running task: {task} with instruct: {instruct}")
        else:
            print(f"Running task: {task} without instruct")

        evaluation = MTEB(tasks=tasks)
        evaluation.run(model, output_folder=args.output_dir, eval_splits=eval_splits, encode_kwargs={'batch_size': args.batch_size}, verbosity=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name_or_path', default=None, type=str)
    parser.add_argument('--trust_remote_code', action="store_true")
    parser.add_argument('--use_instruct', action="store_true")
    parser.add_argument('--eval_lang', default="en", type=str)
    parser.add_argument('--benchmark', help="Use a registered MTEB benchmark instead of a language task list.")
    parser.add_argument('--batch_size', default=512, type=int)
    parser.add_argument('--max_seq_length', default=512, type=int)
    parser.add_argument('--truncate_dim', default=None, type=int)
    parser.add_argument('--master_port', default=12355, type=int)
    parser.add_argument('--output_dir', default=None, type=str)
    args = parser.parse_args()

    print(args)

    if args.benchmark:
        try:
            tasks = range(len(get_benchmark_tasks(args.benchmark)))
        except (ValueError, KeyError) as exc:
            parser.error(str(exc))
        languages = None
    elif args.eval_lang == "en":
        tasks = TASK_LIST_EN
        languages = ["en", "eng-Latn"]
    elif args.eval_lang == "zh":
        tasks = TASK_LIST_ZH
        languages = ["zh", "zh-CN", "cmn-Hans", "cmo-Hans"]
    elif args.eval_lang == "fr":
        tasks = TASK_LIST_FR
        languages = ["fr", "fra-Latn"]
    elif args.eval_lang == "pl":
        tasks = TASK_LIST_PL
        languages = ["pl", "pol-Latn"]
    elif args.eval_lang == "ru":
        tasks = TASK_LIST_RU
        languages = ["ru", "rus-Cyrl"]
    elif args.eval_lang in ("multilingual", "long"):
        module_name = f"tasks.{args.eval_lang}"
        try:
            module = import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name != module_name:
                raise
            parser.error(f"This checkout does not include {module_name}. Use --benchmark instead.")
        tasks = getattr(module, f"TASK_LIST_{args.eval_lang.upper()}")
        languages = None
    else:
        parser.error(f"Unsupported eval_lang: {args.eval_lang}")

    mp_manager = mp.Manager()
    task_queue = mp_manager.Queue()
    for task in tasks:
        task_queue.put(task)

    try:
        import torch_npu
        if torch.npu.is_available():  
            world_size = torch_npu.npu.device_count()
        elif torch.cuda.is_available():
            world_size = torch.cuda.device_count()
        else:
            raise ValueError("No GPU available")
    except:
        world_size = torch.cuda.device_count()

    if world_size < 1:
        parser.error("Evaluation requires at least one CUDA or NPU device.")

    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(args.master_port)
    os.environ['WORLD_SIZE'] = str(world_size)
    
    mp.spawn(main_worker, nprocs=world_size, args=(args, task_queue, languages), join=True)
