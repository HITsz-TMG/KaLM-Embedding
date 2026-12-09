<h1 align="center">KaLM-Embedding</h1>

<p align="center">
  <img src="./imgs/kalm_logo.jpg" alt="KaLM-Embedding logo" width="360">
</p>


<h4 align="center">

  [Overview](https://github.com/HITsz-TMG/KaLM-Embedding/tree/main?tab=readme-ov-file#sparkles-overview) | [Features](https://github.com/HITsz-TMG/KaLM-Embedding/tree/main?tab=readme-ov-file#zap-features) | [Usage](https://github.com/HITsz-TMG/KaLM-Embedding/tree/main?tab=readme-ov-file#computer-usage) | [Results](https://github.com/HITsz-TMG/KaLM-Embedding/tree/main?tab=readme-ov-file#mag-results) | [Acknowledgements](https://github.com/HITsz-TMG/KaLM-Embedding/tree/main?tab=readme-ov-file#loudspeaker-acknowledgements) | [Citation](https://github.com/HITsz-TMG/KaLM-Embedding/tree/main?tab=readme-ov-file#link-citation) | [Contact](https://github.com/HITsz-TMG/KaLM-Embedding/tree/main?tab=readme-ov-file#email-contact) | [License](https://github.com/HITsz-TMG/KaLM-Embedding/tree/main?tab=readme-ov-file#scroll-license)

</h4>



## :sparkles: Overview

Training and evaluation code for the KaLM-Embedding family of multilingual text embedding models.

[Project homepage](https://kalm-embedding.github.io/) · [Hugging Face collection](https://huggingface.co/collections/KaLM-Embedding/lychee-kalm-embedding)

### Models

| Release | Hugging Face checkpoints |
| --- | --- |
| KaLM-Embedding-Gemma3-12B-2511 | [Gemma3-12B](https://huggingface.co/tencent/KaLM-Embedding-Gemma3-12B-2511) |
| KaLM-Embedding-V2.5 | [Mini Instruct](https://huggingface.co/KaLM-Embedding/KaLM-embedding-multilingual-mini-instruct-v2.5) |
| KaLM-Embedding-V2 | [Mini Instruct](https://huggingface.co/HIT-TMG/KaLM-embedding-multilingual-mini-instruct-v2) |
| KaLM-Embedding-V1.5 | [Mini Instruct](https://huggingface.co/HIT-TMG/KaLM-embedding-multilingual-mini-instruct-v1.5) · [GGUF](https://huggingface.co/HIT-TMG/KaLM-embedding-multilingual-mini-instruct-v1.5-GGUF) |
| KaLM-Embedding-V1 | [Mini](https://huggingface.co/HIT-TMG/KaLM-embedding-multilingual-mini-v1) · [Mini Instruct](https://huggingface.co/HIT-TMG/KaLM-embedding-multilingual-mini-instruct-v1) · [Instruct GGUF](https://huggingface.co/HIT-TMG/KaLM-embedding-multilingual-mini-instruct-v1-GGUF) |
| Unsupervised checkpoint | [Mini Unsupervised](https://huggingface.co/HIT-TMG/KaLM-embedding-multilingual-mini-unsupervised) |

### Datasets

| Use | Hugging Face dataset |
| --- | --- |
| Pretraining | [KaLM-embedding-pretrain-data](https://huggingface.co/datasets/HIT-TMG/KaLM-embedding-pretrain-data) |
| Fine-tuning | [KaLM-embedding-finetuning-data](https://huggingface.co/datasets/KaLM-Embedding/KaLM-embedding-finetuning-data) |
| French fine-tuning | [KaLM-embedding-finetuning-data-french](https://huggingface.co/datasets/KaLM-Embedding/KaLM-embedding-finetuning-data-french) |
| Spanish fine-tuning | [KaLM-embedding-finetuning-data-spanish](https://huggingface.co/datasets/KaLM-Embedding/KaLM-embedding-finetuning-data-spanish) |
| JevEmbed data | [JevEmbed-Data](https://huggingface.co/datasets/HIT-TMG/JevEmbed-Data) |
| JevEmbed data (V2) | [JevEmbed-Data-V2](https://huggingface.co/datasets/HIT-TMG/JevEmbed-Data-V2) |
| Evaluation benchmark | [LMEB: Long-horizon Memory Embedding Benchmark](https://huggingface.co/datasets/KaLM-Embedding/LMEB) |

### Technical reports

- [KaLM-Embedding-V2: Superior Training Techniques and Data Inspire A Versatile Embedding Model](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6082359ffba504842a41da0d6a3cffe2-Abstract-Conference.html) (ICLR 2026) · [arXiv](https://arxiv.org/abs/2506.20923)
- [KaLM-Embedding: Superior Training Data Brings A Stronger Embedding Model](https://arxiv.org/abs/2501.01028)

## :zap: Features

### KaLM-Embedding V1

- **Two-stage training** adapts Qwen2-0.5B to multilingual text embedding through weakly supervised pretraining followed by supervised fine-tuning.
- **Persona-based synthetic data** uses diverse personas to generate training examples beyond the collected datasets.
- **Ranking consistency filtering** removes query–positive pairs whose labeled positive falls outside the top *k* during hard-negative mining.
- **Semi-homogeneous batching** mixes same-task and randomly sampled examples. The paper studies this trade-off, but the final V1 model does not use it.

### KaLM-Embedding V2 and V2.5

- **Broader supervision** combines task-specific instructions with example-based labeling for classification and clustering.
- **Focal-style reweighting** gives difficult examples more weight during training.
- **Online hard-negative mixing** creates additional hard negatives by mixing existing ones in embedding space.
- **Bidirectional attention and mean pooling** use context from both directions and combine token representations into one text embedding.
- **Contrastive distillation** matches the student’s similarity distribution to soft scores from strong teacher models using KL divergence.

Both papers use **Matryoshka representation learning** to support shorter vector prefixes from the same model, trading off vector size and embedding quality. This repository also includes asynchronous multi-GPU MTEB evaluation.


## :computer: Usage

### :rainbow: Environment:

```
conda env create -f environment.yaml
conda activate kalm
```


### :pick: Hard-negative Mining (with Filtering):
```
bash ./scripts/hn_mine.sh
```
You can customize the `filter_topk` parameter to set the threshold of ranking consistency filtering.


### :fire: Training:
```
bash ./scipts/train.sh
```

**Contrastive distillation.** Set the student model, training data, and launch settings in `scipts/train.sh`, then run `bash ./scipts/train_distillation.sh`. It reuses the focal launcher with `--use_kl True --lambda_w 0.3 --temperature 0.05`. The loss is `lambda_w * CL + (1 - lambda_w) * KL`, with default weights of 0.3 for CL and 0.7 for KL.

For full distillation, pass unscaled `teacher_scores` in a custom training batch for every query–passage pair, **including in-batch hard negatives**. If sampling or shuffling changes the candidate pool, scores may need to be computed online after assembling the batch. Use one row per local query and one column per in-batch passage, in the student's passage order (rank order when gathering across devices). Temperature is applied to both student and teacher scores.

You can also use a strong teacher model to compute query and passage embeddings online, then use their pairwise similarities as `teacher_scores`.

The launcher reads offline JSONL with one `teacher_scores` value for each `pos` then `neg` passage. Sampling keeps scores aligned. This option distills only the sampled group, while CL can still use in-batch negatives.

### :bar_chart: Evaluation:
We have provided a code for evaluating MTEB using multiple GPUs, which allocates each task from the task set to a single GPU in a queue-based manner, thereby enhancing evaluation efficiency.
```
bash ./scipts/eval_mteb.sh
```

For MTEB (eng, v2), use an evaluation environment with `mteb==1.38.9`. The launcher uses the registered benchmark and its official splits and subsets.

```bash
python -m pip install 'mteb==1.38.9'
bash ./scipts/eval_mteb_eng_v2.sh \
    --model_name_or_path ./path/to/checkpoint \
    --output_dir ./results/mteb-eng-v2
```

## :mag: Results

### Overall results on MTEB (cmn, v1) and MTEB (eng, v1).
![Table 2. Overall Chinese and English MTEB results](./imgs/overall.jpg)

### Detailed model performance on MTEB (cmn, v1).
![Table 3. Detailed Chinese MTEB results](./imgs/mteb_cmn.jpg)

### Detailed model performance on MTEB (eng, v1).
![Table 4. Detailed English MTEB results](./imgs/mteb_eng.jpg)

### Detailed model performance on MTEB (eng, v2).
![Table 12. Detailed MTEB (eng, v2) results](./imgs/mteb_eng_v2.jpg)


## :loudspeaker: Acknowledgements

Specifically, our training code was forked from [FlagOpen/FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding/tree/1.1/FlagEmbedding/baai_general_embedding/finetune). We have made modifications to suit our specific needs, but the core functionality and structure are derived from their excellent work.
Please check out their repository for more details!



## :link: Citation
If you find our models or datasets useful, please consider starring this repository and citing our work.
```bibtex
@inproceedings{zhao2026kalmembeddingv2,
      title={{KaLM-Embedding-V2}: Superior Training Techniques and Data Inspire A Versatile Embedding Model},
      author={Xinping Zhao and Xinshuo Hu and Zifei Shan and Shouzheng Huang and Yao Zhou and Xin Zhang and Zetian Sun and Zhenyu Liu and Dongfang Li and Xinyuan Wei and Youcheng Pan and Yang Xiang and Meishan Zhang and Haofen Wang and Jun Yu and Baotian Hu and Min Zhang},
      booktitle={International Conference on Learning Representations},
      year={2026},
      url={https://proceedings.iclr.cc/paper_files/paper/2026/hash/6082359ffba504842a41da0d6a3cffe2-Abstract-Conference.html}
}

@misc{hu2025kalmembedding,
  title={KaLM-Embedding: Superior Training Data Brings A Stronger Embedding Model}, 
  author={Xinshuo Hu and Zifei Shan and Xinping Zhao and Zetian Sun and Zhenyu Liu and Dongfang Li and Shaolin Ye and Xinyuan Wei and Qian Chen and Baotian Hu and Haofen Wang and Jun Yu and Min Zhang},
  year={2025},
  eprint={2501.01028},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2501.01028}, 
}
```


## :email: Contact

If you encounter any issue, feel free to contact us via email at [zhaoxinping.cn@gmail.com](mailto:zhaoxinping.cn@gmail.com) or [yanshek.woo@gmail.com](mailto:yanshek.woo@gmail.com).

## :scroll: License

This repository respects to MIT license.
