<h1 align="center">HintFork</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.09090"><img src="https://img.shields.io/badge/arXiv-2612.09090-red?logo=arxiv" alt="arXiv 2612.09090"></a>
  <a href="https://www.alphaxiv.org/abs/2612.hintforkv2"><img src="https://img.shields.io/badge/alphaXiv-Paper-blue?logo=alphaxiv" alt="Paper on alphaXiv"></a>
  <a href="https://huggingface.co/datasets/seekerhuang/hintfork-dataset"><img src="https://img.shields.io/badge/HF_Data-HintFork-FF9D00?logo=huggingface" alt="Hugging Face Data"></a>
  <a href="https://huggingface.co/seekerhuang/hintfork"><img src="https://img.shields.io/badge/HF_Model-HintFork-FFD21E?logo=huggingface" alt="Hugging Face Model"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green" alt="Apache 2.0 License"></a>
</p>

**HintFork turns a teacher's hint into a testable hypothesis.** At a prefix written by the student, a teacher with extra visual premises proposes a short next step. The student samples answers that begin with that step and answers drawn from all other continuations. The reward difference tells the student whether the step helped. At inference, the student reasons from the image and question alone.

## Pipeline

![HintFork training step from the student prefix and the teacher proposal to branch sampling and the policy gradient](assets/training-pipeline.png)

## Release plan

We will release in stages.

- **V1.** Inference and benchmark scoring for the Geometry3K and MMK12 adapters, with ID and OOD input preparation.

With further tuning, we achieved better results than reported in the paper.

## Quick start

Use Linux with Python 3.11 and CUDA. Install the reference PyTorch build and the package.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Hugging Face access is required to download the adapters trained on Geometry3K (`geo`) and MMK12 (`mmk`), as well as the ID evaluation data. `download --data` installs the ID questions, images, and reference answers.

```bash
hf auth login
python -m hintfork download --model ./models/Qwen2.5-VL-7B-Instruct
python -m hintfork download --adapter geo --output ./adapters
python -m hintfork download --data ./data
./scripts/infer_8gpu.sh --dataset geo --split id --data ./data \
  --model ./models/Qwen2.5-VL-7B-Instruct --adapter ./adapters/geo/adapters.pt \
  --output ./outputs/geo-id
python -m hintfork score --dataset geo --split id --data ./data \
  --responses ./outputs/geo-id/responses.jsonl --output ./outputs/geo-id/scores
```

Use `--gpus 0` for one GPU or a list such as `--gpus 0,1,2,3` for multiple GPUs. Indices follow the order of GPUs visible to the process.

```bash
python -m hintfork infer --gpus 0 --dataset geo --split id --data ./data \
  --model ./models/Qwen2.5-VL-7B-Instruct --adapter ./adapters/geo/adapters.pt \
  --output ./outputs/geo-id-single
```

For MMK12, download `--adapter mmk` and use `--dataset mmk` with `./adapters/mmk/adapters.pt` and a separate output directory.

## OOD inference and scoring

Prepare the MathVerse, MathVista, MathVision, WeMath, and HallusionBench inputs from the [NoisyRollout evaluation bundle](https://huggingface.co/datasets/xyliu6/noisyrollout_evaluation_data/resolve/532a0779d23fd65c0fd4bbaadbafce76ba548b46/eval_data.zip?download=true).

```bash
hf download xyliu6/noisyrollout_evaluation_data eval_data.zip --repo-type dataset \
  --revision 532a0779d23fd65c0fd4bbaadbafce76ba548b46 --local-dir ./ood_source
python -m zipfile -e ./ood_source/eval_data.zip ./ood_source/data
python -m hintfork prepare-ood --source ./ood_source/data --data ./data
./scripts/infer_8gpu.sh --dataset geo --split ood --data ./data \
  --model ./models/Qwen2.5-VL-7B-Instruct --adapter ./adapters/geo/adapters.pt \
  --output ./outputs/geo-ood
python -m hintfork score --dataset geo --split ood --data ./data \
  --responses ./outputs/geo-ood/responses.jsonl --output ./outputs/geo-ood/scores
```

Scores are written to `scores/result.json`. The OOD mean weights each of the five benchmarks equally and is computed once scoring is complete.

The default judge uses the OpenAI Responses API with `gpt-6-luna` and `reasoning.effort` set to `high`. For unresolved OOD answers, copy `.env.example` to `.env`, fill in `OPENAI_API_KEY`, then rerun the scoring command with `HINTFORK_API_ENV=./.env` and `--api`.

## Citation

If you find this paper or repository useful for your work, we’d appreciate it if you starred the repository ⭐ and cited the paper:

```bibtex
@misc{huang2026hinthypothesisteachingreasoning,
      title={Every Hint Is a Hypothesis: Teaching Reasoning Without Imitation}, 
      author={Tengjun Huang and Yijie Xu and Fuxiang Zhai and Hui Xiong},
      year={2026},
      eprint={2612.09090},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.09090}, 
}
```

## Acknowledgement

We thank the NoisyRollout team for releasing their evaluation code, which we used as a reference when developing HintFork's benchmark evaluation.

## License

[Apache 2.0](LICENSE).
