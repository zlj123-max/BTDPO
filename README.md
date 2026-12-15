# BTDPO
This repository contains data and code for the paper: [Belief-conditioned Token-level Distributional Preference Optimization for Pluralistic Alignment]. 



# Data Synthesis
1. Dataset Statistics of Controllable Opinion Generation: The number following the country name is the sum of questions in GlobalOpinionQA used to generate dialogues.

| Split  | [United States (469) Small](https://huggingface.co/datasets/Binwei01/mmoqa_usa) | [United States (469) Large](https://huggingface.co/datasets/Binwei01/mmoqa_usa_large) | [Pakistan (219) Small](https://huggingface.co/datasets/Binwei01/mmoqa_pk) | [Pakistan (219) Large](https://huggingface.co/datasets/Binwei01/mmoqa_pk_large) | [S. Africa (162) Small](https://huggingface.co/datasets/Binwei01/mmoqa_sa) | [S. Africa (162) Large](https://huggingface.co/datasets/Binwei01/mmoqa_sa_large) |
|--------|----------------------------|----------------------------|----------------------|----------------------|----------------------|----------------------|
| Train  | 14,321                     | 176,905                    | 6,684                | 80,364               | 4,960                | 54,896               |
| Eval   | 1,843                      | 22,166                     | 860                  | 10,070               | 636                  | 6,878                |
| Test   | 1,843                      | 22,199                     | 876                  | 10,086               | 648                  | 6,890                |


2. Dataset Statistics of Controllable Review Generation: The data is from [Amazon Movie Review](https://snap.stanford.edu/data/web-Movies.html).

| Split  | [Small](https://huggingface.co/datasets/Binwei01/movie_review)  | [Large](https://huggingface.co/datasets/Binwei01/movie_review_large)  |
|--------|--------|--------|
| **Train** | 13,825 | 73,804 |
| **Eval**  | 1,657  | 9,155  |
| **Test**  | 2,406  | 10,114 |




# Training Process
The training has two steps: 1. supervised finetuning (SFT); 2. preference learning by DPO，GDPO or BTDPO.
## 1. Set up the experiment
``pip install -r requirements.txt``


## 2. SFT Training
Please set parameters of model, dataset and output_dir as necessary.  If you would like use your own dataset, please implement your dataset preprocessing method in ``preference_datasets.py``. 

``bash train_scripts/gpt2-large/my_run_training_sft_gpt2-large.sh``


## 3. DPO Training
Please set parameters of model, dataset, **sft_model_path** and output_dir as needed.

``bash train_scripts/gpt2-large/my_run_training_dpo_gpt2-large.sh``


## 4. GDPO Training
Please set parameters of model, dataset, **sft_model_path** and output_dir as needed.

``bash train_scripts/gpt2-large/my_run_training_gdpo_gpt2-large.sh``


## 5. BTDPO Training
Please set parameters of model, dataset, **sft_model_path** and output_dir as needed.

``bash train_scripts/gpt2-large/my_run_training_btdpo_gpt2-large.sh``


# Evaluation
Please set parameters of model, dataset, and output_dir as needed.

``bash inference_scripts/gpt2-large/my_run_inference_btdpo_gpt2-large.sh``


Get evaluation results

``bash  evaluation_scripts/run_evaluate_RS.sh``


Specifically, for the evaluation of Belief-Preference Consistency, we use gpt-4o for the evaluation, you should set your own API keys for the API calls. For the evaluation, please run

``bash evaluation_scripts/run_evaluate_BPC.sh``



