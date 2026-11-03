# Downloading data:

import os
import pprint
os.environ['KAGGLE_USERNAME'] = "joaquinpenuelaparra" # TODO: Verify in Settings
os.environ['KAGGLE_API_TOKEN'] = "KGAT_84bebbb8b8d75069e0f81e79ac508981" # TODO: Add Access Token (must be the new token starting with "KGAT_")

# The new API token starts with KGAT_. The 32-character key in an older kaggle.json does not work here.
os.environ['KAGGLE_API_TOKEN'] = os.environ['KAGGLE_API_TOKEN'].strip()
assert os.environ['KAGGLE_API_TOKEN'].startswith("KGAT_"), "Use the API token that starts with KGAT_ (Kaggle Profile → Settings → Generate New Token)"

# Verify
import kaggle
api = kaggle.api  # Already authenticated on import
api.competitions_list_cli()

data_dir = os.path.join("/ix1/jmendoza-arenas/jop204/", "hw3p2-data", "hw3p2_data")
needed = ["train-clean-100", "dev-clean", "test-clean"]

if not all(os.path.isdir(os.path.join(data_dir, d)) for d in needed):
    api.dataset_download_files(
        "cmu11785/f26-hw3p2-data",
        path="/ix1/jmendoza-arenas/jop204/",
        unzip=True
    )
else:
    print("Dataset already in /ix1/jmendoza-arenas/jop204/, skipping download")
    
print(os.getcwd())

import os

data_path = "/local/hw3p2-data/hw3p2_data" # this is the path of the dataset on your node
# data_path = "hw3p2-data/hw3p2_data" # MSI

print("Files in your hw3p2 dataset:", os.listdir(data_path))

# Imports

# from hw3lib.data import (
#     H3Tokenizer,
#     ASRDataset,
#     verify_dataloader
# )
# from hw3lib.model import (
#     EncoderDecoderTransformer
# )
# from hw3lib.utils import (
#     create_scheduler,
#     create_optimizer
# )

# from hw3lib.trainers import (
#     ASRTrainer,
#     ProgressiveTrainer
# )
# from torch.utils.data import DataLoader
# import yaml
# import gc
# import torch
# from torchinfo import summary
# import os
# import json
# import wandb
# import pandas as pd
# device = "cuda" if torch.cuda.is_available() else "cpu"

# # Config

# with open('config_3.yaml', 'r') as file:
#     config = yaml.safe_load(file)

# # Tokenizer

# Tokenizer = H3Tokenizer(
# token_map  = config['tokenization']['token_map'],
# token_type = config['tokenization']['token_type']
# )

# # Datasets

# train_dataset = ASRDataset(
#     partition=config['data']['train_partition'],
#     config=config['data'],
#     tokenizer=Tokenizer,
#     isTrainPartition=True,
#     global_stats=None  # Will compute stats from training data
# )

# global_stats = None
# if config['data']['norm'] == 'global_mvn':
#     global_stats = (train_dataset.global_mean, train_dataset.global_std)
#     print(f"Global stats computed from training set.")

# val_dataset = ASRDataset(
#     partition=config['data']['val_partition'],
#     config=config['data'],
#     tokenizer=Tokenizer,
#     isTrainPartition=False,
#     global_stats=global_stats
# )

# test_dataset = ASRDataset(
#     partition=config['data']['test_partition'],
#     config=config['data'],
#     tokenizer=Tokenizer,
#     isTrainPartition=False,
#     global_stats=global_stats
# )

# gc.collect()

# # Dataloaders

# train_loader    = DataLoader(
#     dataset     = train_dataset,
#     batch_size  = config['data']['batch_size'],
#     shuffle     = True,
#     num_workers = config['data']['NUM_WORKERS'] if device == 'cuda' else 0,
#     pin_memory  = True,
#     collate_fn  = train_dataset.collate_fn
# )

# val_loader      = DataLoader(
#     dataset     = val_dataset,
#     batch_size  = config['data']['batch_size'],
#     shuffle     = False,
#     num_workers = config['data']['NUM_WORKERS'] if device == 'cuda' else 0,
#     pin_memory  = True,
#     collate_fn  = val_dataset.collate_fn
# )

# test_loader     = DataLoader(
#     dataset     = test_dataset,
#     batch_size  = config['data']['batch_size'],
#     shuffle     = False,
#     num_workers = config['data']['NUM_WORKERS'] if device == 'cuda' else 0,
#     pin_memory  = True,
#     collate_fn  = test_dataset.collate_fn
# )

# gc.collect()

# # max length

# max_feat_len       = max(train_dataset.feat_max_len, val_dataset.feat_max_len, test_dataset.feat_max_len)
# max_transcript_len = max(train_dataset.text_max_len, val_dataset.text_max_len, test_dataset.text_max_len)
# max_len            = max(max_feat_len, max_transcript_len)

# print("="*50)
# print(f"{'Max Feature Length':<30} : {max_feat_len}")
# print(f"{'Max Transcript Length':<30} : {max_transcript_len}")
# print(f"{'Overall Max Length':<30} : {max_len}")
# print("="*50)

# # Wandb + Training

# wandb.login(key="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") #start with "wandb_"

# model_config = config['model'].copy()
# model_config.update({
#     'input_dim': config['data']['num_feats'],
#     'max_len': max_len,
#     'num_classes': Tokenizer.vocab_size
# })

# model = EncoderDecoderTransformer(**model_config)

# # Get some inputs from the train dataloader
# for batch in train_loader:
#     padded_feats, padded_shifted, padded_golden, feat_lengths, transcript_lengths = batch
#     break

# total_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
# assert total_param < 30_000_000, f"Total trainable parameters ({total_param}) exceeds 30 million."

# model_stats = summary(model, input_data=[padded_feats, padded_shifted, feat_lengths, transcript_lengths])
# print(model_stats)

# trainer = ASRTrainer(
#     model=model,
#     tokenizer=Tokenizer,
#     config=config,
#     run_name=config["Name"],
#     config_file="config.yaml",
#     device=device
# )

# trainer.optimizer = create_optimizer(
#     model=model,
#     opt_config=config['optimizer']
# )

# # test_scheduler = create_scheduler(
# #     optimizer=trainer.optimizer,
# #     scheduler_config=config['scheduler'],
# #     train_loader=train_loader,
# #     gradient_accumulation_steps=config['training']['gradient_accumulation_steps']
# # )

# trainer.scheduler = create_scheduler(
#     optimizer=trainer.optimizer,
#     scheduler_config=config['scheduler'],
#     train_loader=train_loader,
#     gradient_accumulation_steps=config['training']['gradient_accumulation_steps']
# )

# ckpt = f"expts/{config['Name']}/checkpoints/checkpoint-last-epoch-model.pth"
# resume = os.path.isfile(ckpt)

# if not resume:
#     config['training']['wandb_run_id'] = "none"   # fresh run, new W&B run
# print("=" * 50)
# print("RESUMING from checkpoint" if resume else "NO CHECKPOINT FOUND -> starting from scratch")
# print("=" * 50)

# total_epochs = config['scheduler']['cosine']['T_max'] + config['scheduler']['warmup']['epochs']

# if resume:
#     trainer.load_checkpoint(ckpt)

# remaining = total_epochs - trainer.current_epoch   # equals total_epochs when current_epoch is 0
# print(f"Starting at epoch {trainer.current_epoch}; training {remaining} more to reach {total_epochs}")

# trainer.train(train_loader, val_loader, epochs=remaining)

# trainer.load_checkpoint(trainer.best_model_path)    # use the best epoch for inference

# # Kaggle submission

# KAGGLE_WANDB_RUN_OVERRIDE = None

# # DO NOT CHANGE ================================

# # Clear results from any previous inference attempt.
# KAGGLE_SUBMISSION_MESSAGE = None
# results_df = None

# # Check provenance before running inference.
# KAGGLE_SUBMISSION_MESSAGE = trainer.build_kaggle_submission_message(
#     homework_tag="HW3P2",
#     manual_wandb_run=KAGGLE_WANDB_RUN_OVERRIDE,
# )
# # ===============================================
 
# # Define the recognition config: Greedy search
# recognition_config = {
#     'num_batches': None,
#     'temperature': 1.0,
#     'repeat_penalty': 1.0,
#     'beam_width': 5, # Beam width of 1 reverts to greedy
# }

# # Recognize with the config above
# config_name = "test"
# print(f"Evaluating with {config_name} config")
# results = trainer.recognize(test_loader, recognition_config, config_name=config_name, max_length=max_transcript_len)

# # Calculate metrics on full batch
# generated = [r['generated'] for r in results]
# results_df = pd.DataFrame(
#     {
#         'id': range(len(generated)),
#         'transcription': generated,
#     }
# )

# print("Kaggle submission tracking:")
# print(KAGGLE_SUBMISSION_MESSAGE)

# # Cleanup (will end the active W&B run. To train again, create a new trainer first)
# trainer.cleanup()

# # DO NOT CHANGE
# if (
#     globals().get("results_df") is None
#     or not globals().get("KAGGLE_SUBMISSION_MESSAGE")
# ):
#     raise RuntimeError("Run the inference cell successfully before submitting.")

# results_df.to_csv("results.csv", index=False)

# api.competition_submit(
#     file_name="results.csv",
#     message=KAGGLE_SUBMISSION_MESSAGE,
#     competition="f-26-hw-3-p-2-student-competition",
# )