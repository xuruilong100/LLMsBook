@echo off
python train_lora_llama.py --train_args_json ./llama2-7B_LoRA.json  ^
                           --train_data_path ../data/train-small.jsonl  ^
                           --eval_data_path ../data/dev.jsonl  ^
                           --model_name_or_path ../model/Llama2-Chinese-7b-Chat-ms  ^
                           --seed 42  ^
                           --max_input_length 256  ^
                           --max_output_length 128  ^
                           --lora_rank 4  ^
                           --lora_dim 8
pause