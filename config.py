from trl import GKDConfig


def get_training_args(output_dir: str = "./outputs") -> GKDConfig:

    return GKDConfig(
        # distillation hyper‑params
        output_dir=output_dir,
        lmbda=1.0,
        beta=1.0,
        seq_kd=False,
        temperature=0.1,
        # optimisation
        per_device_train_batch_size=6,
        gradient_accumulation_steps=4,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=3e-4,
        optim="paged_adamw_8bit",
        lr_scheduler_type="linear",
        warmup_steps=3,
        # behaviour
        disable_dropout=True,
        packing=False,
        completion_only_loss=True,
        max_seq_length=1024,
        max_new_tokens=512,
        num_train_epochs=1,
        # logging
        logging_steps=5,
        logging_dir="./logs",
        report_to="none",
        run_name="gkd-qwen-ds",
        # checkpoints
        save_strategy="steps",
        save_steps=100,
        remove_unused_columns=False,
        push_to_hub=False,
        # evaluation disabled by default
        eval_strategy="steps",
    )
