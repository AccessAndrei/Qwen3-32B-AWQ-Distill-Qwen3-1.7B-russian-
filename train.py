import argparse
import torch
from clearml import Task
from trl import GKDTrainer

from .config import get_training_args
from .data import DatasetProcessor
from .models import ModelFactory
from .metrics import MetricsEvaluator


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Knowledge‑distillation trainer")
    parser.add_argument("--dataset", required=True, help="HF dataset name or local path")
    parser.add_argument("--student_model", required=True, help="Student model id/path")
    parser.add_argument("--teacher_model", required=True, help="Teacher model id/path")
    parser.add_argument("--output_dir", default="./outputs", help="Where to save checkpoints")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    task = Task.init(
        project_name="nsu_studcamp",
        task_name="gkd-qwen-ds-run",
        task_type=Task.TaskTypes.training,
    )
    logger = task.get_logger()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    factory = ModelFactory(
        student_model_name=args.student_model,
        teacher_model_name=args.teacher_model,
        device=device,
    )

    tokenizer = factory.build_tokenizer()
    student = factory.build_student()
    teacher = factory.build_teacher()

    processor = DatasetProcessor(args.dataset)
    train_ds, eval_ds = processor.prepare(tokenizer)

    metrics = MetricsEvaluator(tokenizer, logger)
    training_args = get_training_args(output_dir=args.output_dir)
    task.connect(training_args)

    trainer = GKDTrainer(
        model=student,
        teacher_model=teacher,
        args=training_args,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=metrics,
    )

    trainer.train()


if __name__ == "__main__":
    main()
