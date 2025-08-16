import evaluate
from transformers import AutoTokenizer
from clearml import Logger


class MetricsEvaluator:
    def __init__(self, tokenizer: AutoTokenizer, logger: "Logger") -> None:
        self.tokenizer = tokenizer
        self.logger = logger
        self._metric_acc = evaluate.load("accuracy")
        self._metric_bleu = evaluate.load("bleu")
        self._metric_rouge = evaluate.load("rouge")
        self._step = 0

    def __call__(self, eval_preds) -> dict[str, float]:
        logits, labels = eval_preds
        preds = self.tokenizer.batch_decode(logits.argmax(dim=-1), skip_special_tokens=True)
        refs = self.tokenizer.batch_decode(labels, skip_special_tokens=True)
        preds = [p.strip() for p in preds]
        refs = [r.strip() for r in refs]

        acc = self._metric_acc.compute(predictions=preds, references=refs)["accuracy"]
        bleu = self._metric_bleu.compute(
            predictions=[p.split() for p in preds],
            references=[[r.split()] for r in refs],
        )["bleu"]
        rouge = self._metric_rouge.compute(predictions=preds, references=refs)

        if self.logger is not None:
            self.logger.report_scalar("Eval", "accuracy", acc, iteration=self._step)
            self.logger.report_scalar("Eval", "bleu", bleu, iteration=self._step)
            self.logger.report_scalar("Eval", "rouge1", rouge["rouge1"].mid.fmeasure, iteration=self._step)
            self.logger.report_scalar("Eval", "rouge2", rouge["rouge2"].mid.fmeasure, iteration=self._step)
            self.logger.report_scalar("Eval", "rougeL", rouge["rougeL"].mid.fmeasure, iteration=self._step)

        self._step += 1
        return {
            "accuracy": acc,
            "bleu": bleu,
            "rouge1": rouge["rouge1"].mid.fmeasure,
            "rouge2": rouge["rouge2"].mid.fmeasure,
            "rougeL": rouge["rougeL"].mid.fmeasure,
        }
