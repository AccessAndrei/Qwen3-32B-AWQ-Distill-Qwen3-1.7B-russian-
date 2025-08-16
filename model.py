import torch
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM


class AWQTeacherWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.inference_mode()
    def forward(self, *args, **kwargs):
        kwargs["use_cache"] = False
        out = self.model(*args, **kwargs)
        out.logits = out.logits.to(torch.bfloat16)
        return out


class ModelFactory:
    def __init__(
        self,
        student_model_name: str,
        teacher_model_name: str,
        device: str | torch.device | None = None,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.student_model_name = student_model_name
        self.teacher_model_name = teacher_model_name
        self.device = device

    def build_tokenizer(self) -> AutoTokenizer:
        return AutoTokenizer.from_pretrained(self.student_model_name, use_fast=False)

    def build_student(self):
        return AutoModelForCausalLM.from_pretrained(
            self.student_model_name,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16,
            device_map=self.device,
        )

    def build_teacher(self):
        teacher_ref = AutoModelForCausalLM.from_pretrained(
            self.teacher_model_name,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.float16,
            device_map=self.device,
        )
        return AWQTeacherWrapper(teacher_ref)
