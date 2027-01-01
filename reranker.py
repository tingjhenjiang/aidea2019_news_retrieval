from typing import List, Optional, Sequence
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
DEFAULT_STANCE_INSTRUCTION = (
    "Given a query specifying a controversial topic and a stance, "
    "judge whether the news article is relevant to the topic and aligns with the specified stance."
)


class Qwen3Reranker:
    """
    Stage-2 cross-encoder reranker backed by Qwen/Qwen3-Reranker-0.6B.

    The model is a causal LM that judges relevance by comparing the final-token
    logits of "yes" and "no" under a structured <Instruct>/<Query>/<Document>
    prompt template.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        instruction: str = DEFAULT_STANCE_INSTRUCTION,
        max_length: int = 8192,
        batch_size: int = 8,
        device: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
    ):
        self.model_name = model_name
        self.instruction = instruction
        self.max_length = max_length
        self.batch_size = batch_size

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if torch_dtype is None:
            self.torch_dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        else:
            self.torch_dtype = torch_dtype

        # Left padding is required so that position -1 always holds the last real token.
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=self.torch_dtype,
        ).to(self.device)
        self.model.eval()

        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")

        self.prefix = (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query "
            'and the Instruct provided. Note that the answer can only be "yes" or "no".'
            "<|im_end|>\n"
            "<|im_start|>user\n"
        )
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = self.tokenizer.encode(self.prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(self.suffix, add_special_tokens=False)

    def format_instruction(
        self,
        query: str,
        doc: str,
        instruction: Optional[str] = None,
    ) -> str:
        active_instruction = self.instruction if instruction is None else instruction
        return f"<Instruct>: {active_instruction}\n<Query>: {query}\n<Document>: {doc}"

    def _process_inputs(self, pairs: Sequence[str]):
        max_body_len = max(1, self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens))
        inputs = self.tokenizer(
            list(pairs),
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=max_body_len,
        )
        for i, ids in enumerate(inputs["input_ids"]):
            inputs["input_ids"][i] = self.prefix_tokens + ids + self.suffix_tokens
        inputs = self.tokenizer.pad(
            inputs,
            padding=True,
            return_tensors="pt",
            max_length=self.max_length,
        )
        for key in inputs:
            inputs[key] = inputs[key].to(self.device)
        return inputs

    @torch.no_grad()
    def _compute_logits_scores(self, inputs) -> List[float]:
        outputs = self.model(**inputs)
        batch_logits = outputs.logits[:, -1, :]
        true_vector = batch_logits[:, self.token_true_id]
        false_vector = batch_logits[:, self.token_false_id]
        stacked = torch.stack([false_vector, true_vector], dim=1)
        log_probs = torch.nn.functional.log_softmax(stacked, dim=1)
        scores = log_probs[:, 1].exp().detach().cpu().tolist()
        return scores

    def score_pairs(
        self,
        query: str,
        documents: Sequence[str],
        instruction: Optional[str] = None,
        batch_size: Optional[int] = None,
    ) -> List[float]:
        if len(documents) == 0:
            return []
        bs = self.batch_size if batch_size is None else batch_size
        pairs = [self.format_instruction(query=query, doc=doc, instruction=instruction) for doc in documents]
        all_scores: List[float] = []
        for start in range(0, len(pairs), bs):
            batch_pairs = pairs[start:start + bs]
            inputs = self._process_inputs(batch_pairs)
            all_scores.extend(self._compute_logits_scores(inputs))
        return all_scores

    def rerank(
        self,
        query: str,
        candidate_df: pd.DataFrame,
        text_col: str = "News_FullTitleContent",
        top_k: Optional[int] = None,
        instruction: Optional[str] = None,
        batch_size: Optional[int] = None,
        score_col: str = "rerank_score",
    ) -> pd.DataFrame:
        """
        Rerank candidate news articles produced by stage-1 retrieval/initial ranking.

        Returns a copy of candidate_df sorted descending by `score_col`.
        """
        result_df = candidate_df.copy()
        if result_df.empty:
            result_df[score_col] = pd.Series(dtype=float)
            return result_df

        if text_col not in result_df.columns:
            raise ValueError(f"Column '{text_col}' not found in candidate_df.")

        documents = result_df[text_col].fillna("").astype(str).tolist()
        scores = self.score_pairs(
            query=query,
            documents=documents,
            instruction=instruction,
            batch_size=batch_size,
        )
        result_df[score_col] = np.asarray(scores, dtype=float)
        result_df = result_df.sort_values(by=score_col, ascending=False).reset_index(drop=True)
        if top_k is not None:
            result_df = result_df.head(top_k).reset_index(drop=True)
        return result_df
