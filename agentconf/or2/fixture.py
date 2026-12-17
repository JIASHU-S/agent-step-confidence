"""Small invented episode set exercising the same checkpoint and training path as the pilot."""
import numpy as np

from ..openpool import Pool
from ..openrun import DATASETS
from .collection import Runtime
from .metrics import Layout
from .replay import align, encode


def examples(n=12):
    records, groups = {}, {}
    for ds in DATASETS:
        records[ds] = [dict(id=f"mock-{i}", question=f"Which lunar library serves crater {i}?",
                            answers=["West"]) for i in range(n)]
        groups[ds] = {r["id"]: f"g-{i // 2}" if ds == "musique" else r["id"]
                      for i, r in enumerate(records[ds])}
    layout = Layout(*(np.asarray(x) for x in zip(*[(ds, r["id"], groups[ds][r["id"]])
                     for ds in DATASETS for r in records[ds]])))
    return records, layout


class Fixture(Runtime):
    def greedy(self, state, prompt):
        i = int(state.qid.split("-")[1])
        if state.t > 2 or i == 0:
            return encode(self.tok, f" Done.\nAction {state.t}: Finish[West]")
        query = ("Lake", "Orchard")[(i + state.t) % 2]
        return encode(self.tok, f" Check.\nAction {state.t}: Search[{query}]")

    def sample(self, state, prefix):
        lead = "" if self.design == "A1" else f" Try again.\nAction {state.t}: Search["
        choices = ["Orchard]", "Lake]", "Maple]", "Maple]", "zzzzz]", "]"]
        if state.qid == "mock-2" and state.t == 1:
            choices = ["Lake]"] + ["]"] * 5
        return [align(self.tok, prefix, prefix.ids + encode(self.tok, lead + q)) for q in choices]


def fixture(design):
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    from ..openprompts import agent_messages

    torch.manual_seed(1)
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    corpus = [m["content"] for m in agent_messages("Moon")]
    t.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=900, special_tokens=["<eos>"],
                                            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<eos>", pad_token="<eos>")
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                 num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                 max_position_embeddings=4096, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)).eval()
    runtime = Fixture("mock", model, tok, (0, 1, 2), design, .7, 0)
    docs = [("Lake", "Moon quartz."), ("Maple", "West library."), ("Orchard", "East library.")]
    pool = Pool(docs)
    records, layout = examples()
    # One successful and one unsuccessful reference per question. Maple
    # supplies another valid positive when an earlier hit has been read.
    support = [pool.id_of(*docs[0]), pool.id_of(*docs[1])]
    return runtime, pool, support, records, layout
