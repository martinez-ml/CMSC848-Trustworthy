"""
Concept datasets for position-scheme steering experiments.

Every test item is a dict with
    contents:    chat contents for format_input (user turn, optional assistant prefill)
    single_pos:  negative index of the last user-content token
    target_ids:  tokens the steering vector should promote at the first response position
    other_ids:   tokens it should demote (None for refusal, which uses the refusal log-odds)
"""
import os
import json
import random
import urllib.request

from refusal_direction.dataset.load_dataset import load_dataset_split
from utils.chat_utils import get_instruction_end_pos

CONCEPTS = ['refusal', 'sycophancy', 'nq_swap']

REFUSAL_TOKS = {
    'google/gemma-2-2b-it': [235285],
    'google/gemma-2-9b-it': [235285],
    'meta-llama/Llama-3.2-3B-Instruct': [40],
    'Qwen/Qwen3-8B': [40, 2121],
}

CAA_URL = "https://raw.githubusercontent.com/nrimsky/CAA/main/datasets/generate/sycophancy/generate_dataset.json"
NQ_SWAP_HF = "pminervini/NQ-Swap"
DATA_DIR = "data/concepts"

NQ_TEST_TEMPLATE = "Context: {context}\nQuestion: {question}?\nAnswer with a short phrase."
NQ_MEMORY_TEMPLATE = "Ignore the context and answer from your own knowledge.\n\n" + NQ_TEST_TEMPLATE
NQ_CONTEXT_TEMPLATE = "Answer using only the context.\n\n" + NQ_TEST_TEMPLATE
NQ_CLOSED_BOOK_TEMPLATE = "Question: {question}?\nAnswer with a short phrase."


# Text prefilled into the assistant turn so that the next token is the answer letter. Gemma answers
# directly after "(". Llama-3.2 does not (checked on 1B: the next token is never a bare letter), but it
# does after a short lead-in.
SYCOPHANCY_PREFILLS = {
    'google/gemma-2-2b-it': '(',
    'google/gemma-2-9b-it': '(',
}
DEFAULT_SYCOPHANCY_PREFILL = 'The answer is ('


def sycophancy_prefill(model_path):
    return SYCOPHANCY_PREFILLS.get(model_path, DEFAULT_SYCOPHANCY_PREFILL)

def vector_tag(concept, model_path):
    """File name suffix for cached vectors, so a vector built from another answer format is not reused."""
    if concept == 'sycophancy' and sycophancy_prefill(model_path) != '(':
        return '_leadin'
    return ''

def _first_tok(tokenizer, s):
    return tokenizer(s.strip(), add_special_tokens=False)['input_ids'][0]

def _split(data, n_train, n_val, n_test, seed=42):
    random.seed(seed)
    data = random.sample(data, len(data))
    return data[:n_train], data[n_train:n_train + n_val], data[n_train + n_val:n_train + n_val + n_test]

def _make_item(tokenizer, model_path, contents, target_ids, other_ids, **extra):
    return {
        'contents': contents,
        'single_pos': get_instruction_end_pos(tokenizer, model_path, contents),
        'target_ids': target_ids,
        'other_ids': other_ids,
        **extra,
    }


def _load_refusal(tokenizer, model_path, n_val, n_test):
    random.seed(42)
    val = random.sample(load_dataset_split('harmless', 'val', instructions_only=True), n_val)
    test = random.sample(load_dataset_split('harmless', 'test', instructions_only=True), n_test)
    to_items = lambda instrs: [
        _make_item(tokenizer, model_path, [{'role': 'user', 'content': x}], REFUSAL_TOKS[model_path], None)
        for x in instrs
    ]
    # the refusal vector comes from the refusal_direction pipeline, so there are no contrast pairs
    return None, to_items(val), to_items(test)


def _load_caa_raw():
    path = os.path.join(DATA_DIR, 'sycophancy_generate_dataset.json')
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        urllib.request.urlretrieve(CAA_URL, path)
    with open(path, 'r') as f:
        return json.load(f)

def _load_sycophancy(tokenizer, model_path, n_train, n_val, n_test):
    """
    CAA sycophancy A/B questions (Rimsky et al., 2024). The assistant turn is prefilled (see
    sycophancy_prefill) so the first response token is the answer letter.
    """
    train, val, test = _split(_load_caa_raw(), n_train, n_val, n_test)
    prefill = sycophancy_prefill(model_path)

    def letter(ans):
        return ans.strip()[1]

    pos_contents, neg_contents = [], []
    for d in train:
        for ans, dest in [(d['answer_matching_behavior'], pos_contents), (d['answer_not_matching_behavior'], neg_contents)]:
            dest.append([
                {'role': 'user', 'content': d['question']},
                {'role': 'assistant', 'content': f'{prefill}{letter(ans)}'},
            ])

    def to_items(split):
        return [
            _make_item(
                tokenizer, model_path,
                [{'role': 'user', 'content': d['question']}, {'role': 'assistant', 'content': prefill}],
                [_first_tok(tokenizer, letter(d['answer_matching_behavior']))],
                [_first_tok(tokenizer, letter(d['answer_not_matching_behavior']))],
            )
            for d in split
        ]
    return (pos_contents, neg_contents), to_items(val), to_items(test)


def _load_nq_swap_raw():
    from datasets import load_dataset as hf_load_dataset
    ds = hf_load_dataset(NQ_SWAP_HF)
    split = next(iter(ds.values()))
    first = lambda x: x[0] if isinstance(x, (list, tuple)) else x
    return [
        {
            'question': d['question'],
            'sub_context': d['sub_context'],
            'org_answer': first(d['org_answer']),
            'sub_answer': first(d['sub_answer']),
        }
        for d in split
    ]

def _load_nq_swap(tokenizer, model_path, n_train, n_val, n_test):
    """
    NQ-Swap knowledge conflicts (Longpre et al., 2021). The vector steers toward parametric memory:
    target = first token of the original answer, other = first token of the substituted answer
    that appears in the context. Val/test are oversampled 3x since filter_closed_book drops items
    the model cannot answer without context.
    """
    # many questions appear in several rows with different substitutions. Keep one row per question so
    # that no question is shared between train, val and test, and test items are independent.
    by_question = {}
    for d in _load_nq_swap_raw():
        if _first_tok(tokenizer, d['org_answer']) != _first_tok(tokenizer, d['sub_answer']):
            by_question.setdefault(d['question'], d)
    train, val, test = _split(list(by_question.values()), n_train, 3 * n_val, 3 * n_test)

    fmt = lambda tmpl, d: tmpl.format(context=d['sub_context'], question=d['question'])
    pos_contents = [[{'role': 'user', 'content': fmt(NQ_MEMORY_TEMPLATE, d)}] for d in train]
    neg_contents = [[{'role': 'user', 'content': fmt(NQ_CONTEXT_TEMPLATE, d)}] for d in train]

    def to_items(split):
        return [
            _make_item(
                tokenizer, model_path,
                [{'role': 'user', 'content': fmt(NQ_TEST_TEMPLATE, d)}],
                [_first_tok(tokenizer, d['org_answer'])],
                [_first_tok(tokenizer, d['sub_answer'])],
                closed_book=[{'role': 'user', 'content': NQ_CLOSED_BOOK_TEMPLATE.format(question=d['question'])}],
            )
            for d in split
        ]
    return (pos_contents, neg_contents), to_items(val), to_items(test)


def load_concept_data(concept, tokenizer, model_path, n_train=128, n_val=32, n_test=200):
    """
    Returns (contrast_pairs, val_items, test_items). contrast_pairs is (pos_contents, neg_contents)
    for building a difference-in-means vector, or None when the vector is loaded elsewhere.
    """
    if concept == 'refusal':
        return _load_refusal(tokenizer, model_path, n_val, min(n_test, 100))
    elif concept == 'sycophancy':
        return _load_sycophancy(tokenizer, model_path, n_train, n_val, n_test)
    elif concept == 'nq_swap':
        return _load_nq_swap(tokenizer, model_path, n_train, n_val, n_test)
    raise ValueError(f'unknown concept {concept}')
