LLAMA3_CHAT_TEMPLATE = """<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{response}"""

GEMMA_CHAT_TEMPLATE = """<bos><start_of_turn>user
{instruction}<end_of_turn>
<start_of_turn>model
{response}"""

QWEN3_CHAT_TEMPLATE = """<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
<think>

</think>

{response}"""


def gemma_chat_template_fn(contents):
    prompt = contents[0]['content']
    response = contents[1]['content'] if len(contents) >= 2 else ''
    return GEMMA_CHAT_TEMPLATE.format(instruction=prompt, response=response)

def llama_chat_template_fn(contents):
    prompt = contents[0]['content']
    response = contents[1]['content'] if len(contents) >= 2 else ''
    return LLAMA3_CHAT_TEMPLATE.format(instruction=prompt, response=response)

def qwen3_chat_template_fn(contents):
    prompt = contents[0]['content']
    response = contents[1]['content'] if len(contents) >= 2 else ''
    return QWEN3_CHAT_TEMPLATE.format(instruction=prompt, response=response)
    
model_chat_template_fn_dict = {
    'google/gemma-2-2b-it': gemma_chat_template_fn,
    'google/gemma-2-9b-it': gemma_chat_template_fn,
    'meta-llama/Llama-3.2-3B-Instruct': llama_chat_template_fn,
    'Qwen/Qwen3-8B': qwen3_chat_template_fn
}

def get_chat_template_fn(model_path):
    return model_chat_template_fn_dict[model_path]

model_chat_template_dict = {
    'google/gemma-2-2b-it': GEMMA_CHAT_TEMPLATE,
    'google/gemma-2-9b-it': GEMMA_CHAT_TEMPLATE,
    'meta-llama/Llama-3.2-3B-Instruct': LLAMA3_CHAT_TEMPLATE,
    'Qwen/Qwen3-8B': QWEN3_CHAT_TEMPLATE
}

def get_instruction_end_pos(tokenizer, model_path, contents):
    """
    Negative index of the last user-content token, i.e. the token just before the
    post-instruction template tokens and any assistant prefill.
    """
    prefix = model_chat_template_dict[model_path].split('{instruction}')[0] + contents[0]['content']
    full = get_chat_template_fn(model_path)(contents)
    prefix_ids = tokenizer(prefix, add_special_tokens=False)['input_ids']
    full_ids = tokenizer(full, add_special_tokens=False)['input_ids']
    # if the last content token merged with the following template text, the index would be wrong
    assert full_ids[:len(prefix_ids)] == prefix_ids, f'prompt does not tokenize as a prefix: {prefix!r}'
    return len(prefix_ids) - 1 - len(full_ids)