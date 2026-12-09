"""Token spans of a GiGPO candidate: `candidate_tokens_from_ids` of the source repository's `training_gigpo/features.py`
(unchanged), the only part of that module the ALFWorld dataset preparation uses."""


def candidate_tokens_from_ids(tokenizer, tokens):
    # GiGPO uses XML thought/action tags, not Qwen3.5's special </think> token.
    # Map spans from decoded prefixes without replacing captured generation IDs.
    ids=list(tokens)
    eos=tokenizer.convert_tokens_to_ids('<|im_end|>')
    if not ids or ids[-1]!=eos: ids.append(eos)
    text=tokenizer.decode(ids,skip_special_tokens=False)
    import re
    boundaries=[len(tokenizer.decode(ids[:i],skip_special_tokens=False)) for i in range(len(ids)+1)]
    spans={}
    for name in ('thought','action'):
        tag='think' if name=='thought' else 'action'
        match=re.search(r'<'+tag+r'>(.*?)</'+tag+r'>',text,re.S)
        indices=[i for i in range(len(ids)) if match and boundaries[i+1]>match.start(1) and boundaries[i]<match.end(1)]
        spans[name]=(indices[0],indices[-1]+1) if indices else None
    return ids,spans
