# %%
import torch
import plotly.express as px
import tqdm
from nnsight import TransformersModel
from sae_lens import SAE
# %%
# Model loading and setup input

model = TransformersModel(
    'google/gemma-3-1b-pt',
    device_map='auto',
    dispatch=True,
)
# %%
clean_prompt = 'Paris is in the country of'
corrupted_prompt = 'Berlin is in the country of'

correct_ans_idx = model.tokenizer('France')['input_ids'][0]
incorrect_ans_idx = model.tokenizer('Germany')['input_ids'][0]
# %%
N_LAYERS = len(model.model.layers)

s_layers_clean = []
s_layers_corrupt = []

with torch.no_grad(), model.trace() as tracer:
    with tracer.invoke(corrupted_prompt):
        for i in range(N_LAYERS):
            sae_id = f'layer_{str(i)}_width_16k_l0_small'
            sae = SAE.from_pretrained(
                release='google/gemma-scope-2-1b-pt', sae_id=sae_id, device='cuda'
            )
            res_output = model.model.layers[i].output.save()
            features = sae.encode(res_output)
            s_layers_corrupt.append(features.save())
        logits_corrupt = model.lm_head.output.save()
        logits_diff_corrupt = (
            logits_corrupt[0][-1, correct_ans_idx]
            - logits_corrupt[0][-1, incorrect_ans_idx]
        )
        logits_diff_corrupt.save()
    with tracer.invoke(clean_prompt):
        for i in range(N_LAYERS):
            sae_id = f'layer_{str(i)}_width_16k_l0_small'
            sae = SAE.from_pretrained(
                release='google/gemma-scope-2-1b-pt', sae_id=sae_id, device='cuda'
            )
            res_output = model.model.layers[i].output.save()
            features = sae.encode(res_output)
            s_layers_clean.append(features)
        logits_clean = model.lm_head.output.save()
        logits_diff_clean = (
            logits_clean[0][-1, correct_ans_idx]
            - logits_clean[0][-1, incorrect_ans_idx]
        )
        logits_diff_clean.save()
