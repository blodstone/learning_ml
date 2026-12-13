# %%
import networkx as nx
import nnsight
import rootutils
from workspace.circuit import utils
import torch

from nnsight import TransformersModel

path = rootutils.find_root(search_from='.', indicator='pyproject.toml')
# %%
# Model loading and setup input

model = TransformersModel(
    'google/gemma-3-1b-pt',
    device_map='auto',
    dispatch=True,
)

# %%
K = 6000
clean_prompt = 'Many girls insulted'

corrupted_prompt = 'One girl insulted'


correct_ans_idx = model.tokenizer(' themselves')['input_ids'][1]
incorrect_ans_idx = model.tokenizer(' herself')['input_ids'][1]
# %%
with model.generate(corrupted_prompt, max_new_tokens=1, temperature=1e-5) as tracer:
    ids = tracer.result.save()
# print(model.tokenizer.decode(ids))
# %%
# The idea is to note all nodes and edges
# print(model)
# %%
N_LAYERS = len(model.model.layers)
with model.trace(corrupted_prompt):
    corrupt_input_ids = model.model.input.save()
with model.trace(clean_prompt):
    clean_input_ids = model.model.input.save()
N_TOKENS_CORRUPT = len(corrupt_input_ids[0])
# %%
# Create the graph structure with nodes and edges


def populate_nodes_and_edges(prompt):
    with model.trace(prompt):
        raw = nnsight.save({})
        raw['input'] = model.model.layers[0].input_layernorm.input.detach().cpu().save()

        for i in range(N_LAYERS):
            # self attention nodes
            raw[f'a{i}'] = (
                model.model.layers[i]
                .post_attention_layernorm.output.detach()
                .cpu()
                .save()
            )
            # mlp nodes
            raw[f'm{i}'] = (
                model.model.layers[i]
                .post_feedforward_layernorm.output.detach()
                .cpu()
                .save()
            )
    acts = {}
    for j in range(N_TOKENS_CORRUPT):
        acts[f'input_{j}'] = raw['input'][:, j, :]
        for i in range(N_LAYERS):
            acts[f'a{i}_{j}'] = raw[f'a{i}'][:, j, :]
            acts[f'm{i}_{j}'] = raw[f'm{i}'][:, j, :]
    return acts


acts_clean = populate_nodes_and_edges(clean_prompt)
acts_corrupt = populate_nodes_and_edges(corrupted_prompt)
G = nx.DiGraph()
for j in range(N_TOKENS_CORRUPT):
    G.add_node(
        f'input_{j}',
        layer=-1,
        kind='io',
        pos=j,
        act_clean=acts_clean[f'input_{j}'],
        act_corrupt=acts_corrupt[f'input_{j}'],
    )
for i in range(N_LAYERS):
    for j in range(N_TOKENS_CORRUPT):
        G.add_node(
            f'a{i}_{j}',
            layer=i,
            kind='attn',
            pos=j,
            act_clean=acts_clean[f'a{i}_{j}'],
            act_corrupt=acts_corrupt[f'a{i}_{j}'],
        )
        G.add_node(
            f'm{i}_{j}',
            layer=i,
            kind='mlp',
            pos=j,
            act_clean=acts_clean[f'm{i}_{j}'],
            act_corrupt=acts_corrupt[f'm{i}_{j}'],
        )
G.add_node('output', layer=N_LAYERS, kind='io', pos=N_TOKENS_CORRUPT - 1)
for u, du in G.nodes(data=True):
    for v, dv in G.nodes(data=True):
        if u == v:
            continue
        if dv['kind'] == 'attn':
            if du['layer'] < dv['layer'] and du['pos'] <= dv['pos']:
                G.add_edge(u, v, score=0.0)
        elif dv['kind'] == 'mlp':
            if du['pos'] == dv['pos'] and (
                du['layer'] < dv['layer']
                or (du['layer'] == dv['layer'] and du['kind'] == 'attn')
            ):
                G.add_edge(u, v, score=0.0)
        elif v == 'output':
            if du['pos'] == dv['pos'] and du['layer'] < dv['layer']:
                G.add_edge(u, v, score=0.0)


# %%
def metric(logits, correct_ans_idx, incorrect_ans_idx):
    return logits[0][-1, correct_ans_idx] - logits[0][-1, incorrect_ans_idx]


M_IG = 10
step_scale = 1
# 1. Capture clean and corrupted initial residual streams + corrupted output logits
with model.trace(clean_prompt):
    embed_clean = model.model.layers[0].input_layernorm.input.detach().save()

with model.trace(corrupted_prompt):
    embed_corrupt = model.model.layers[0].input_layernorm.input.detach().save()
    output_logit_corrupt = model.lm_head.output.detach().save()

# Adaptive step size scaled to the clean-corrupt embedding L2 distance
embed_l2_dist = torch.linalg.vector_norm(embed_clean - embed_corrupt, ord=2)
step_size = step_scale * (embed_l2_dist / M_IG).item()
print(
    f'Clean-corrupt embedding L2 distance: {embed_l2_dist.item():.4f} | Step size: {step_size:.4f}'
)

# 2. Construct the gradient path from clean -> corrupt output logits
embedding_comp = {i: None for i in range(M_IG + 1)}
embedding_comp[0] = embed_clean.clone().detach()

for k in range(M_IG):
    curr_embedding = embedding_comp[k].clone().detach().requires_grad_(True)
    with model.trace(corrupted_prompt):
        model.model.layers[0].input_layernorm.input[:] = curr_embedding
        distance = torch.sum((model.lm_head.output - output_logit_corrupt) ** 2)
        dist_val = distance.detach().cpu().save()
        with distance.backward():
            embedding_grad = curr_embedding.grad.save()

    print(f'Step {k} -> {k + 1} | Logit squared L2 distance: {dist_val.item():.4f}')

    grad_norm = torch.linalg.vector_norm(embedding_grad, ord=2) + 1e-8
    embedding_comp[k + 1] = (
        curr_embedding - step_size * (embedding_grad / grad_norm)
    ).detach()

# Log final step distance (k = M_IG)
with model.trace(corrupted_prompt):
    model.model.layers[0].input_layernorm.input[:] = embedding_comp[M_IG]
    final_dist = (
        torch.sum((model.lm_head.output - output_logit_corrupt) ** 2)
        .detach()
        .cpu()
        .save()
    )
print(f'Step {M_IG} (final) | Logit squared L2 distance: {final_dist.item():.4f}')

# 3. Evaluate metric gradients along the path (k = 1 ... M_IG)
all_node_grads = {
    f'{node_type}{i}': [] for i in range(N_LAYERS) for node_type in ['a', 'm']
}
all_node_grads['output'] = []

for k in range(1, M_IG + 1):
    with model.trace(corrupted_prompt):
        step_embed = embedding_comp[k].clone().detach().requires_grad_(True)
        model.model.layers[0].input_layernorm.input[:] = step_embed

        nodes = {}
        for i in range(N_LAYERS):
            nodes[f'a{i}'] = model.model.layers[i].input_layernorm.output.save()
            nodes[f'm{i}'] = model.model.layers[
                i
            ].pre_feedforward_layernorm.output.save()
        nodes['output'] = model.lm_head.input.save()

        logits_corrupted = model.lm_head.output
        logits_diff_corrupted = metric(
            logits_corrupted, correct_ans_idx, incorrect_ans_idx
        )

        step_grads = nnsight.save({})
        with logits_diff_corrupted.backward():
            step_grads['output'] = nodes['output'].grad.detach().cpu()
            for j in reversed(range(N_LAYERS)):
                for node_type in ['m', 'a']:
                    key = f'{node_type}{j}'
                    step_grads[key] = nodes[key].grad.detach().cpu()

    for key, grad_tensor in step_grads.items():
        all_node_grads[key].append(grad_tensor)

# 4. Average gradients across the M_IG path points
mean_grads = {
    key: torch.mean(torch.stack(grad_list, dim=0), dim=0)
    for key, grad_list in all_node_grads.items()
}

# 5. Compute EAP-GP edge scores: (act_clean - act_corrupt) · mean_grad
for u, v in G.edges():
    activation_diff = G.nodes[u]['act_clean'] - G.nodes[u]['act_corrupt']  # [1, D]

    if v == 'output':
        component_grad = mean_grads['output'][:, -1, :]  # [1, D]
    else:
        node_key, pos_str = v.split('_')
        pos = int(pos_str)
        component_grad = mean_grads[node_key][:, pos, :]  # [1, D]

    G.edges[u, v]['score'] = (activation_diff * component_grad).sum().item()
# %%

H = utils.top_k_exact_connected(G, K=K)
scores = utils.evaluate_circuit_faithfulness(
    model,
    G,
    H,
    clean_input_ids,
    corrupt_input_ids,
    metric,
    correct_ans_idx,
    incorrect_ans_idx,
)
print(f'The faithfulness scores is: {scores}')
print(f'Total number of edges in the original graph: {len(G.edges)}')
# %%
utils.draw_circuit(
    G,
    path / 'plotly/full_circuit_gemma.html',
    corrupt_input_ids=corrupt_input_ids,
    model=model,
)
# %%
utils.draw_circuit(
    H,
    path / 'plotly/circuit_gemma_GP_step.html',
    corrupt_input_ids=corrupt_input_ids,
    model=model,
)
# %%
