# %%
import networkx as nx
import nnsight
import rootutils
from workspace.circuit import utils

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
K = 2500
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


with model.trace(corrupted_prompt):
    edge_scores = nnsight.save({})
    nodes = {}
    for i in range(N_LAYERS):
        for node_type in ['a', 'm']:
            node = f'{node_type}{i}'
            if node_type == 'a':
                nodes[node] = model.model.layers[i].input_layernorm.output.save()
            else:
                nodes[node] = model.model.layers[
                    i
                ].pre_feedforward_layernorm.output.save()
    nodes['output'] = model.lm_head.input.save()
    logits_corrupt = model.lm_head.output
    logits_diff_corrupt = metric(logits_corrupt, correct_ans_idx, incorrect_ans_idx)
    with logits_diff_corrupt.backward():
        v = 'output'
        component_grad = nodes['output'].grad[:, -1, :].detach().cpu()
        for node in G.predecessors(v):
            activation_diff = G.nodes[node]['act_clean'] - G.nodes[node]['act_corrupt']
            edge_scores[(node, v)] = (activation_diff * component_grad).sum()
        for j in reversed(range(N_LAYERS)):
            for node_type in ['m', 'a']:
                full_grad = nodes[f'{node_type}{j}'].grad.detach().cpu()
                for pos in range(N_TOKENS_CORRUPT):
                    v = f'{node_type}{j}_{pos}'
                    component_grad = full_grad[:, pos, :]
                    for node in G.predecessors(v):
                        activation_diff = (
                            G.nodes[node]['act_clean'] - G.nodes[node]['act_corrupt']
                        )
                        edge_scores[(node, v)] = (
                            activation_diff * component_grad
                        ).sum()

for key, item in edge_scores.items():
    node, v = key
    G.edges[node, v]['score'] = item.item()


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
    path / 'plotly/circuit_gemma.html',
    corrupt_input_ids=corrupt_input_ids,
    model=model,
)
# %%
