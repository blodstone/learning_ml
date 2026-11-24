# %%
import nnsight
import plotly.express as px
import plotly.graph_objects as go
import plotly.colors as pc
import networkx as nx
import torch
import tqdm
from nnsight import TransformersModel
import rootutils

path = rootutils.find_root(search_from='.', indicator='pyproject.toml')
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

correct_ans_idx = model.tokenizer('France')['input_ids'][1]
incorrect_ans_idx = model.tokenizer('Germany')['input_ids'][1]
# %%
with model.generate(corrupted_prompt, max_new_tokens=1, temperature=1e-5) as tracer:
    ids = tracer.result.save()
print(model.tokenizer.decode(ids))
# %%
# The idea is to note all nodes and edges
print(model)
# %%
N_LAYERS = len(model.model.layers)
# Create the graph structure with nodes and edges
G = nx.DiGraph()
G.add_node('input', layer=-1, kind='io')
for i in range(N_LAYERS):
    G.add_node(f'a{i}', layer=i, kind='attn')
    G.add_node(f'm{i}', layer=i, kind='mlp')
G.add_node('output', layer=N_LAYERS, kind='io')

# Add all forward edges with placeholder attribution scores
nodes_list = list(G.nodes())
for i in range(len(nodes_list)):
    for j in range(i + 1, len(nodes_list)):
        G.add_edge(nodes_list[i], nodes_list[j], score=0.0)


def populate_nodes_and_edges(prompt):
    with model.trace(prompt):
        acts = nnsight.save({})
        acts['input'] = (
            model.model.layers[0].input_layernorm.input.detach().cpu().save()
        )

        for i in range(N_LAYERS):
            # self attention nodes
            acts[f'a{i}'] = (
                model.model.layers[i]
                .post_attention_layernorm.output.detach()
                .cpu()
                .save()
            )
            # mlp nodes
            acts[f'm{i}'] = (
                model.model.layers[i]
                .post_feedforward_layernorm.output.detach()
                .cpu()
                .save()
            )
        acts['output'] = model.lm_head.output.detach().cpu().save()
    return acts


acts_clean = populate_nodes_and_edges(clean_prompt)
acts_corrupt = populate_nodes_and_edges(corrupted_prompt)
for act_clean, act_corrupt in zip(acts_clean.items(), acts_corrupt.items()):
    G.nodes[act_clean[0]]['act_clean'] = act_clean[1]
    G.nodes[act_corrupt[0]]['act_corrupt'] = act_corrupt[1]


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
                nodes[node] = model.model.layers[
                    i
                ].post_attention_layernorm.output.save()
            else:
                nodes[node] = model.model.layers[
                    i
                ].post_feedforward_layernorm.output.save()
    nodes['output'] = model.lm_head.input.save()
    logits_corrupt = model.lm_head.output.save()
    logits_diff_corrupt = metric(logits_corrupt, correct_ans_idx, incorrect_ans_idx)
    with logits_diff_corrupt.backward():
        v = 'output'
        component_grad = nodes['output'].grad.detach().cpu()
        for node in G.predecessors(v):
            activation_diff = G.nodes[node]['act_clean'] - G.nodes[node]['act_corrupt']
            edge_scores[(node, v)] = (activation_diff * component_grad).sum()
        for j in reversed(range(N_LAYERS)):
            for node_type in ['m', 'a']:
                v = f'{node_type}{j}'
                component_grad = nodes[v].grad.detach().cpu()
                for node in G.predecessors(v):
                    activation_diff = (
                        G.nodes[node]['act_clean'] - G.nodes[node]['act_corrupt']
                    )
                    edge_scores[(node, v)] = (activation_diff * component_grad).sum()

for key, item in edge_scores.items():
    node, v = key
    G.edges[node, v]['score'] = item.item()


# %%
def top_k_exact_connected(G: nx.DiGraph, K: int) -> nx.DiGraph:
    """
    Extracts a connected subgraph of exact size K (or max available valid edges)
    where every edge lies on a valid directed path from 'input' to 'output',
    maximizing total |score| greedily by complete paths.
    """
    if K <= 0 or 'input' not in G or 'output' not in G:
        return nx.DiGraph()

    # 1. Pre-filter G to only nodes/edges that lie on at least one input -> output path
    reachable_from_in = nx.descendants(G, 'input') | {'input'}
    can_reach_out = nx.ancestors(G, 'output') | {'output'}
    valid_nodes = reachable_from_in & can_reach_out

    if 'input' not in valid_nodes or 'output' not in valid_nodes:
        return nx.DiGraph()

    G_valid = G.subgraph(valid_nodes).copy()

    # Remove self-loops if any exist
    G_valid.remove_edges_from(nx.selfloop_edges(G_valid))

    if not nx.is_directed_acyclic_graph(G_valid):
        raise ValueError(
            'Input graph contains cycles; EAP computation graphs must be DAGs.'
        )

    # Cap K at total available valid edges
    max_edges = G_valid.number_of_edges()
    if max_edges <= K:
        return G_valid

    topo_order = list(nx.topological_sort(G_valid))
    rev_topo_order = list(reversed(topo_order))
    selected_edges: set[tuple[str, str]] = set()

    # 2. Iteratively add the highest-gain valid path until we hit exact size K
    while len(selected_edges) < K:
        # Marginal gain of adding edge (u, v): |score| if unselected, 0 if already selected
        # (Use a tiny epsilon for selected edges to break ties in favor of reusing existing structure)
        def edge_gain(u: str, v: str, data: dict) -> float:
            return 1e-12 if (u, v) in selected_edges else abs(data['score'])

        # Forward DP: max gain path from 'input' to every node u
        dist_from_in = {n: float('-inf') for n in topo_order}
        parent_from_in: dict[str, str | None] = {n: None for n in topo_order}
        dist_from_in['input'] = 0.0

        for u in topo_order:
            if dist_from_in[u] == float('-inf'):
                continue
            for v, data in G_valid[u].items():
                score = dist_from_in[u] + edge_gain(u, v, data)
                if score > dist_from_in[v]:
                    dist_from_in[v] = score
                    parent_from_in[v] = u

        # Backward DP: max gain path from every node v to 'output'
        dist_to_out = {n: float('-inf') for n in topo_order}
        child_to_out: dict[str, str | None] = {n: None for n in topo_order}
        dist_to_out['output'] = 0.0

        for u in rev_topo_order:
            for v, data in G_valid[u].items():
                if dist_to_out[v] == float('-inf'):
                    continue
                score = dist_to_out[v] + edge_gain(u, v, data)
                if score > dist_to_out[u]:
                    dist_to_out[u] = score
                    child_to_out[u] = v

        # Pick the unselected edge (u, v) whose best full 'input' -> u -> v -> 'output'
        # path maximizes total marginal score gain
        best_edge = None
        best_path_gain = float('-inf')

        for u, v, data in G_valid.edges(data=True):
            if (u, v) in selected_edges:
                continue
            total_gain = dist_from_in[u] + abs(data['score']) + dist_to_out[v]
            if total_gain > best_path_gain:
                best_path_gain = total_gain
                best_edge = (u, v)

        if best_edge is None:
            break

        # Reconstruct the full 'input' -> u -> v -> 'output' path for best_edge
        u_best, v_best = best_edge
        path_edges: list[tuple[str, str]] = []

        # Trace backward from u_best to 'input'
        curr = u_best
        while parent_from_in[curr] is not None:
            prev = parent_from_in[curr]
            path_edges.append((prev, curr))
            curr = prev
        path_edges.reverse()

        # Add best_edge itself
        path_edges.append((u_best, v_best))

        # Trace forward from v_best to 'output'
        curr = v_best
        while child_to_out[curr] is not None:
            nxt = child_to_out[curr]
            path_edges.append((curr, nxt))
            curr = nxt

        # Filter to only the newly added edges along this path
        new_edges = [e for e in path_edges if e not in selected_edges]
        remaining_budget = K - len(selected_edges)

        if len(new_edges) <= remaining_budget:
            selected_edges.update(new_edges)
        else:
            # Adding the entire path would exceed K.
            # Instead, find a path with <= remaining_budget new edges, or fallback to
            # a shortest-new-edge-count path from 'input' to 'output' containing >= 1 new edge.
            fallback_edges = _find_short_completion_path(
                G_valid, topo_order, selected_edges, remaining_budget
            )
            if fallback_edges:
                selected_edges.update(fallback_edges)
            else:
                # Cannot add any complete valid path within remaining budget without exceeding K
                break

    return G_valid.edge_subgraph(selected_edges).copy()


def _find_short_completion_path(
    G_valid: nx.DiGraph,
    topo_order: list[str],
    selected_edges: set[tuple[str, str]],
    max_new_edges: int,
) -> list[tuple[str, str]]:
    """
    Finds a valid 'input' -> 'output' path that introduces at least 1 and at most
    `max_new_edges` new edges, maximizing score among valid completions.
    """
    # State: dp[node][new_edge_count] = (best_score, prev_node, prev_count)
    dp: dict[str, dict[int, tuple[float, str | None, int]]] = {
        n: {} for n in topo_order
    }
    dp['input'][0] = (0.0, None, -1)

    for u in topo_order:
        if not dp[u]:
            continue
        for v, data in G_valid[u].items():
            is_new = 0 if (u, v) in selected_edges else 1
            gain = 0.0 if is_new == 0 else abs(data['score'])
            for count, (score, _, _) in dp[u].items():
                new_count = count + is_new
                if new_count > max_new_edges:
                    continue
                new_score = score + gain
                if new_count not in dp[v] or new_score > dp[v][new_count][0]:
                    dp[v][new_count] = (new_score, u, count)

    # Find best completion at 'output' with 1 <= count <= max_new_edges
    best_count = -1
    best_score = float('-inf')
    for count, (score, _, _) in dp['output'].items():
        if 1 <= count <= max_new_edges and score > best_score:
            best_score = score
            best_count = count

    if best_count == -1:
        return []

    # Backtrack to collect new edges
    new_edges: list[tuple[str, str]] = []
    curr_node = 'output'
    curr_count = best_count
    while curr_node != 'input':
        _, prev_node, prev_count = dp[curr_node][curr_count]
        assert prev_node is not None
        edge = (prev_node, curr_node)
        if edge not in selected_edges:
            new_edges.append(edge)
        curr_node = prev_node
        curr_count = prev_count

    return new_edges


# 2. Example: Prune by threshold & remove disconnected paths
# 3. Deterministic coordinates from node attributes -> Plotly
def draw_circuit(H: nx.DiGraph, path):
    scores = [d['score'] for _, _, d in H.edges(data=True)]
    max_abs = max(abs(s) for s in scores) or 1.0
    MIN_WIDTH = 1.0
    MAX_WIDTH = 8.0
    pos = {}
    for n, data in H.nodes(data=True):
        x = 0.0 if data['kind'] == 'io' else (-0.5 if data['kind'] == 'attn' else 0.5)
        y = float(data['layer']) + (0.35 if data['kind'] == 'mlp' else 0.0)
        pos[n] = (x, y)

    edge_traces = []
    for u, v, d in H.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        score = d['score']
        strength = abs(score) / max_abs
        width = MIN_WIDTH + strength * (MAX_WIDTH - MIN_WIDTH)
        norm_score = (score / max_abs + 1) / 2
        color = pc.sample_colorscale('RdBu_r', [norm_score])[0]
        color = (
            'rgba(214, 39, 40, 0.7)' if d['score'] > 0 else 'rgba(31, 119, 180, 0.7)'
        )
        edge_traces.append(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode='lines',
                line={'width': width, 'color': color},
                hoverinfo='text',
                text=f'{u} → {v}: {d["score"]:.4f}',
            )
        )

    node_trace = go.Scatter(
        x=[pos[n][0] for n in H.nodes()],
        y=[pos[n][1] for n in H.nodes()],
        mode='markers+text',
        text=list(H.nodes()),
        textposition='middle left',
        marker=dict(size=12, color='#333333'),
    )

    fig = go.Figure(data=edge_traces + [node_trace])
    fig.update_layout(
        showlegend=False,
        width=650,
        height=800,
        title='Pruned Circuit (NetworkX + Plotly)',
    )
    fig.write_html(path)


# %%
print(G.edges(data=True))
for edge in G.edges(data=True):
    print(edge[2]['score'])

# %%
H = top_k_exact_connected(G, K=30)
print(H)
# %%
draw_circuit(H, path / 'plotly/circuit_gemma.html')
# %%
