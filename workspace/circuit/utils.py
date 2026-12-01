import networkx as nx
import plotly.express as px
import plotly.graph_objects as go
import plotly.colors as pc
from nnsight import TransformersModel
import torch


def _get_backbone_and_head(model: TransformersModel):
    """Supports both Gemma3ForCausalLM (e.g. 1B) and Gemma3ForConditionalGeneration."""
    if hasattr(model, 'language_model'):
        return model.language_model.model, model.language_model.lm_head
    return model.model, model.lm_head


def cache_corrupted_activations(
    model: TransformersModel,
    corr_ids: torch.Tensor,
    metric_fn,
    correct_ans_idx,
    incorrect_ans_idx,
) -> tuple[dict[str, torch.Tensor], float]:
    """
    Runs the corrupted prompt once to cache additive residual contributions y_u^corr
    for every node u in {input_j, a{l}_{j}, m{l}_{j}} and computes M_empty.
    """
    backbone, lm_head = _get_backbone_and_head(model)
    n_layers = len(backbone.layers)
    seq_len = corr_ids.shape[1]

    y_corr_proxies: dict[str, torch.Tensor] = {}

    with torch.no_grad(), model.trace(corr_ids):
        embed_out = backbone.embed_tokens.output
        for j in range(seq_len):
            y_corr_proxies[f'input_{j}'] = embed_out[0, j].detach().save()

        for l in range(n_layers):
            layer = backbone.layers[l]
            post_attn = layer.post_attention_layernorm.output
            post_ff = layer.post_feedforward_layernorm.output
            for j in range(seq_len):
                y_corr_proxies[f'a{l}_{j}'] = post_attn[0, j].detach().save()
                y_corr_proxies[f'm{l}_{j}'] = post_ff[0, j].detach().save()

        corr_logits = lm_head.output.detach().save()

    y_corr = {k: v for k, v in y_corr_proxies.items()}
    m_empty = metric_fn(corr_logits, correct_ans_idx, incorrect_ans_idx)
    return y_corr, m_empty


def run_circuit_forward(
    model: TransformersModel,
    clean_ids: torch.Tensor,
    y_corr: dict[str, torch.Tensor],
    circuit_edges: set[tuple[str, str]],
    metric_fn,
    correct_ans_idx,
    incorrect_ans_idx,
) -> float:
    """
    Evaluates M_circuit by transmitting clean activations along edges in `circuit_edges`
    and corrupted activations along all edges outside `circuit_edges`.
    """
    backbone, lm_head = _get_backbone_and_head(model)
    n_layers = len(backbone.layers)
    seq_len = clean_ids.shape[1]
    target_pos = seq_len - 1

    # Batch size == seq_len isolates each target query position j in self_attn
    clean_batch = clean_ids.repeat(seq_len, 1)
    y_circuit: dict[str, torch.Tensor] = {}

    with torch.no_grad(), model.trace(clean_batch):
        embed_out = backbone.embed_tokens.output
        for j in range(seq_len):
            y_circuit[f'input_{j}'] = embed_out[0, j]

        for l in range(n_layers):
            layer = backbone.layers[l]

            # 1. Reconstruct incoming residual stream for attention node a{l}_{j}
            attn_batch_rows = []
            for j in range(seq_len):
                dst = f'a{l}_{j}'
                pos_vectors = []
                for i in range(seq_len):
                    upstream = (
                        [f'input_{i}']
                        + [f'a{k}_{i}' for k in range(l)]
                        + [f'm{k}_{i}' for k in range(l)]
                    )
                    acc = sum(
                        y_circuit[u] if (u, dst) in circuit_edges else y_corr[u]
                        for u in upstream
                    )
                    pos_vectors.append(acc)
                attn_batch_rows.append(torch.stack(pos_vectors, dim=0))

            layer.input_layernorm.input = torch.stack(attn_batch_rows, dim=0)
            post_attn = layer.post_attention_layernorm.output
            for j in range(seq_len):
                y_circuit[f'a{l}_{j}'] = post_attn[j, j]

            # 2. Reconstruct incoming residual stream for MLP node m{l}_{j}
            mlp_pos_vectors = []
            for j in range(seq_len):
                dst = f'm{l}_{j}'
                upstream = (
                    [f'input_{j}']
                    + [f'a{k}_{j}' for k in range(l + 1)]
                    + [f'm{k}_{j}' for k in range(l)]
                )
                acc = sum(
                    y_circuit[u] if (u, dst) in circuit_edges else y_corr[u]
                    for u in upstream
                )
                mlp_pos_vectors.append(acc)

            z_mlp = (
                torch.stack(mlp_pos_vectors, dim=0).unsqueeze(0).expand(seq_len, -1, -1)
            )
            layer.pre_feedforward_layernorm.input = z_mlp
            post_ff = layer.post_feedforward_layernorm.output
            for j in range(seq_len):
                y_circuit[f'm{l}_{j}'] = post_ff[0, j]

        # 3. Reconstruct incoming residual stream at final readout ('output')
        out_pos_vectors = []
        for j in range(seq_len):
            upstream = (
                [f'input_{j}']
                + [f'a{k}_{j}' for k in range(n_layers)]
                + [f'm{k}_{j}' for k in range(n_layers)]
            )
            if j == target_pos:
                acc = sum(
                    y_circuit[u] if (u, 'output') in circuit_edges else y_corr[u]
                    for u in upstream
                )
            else:
                acc = sum(y_corr[u] for u in upstream)
            out_pos_vectors.append(acc)

        z_out = torch.stack(out_pos_vectors, dim=0).unsqueeze(0).expand(seq_len, -1, -1)
        backbone.norm.input = z_out
        circuit_logits = lm_head.output.detach().save()

    return metric_fn(circuit_logits, correct_ans_idx, incorrect_ans_idx)


def evaluate_circuit_faithfulness(
    model: TransformersModel,
    G_full: nx.DiGraph,
    G_circuit: nx.DiGraph,
    clean_input_ids: torch.Tensor,
    corrupt_input_ids: torch.Tensor,
    metric_fn,
    correct_ans_idx,
    incorrect_ans_idx,
) -> dict[str, float]:
    """
    Computes M_full, M_empty, M_circuit, Normalized Faithfulness, Faithfulness Error,
    and Necessity (Completeness) for a single (clean, corrupted) pair.
    """
    assert clean_input_ids.shape == corrupt_input_ids.shape, (
        'Clean and corrupted prompts must have identical token lengths.'
    )
    _, lm_head = _get_backbone_and_head(model)

    # Full unablated model score (M_full)
    with torch.no_grad(), model.trace(clean_input_ids):
        full_logits = lm_head.output.detach().save()
    m_full = metric_fn(full_logits, correct_ans_idx, incorrect_ans_idx)

    # Corrupted baseline (M_empty) and cached node outputs
    y_corr, m_empty = cache_corrupted_activations(
        model, corrupt_input_ids, metric_fn, correct_ans_idx, incorrect_ans_idx
    )

    all_edges = set(G_full.edges())
    circuit_edges = set(G_circuit.edges())
    complement_edges = all_edges - circuit_edges
    m_all = run_circuit_forward(
        model,
        clean_input_ids,
        y_corr,
        set(G_full.edges()),
        metric_fn,
        correct_ans_idx,
        incorrect_ans_idx,
    )
    # Sufficiency run (keep only circuit_edges clean)
    m_circuit = run_circuit_forward(
        model,
        clean_input_ids,
        y_corr,
        circuit_edges,
        metric_fn,
        correct_ans_idx,
        incorrect_ans_idx,
    )

    # Necessity run (ablate only circuit_edges, keep complement_edges clean)
    m_ablated_circuit = run_circuit_forward(
        model,
        clean_input_ids,
        y_corr,
        complement_edges,
        metric_fn,
        correct_ans_idx,
        incorrect_ans_idx,
    )

    denom = m_full - m_empty
    norm_faithfulness = (m_circuit - m_empty) / denom
    faithfulness_error = abs(m_full - m_circuit) / abs(denom)
    necessity = (m_full - m_ablated_circuit) / denom
    print(
        'Full-graph recovery:',
        (m_all - m_empty) / (m_full - m_empty),
    )

    return {
        'm_full': m_full,
        'm_empty': m_empty,
        'm_circuit': m_circuit,
        'normalized_faithfulness': norm_faithfulness,
        'faithfulness_error': faithfulness_error,
        'necessity': necessity,
    }


def top_k_exact_connected(G: nx.DiGraph, K: int) -> nx.DiGraph:
    input_nodes = [
        n
        for n, d in G.nodes(data=True)
        if d.get('kind') == 'io' and n.startswith('input')
    ]
    if K <= 0 or not input_nodes or 'output' not in G:
        return nx.DiGraph()

    # 1. Pre-filter G to nodes/edges on at least one input_* -> output path
    reachable_from_in = set(input_nodes)
    for src in input_nodes:
        reachable_from_in |= nx.descendants(G, src)
    can_reach_out = nx.ancestors(G, 'output') | {'output'}
    valid_nodes = reachable_from_in & can_reach_out

    if not (valid_nodes & set(input_nodes)) or 'output' not in valid_nodes:
        return nx.DiGraph()

    G_valid = G.subgraph(valid_nodes).copy()
    G_valid.remove_edges_from(nx.selfloop_edges(G_valid))

    if not nx.is_directed_acyclic_graph(G_valid):
        raise ValueError(
            'Input graph contains cycles; EAP computation graphs must be DAGs.'
        )

    if G_valid.number_of_edges() <= K:
        return G_valid

    topo_order = list(nx.topological_sort(G_valid))
    rev_topo_order = list(reversed(topo_order))
    selected_edges: set[tuple[str, str]] = set()
    valid_inputs = set(input_nodes) & valid_nodes

    while len(selected_edges) < K:

        def edge_gain(u: str, v: str, data: dict) -> float:
            return 1e-12 if (u, v) in selected_edges else abs(data['score'])

        # Forward DP initialized at ALL input_j nodes
        dist_from_in = {n: float('-inf') for n in topo_order}
        parent_from_in: dict[str, str | None] = {n: None for n in topo_order}
        for src in valid_inputs:
            dist_from_in[src] = 0.0

        for u in topo_order:
            if dist_from_in[u] == float('-inf'):
                continue
            for v, data in G_valid[u].items():
                score = dist_from_in[u] + edge_gain(u, v, data)
                if score > dist_from_in[v]:
                    dist_from_in[v] = score
                    parent_from_in[v] = u

        # Backward DP from 'output'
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

        u_best, v_best = best_edge
        path_edges: list[tuple[str, str]] = []

        curr = u_best
        while parent_from_in[curr] is not None:
            prev = parent_from_in[curr]
            path_edges.append((prev, curr))
            curr = prev
        path_edges.reverse()

        path_edges.append((u_best, v_best))

        curr = v_best
        while child_to_out[curr] is not None:
            nxt = child_to_out[curr]
            path_edges.append((curr, nxt))
            curr = nxt

        new_edges = [e for e in path_edges if e not in selected_edges]
        remaining_budget = K - len(selected_edges)

        if len(new_edges) <= remaining_budget:
            selected_edges.update(new_edges)
        else:
            fallback_edges = _find_short_completion_path(
                G_valid, topo_order, valid_inputs, selected_edges, remaining_budget
            )
            if fallback_edges:
                selected_edges.update(fallback_edges)
            else:
                break

    return G_valid.edge_subgraph(selected_edges).copy()


def _find_short_completion_path(
    G_valid: nx.DiGraph,
    topo_order: list[str],
    valid_inputs: set[str],
    selected_edges: set[tuple[str, str]],
    max_new_edges: int,
) -> list[tuple[str, str]]:
    """
    Finds a valid input_* -> output path that introduces at least 1 and at most
    `max_new_edges` new edges, maximizing score among valid completions.
    """
    # State: dp[node][new_edge_count] = (best_score, prev_node, prev_count)
    dp: dict[str, dict[int, tuple[float, str | None, int]]] = {
        n: {} for n in topo_order
    }
    for src in valid_inputs:
        dp[src][0] = (0.0, None, -1)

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

    # Backtrack until reaching any valid input_* root
    new_edges: list[tuple[str, str]] = []
    curr_node = 'output'
    curr_count = best_count
    while curr_node not in valid_inputs:
        _, prev_node, prev_count = dp[curr_node][curr_count]
        assert prev_node is not None
        edge = (prev_node, curr_node)
        if edge not in selected_edges:
            new_edges.append(edge)
        curr_node = prev_node
        curr_count = prev_count

    return new_edges


def draw_circuit(H: nx.DiGraph, path: str, corrupt_input_ids, model):
    if H.number_of_edges() == 0:
        print('Warning: Circuit graph H has no edges to draw.')
        return

    scores = [d['score'] for _, _, d in H.edges(data=True)]
    max_abs = max(abs(s) for s in scores) or 1.0
    MIN_WIDTH = 1.2
    MAX_WIDTH = 7.0

    # 1. Position nodes: x = token position, y = layer depth (input -> [attn -> mlp] -> output)
    pos = {}
    for n, data in H.nodes(data=True):
        kind = data['kind']
        x_offset = -0.15 if kind == 'attn' else (0.15 if kind == 'mlp' else 0.0)
        x = float(data['pos']) + x_offset

        if kind == 'io':
            y = float(data['layer'])
        elif kind == 'attn':
            y = float(data['layer'])
        else:  # mlp
            y = float(data['layer']) + 0.45

        pos[n] = (x, y)

    # 2. Build high-contrast edge traces (sort weak-to-strong so strongest edges render on top)
    edge_traces = []
    sorted_edges = sorted(H.edges(data=True), key=lambda e: abs(e[2]['score']))
    for u, v, d in sorted_edges:
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        score = d['score']
        strength = abs(score) / max_abs
        width = MIN_WIDTH + strength * (MAX_WIDTH - MIN_WIDTH)
        alpha = 0.25 + 0.70 * strength  # Never invisible white

        color = (
            f'rgba(214, 39, 40, {alpha:.2f})'  # Crimson for positive attribution
            if score >= 0
            else f'rgba(31, 119, 180, {alpha:.2f})'  # Royal blue for negative attribution
        )

        edge_traces.append(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode='lines',
                line={'width': width, 'color': color},
                hoverinfo='text',
                text=f'{u} → {v}: {score:.4f}',
            )
        )

    # 3. Build node trace (keep labels clean; full details on hover)
    kind_colors = {'io': '#2ca02c', 'attn': '#1f77b4', 'mlp': '#ff7f0e'}
    nodes = list(H.nodes())
    node_trace = go.Scatter(
        x=[pos[n][0] for n in nodes],
        y=[pos[n][1] for n in nodes],
        mode='markers+text',
        text=[
            n if H.degree(n) >= 2 or H.nodes[n]['kind'] == 'io' else '' for n in nodes
        ],
        textposition='middle left',
        textfont=dict(size=10),
        hovertext=[f'{n} (in={H.in_degree(n)}, out={H.out_degree(n)})' for n in nodes],
        hoverinfo='text',
        marker=dict(
            size=10,
            color=[kind_colors[H.nodes[n]['kind']] for n in nodes],
            line=dict(width=1, color='black'),
        ),
    )

    xaxis_cfg = dict(
        title='Token Position', dtick=1, showgrid=True, gridcolor='#eeeeee'
    )
    token_labels = [
        f'{i}: {repr(model.tokenizer.decode(t))}'
        for i, t in enumerate(corrupt_input_ids[0])
    ]

    if token_labels is not None:
        xaxis_cfg.update(
            tickmode='array',
            tickvals=list(range(len(token_labels))),
            ticktext=[f'{idx}: {tok}' for idx, tok in enumerate(token_labels)],
        )

    max_pos = max(d['pos'] for _, d in H.nodes(data=True))
    fig = go.Figure(data=edge_traces + [node_trace])
    fig.update_layout(
        showlegend=False,
        plot_bgcolor='white',
        width=max(850, 150 * (max_pos + 1)),
        height=1350,
        title=f'Pruned Circuit ({H.number_of_nodes()} nodes, {H.number_of_edges()} edges) — Red: +, Blue: -',
        xaxis=xaxis_cfg,
        yaxis=dict(
            title='Layer (input → [attn → mlp] → output)',
            dtick=1,
            showgrid=True,
            gridcolor='#eeeeee',
        ),
    )
    fig.write_html(path)
