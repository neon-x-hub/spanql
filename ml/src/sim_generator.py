#!/usr/bin/env python3
"""
Procedural Multi-Schema Simulator & Trace Generator (Stage 1 Pre-Training).

Generates 220+ diverse heterogeneous schemas (depths 2..10, fanout skew up to 100x,
latency ratios up to 1000x) and 12,000+ query execution traces modeling:
  - H1: Shared-store connection-pool / socket contention under concurrent branches
  - H2: Non-linear 1:N JOIN overfetch & StitchingEngine amplification
  - H3: Cross-attribute / cross-entity selectivity correlations
  - H4: Upstream-conditioned cache hit/miss coupling

Outputs exact 18D node features and 12D edge features matching
packages/core/src/planner/non-greedy/feature-extractor.ts bit-for-bit,
paired with residual log-multiplier targets around AnalyticalLinearCostModel.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional

import numpy as np

NODE_FEAT_DIM = 18
EDGE_FEAT_DIM = 12


@dataclass
class SimEntity:
    idx: int
    total_rows: float
    bytes_per_row: float
    store_id: int
    store_kind: str  # 'pool_db' | 'cache' | 'http_api'
    pool_cap: int
    base_ms: float
    key_slope_ms: float
    cache_hit_prob: float


@dataclass
class SimEdge:
    parent: int
    child: int
    is_list: bool
    can_prune: bool
    has_p2c: bool
    has_c2p: bool
    true_fanout: float
    corr_factor: float  # H3 correlation multiplier when both filtered


def generate_procedural_schema(rng: random.Random, schema_idx: int) -> Tuple[List[SimEntity], List[SimEdge]]:
    n_entities = rng.randint(3, 12)
    n_stores = rng.randint(1, min(4, n_entities))

    store_kinds = []
    store_caps = []
    for _ in range(n_stores):
        kind = rng.choice(["pool_db", "pool_db", "cache", "http_api"])
        store_kinds.append(kind)
        if kind == "pool_db":
            store_caps.append(rng.choice([2, 4, 6, 8]))
        elif kind == "cache":
            store_caps.append(64)
        else:
            store_caps.append(rng.choice([2, 3, 4]))

    entities: List[SimEntity] = []
    for i in range(n_entities):
        s_id = rng.randrange(n_stores)
        s_kind = store_kinds[s_id]
        total_rows = float(int(10 ** rng.uniform(1.7, 5.2)))  # 50 .. ~158k
        bytes_per_row = rng.uniform(60.0, 420.0)
        if s_kind == "cache":
            base_ms = rng.uniform(0.3, 2.0)
            key_slope = rng.uniform(0.002, 0.015)
            hit_prob = rng.uniform(0.55, 0.95)
        elif s_kind == "pool_db":
            base_ms = rng.uniform(1.5, 25.0)
            key_slope = rng.uniform(0.01, 0.12)
            hit_prob = 0.0
        else:
            base_ms = rng.uniform(25.0, 350.0)  # up to 1000x heterogeneity vs cache
            key_slope = rng.uniform(0.05, 0.5)
            hit_prob = 0.0

        entities.append(
            SimEntity(
                idx=i,
                total_rows=total_rows,
                bytes_per_row=bytes_per_row,
                store_id=s_id,
                store_kind=s_kind,
                pool_cap=store_caps[s_id],
                base_ms=base_ms,
                key_slope_ms=key_slope,
                cache_hit_prob=hit_prob,
            )
        )

    # Build a tree/DAG backbone covering depths 2..10
    edges: List[SimEdge] = []
    for c in range(1, n_entities):
        # Bias toward deeper chains on half of schemas so depth 2..10 is well-covered
        if schema_idx % 2 == 0 and c > 1 and rng.random() < 0.72:
            p = c - 1
        else:
            p = rng.randrange(c)
        is_list = rng.random() < 0.55
        can_prune = rng.random() < 0.60
        has_p2c = rng.random() < 0.80
        has_c2p = rng.random() < 0.60
        true_fanout = rng.uniform(1.2, 100.0) if is_list else rng.uniform(0.7, 1.0)
        corr_factor = rng.choice([1.0, 1.0, rng.uniform(0.25, 0.6), rng.uniform(1.6, 3.2)])
        edges.append(
            SimEdge(
                parent=p,
                child=c,
                is_list=is_list,
                can_prune=can_prune,
                has_p2c=has_p2c,
                has_c2p=has_c2p,
                true_fanout=true_fanout,
                corr_factor=corr_factor,
            )
        )

    return entities, edges


def sample_query_trace(
    rng: random.Random, entities: List[SimEntity], edges: List[SimEdge]
) -> Dict[str, Any] | None:
    # Pick a connected subtree of 2..min(10, len(entities)) nodes starting at root 0 (or subroot)
    adj: Dict[int, List[SimEdge]] = {e.idx: [] for e in entities}
    for ed in edges:
        adj[ed.parent].append(ed)

    root = rng.randrange(max(1, len(entities) - 1))
    selected_nodes = [root]
    selected_edges: List[SimEdge] = []
    depths: Dict[int, int] = {root: 1}

    frontier = list(adj[root])
    target_size = rng.randint(2, min(10, len(entities)))
    while frontier and len(selected_nodes) < target_size:
        idx = rng.randrange(len(frontier))
        ed = frontier.pop(idx)
        if ed.child not in depths:
            selected_nodes.append(ed.child)
            selected_edges.append(ed)
            depths[ed.child] = depths[ed.parent] + 1
            frontier.extend(adj[ed.child])

    if len(selected_edges) == 0:
        return None

    V = len(selected_nodes)
    E = len(selected_edges)
    node_pos = {ent_id: i for i, ent_id in enumerate(selected_nodes)}
    max_depth = max(depths.values())

    # Subtree sizes
    subtree_sz = {i: 1 for i in selected_nodes}
    for ed in reversed(selected_edges):
        subtree_sz[ed.parent] += subtree_sz[ed.child]

    # Sample query predicates & online EWMA telemetry noise
    node_op_info = []
    ewma_stats = []
    true_selectivity = []
    for ent_id in selected_nodes:
        ent = entities[ent_id]
        has_filter = 1 if rng.random() < 0.55 else 0
        op_eq = 1 if (has_filter and rng.random() < 0.6) else 0
        op_range = 1 if (has_filter and (not op_eq or rng.random() < 0.3)) else 0
        op_other = 1 if (has_filter and not op_eq and not op_range) else 0
        has_cel = 1 if rng.random() < 0.2 else 0
        has_limit = 1 if rng.random() < 0.25 else 0

        if has_filter:
            sel = rng.uniform(0.005, 0.35)
        else:
            sel = 1.0
        # Noisy online EWMA observations (as seen in NodeRuntimeTelemetry)
        noise = rng.uniform(0.85, 1.15)
        ewma_base = ent.base_ms * noise
        ewma_slope = ent.key_slope_ms * rng.uniform(0.85, 1.15)
        est_rows = max(1.0, ent.total_rows * sel * rng.uniform(0.85, 1.15))
        if has_limit:
            est_rows = min(est_rows, rng.choice([5.0, 10.0, 25.0]))
            sel = min(sel, est_rows / max(1.0, ent.total_rows))

        samples = rng.randint(15, 120)
        node_op_info.append((has_filter, op_eq, op_range, op_other, has_cel, has_limit))
        ewma_stats.append((ewma_base, ewma_slope, est_rows, sel, samples))
        true_selectivity.append(sel)

    # Compute store degree (concurrency exposure) per node
    store_counts: Dict[int, int] = {}
    for ent_id in selected_nodes:
        sid = entities[ent_id].store_id
        store_counts[sid] = store_counts.get(sid, 0) + 1

    # Build exact 18D node feature vectors (matching feature-extractor.ts)
    node_feats = np.zeros((V, NODE_FEAT_DIM), dtype=np.float32)
    for i, ent_id in enumerate(selected_nodes):
        d = depths[ent_id]
        deg = (1 if ent_id != root else 0) + sum(1 for ed in selected_edges if ed.parent == ent_id)
        hf, oeq, ora, oot, hcel, hlim = node_op_info[i]
        eb, es, er, sel, smp = ewma_stats[i]
        node_feats[i, 0] = d / max(1, max_depth)
        node_feats[i, 1] = 1.0 if d == 1 else 0.0
        node_feats[i, 2] = 1.0 if d == 2 else 0.0
        node_feats[i, 3] = 1.0 if d == 3 else 0.0
        node_feats[i, 4] = 1.0 if d >= 4 else 0.0
        node_feats[i, 5] = subtree_sz[ent_id] / V
        node_feats[i, 6] = min(1.0, deg / 4.0)
        node_feats[i, 7] = hf
        node_feats[i, 8] = oeq
        node_feats[i, 9] = ora
        node_feats[i, 10] = oot
        node_feats[i, 11] = hcel
        node_feats[i, 12] = hlim
        node_feats[i, 13] = sel
        node_feats[i, 14] = math.log1p(max(0.0, eb)) / 6.0
        node_feats[i, 15] = math.log1p(max(0.0, es * 100.0)) / 6.0
        node_feats[i, 16] = math.log1p(max(0.0, er)) / 12.0
        node_feats[i, 17] = min(1.0, smp / 50.0)

    # Same-store pairs
    same_store_pairs: List[Tuple[int, int]] = []
    for i in range(V):
        for j in range(i + 1, V):
            if entities[selected_nodes[i]].store_id == entities[selected_nodes[j]].store_id:
                same_store_pairs.append((i, j))

    # Edge features (12D) + edge endpoints
    edge_feats = np.zeros((E, EDGE_FEAT_DIM), dtype=np.float32)
    edge_pairs: List[Tuple[int, int]] = []
    for e_idx, ed in enumerate(selected_edges):
        p_i = node_pos[ed.parent]
        c_i = node_pos[ed.child]
        edge_pairs.append((p_i, c_i))

        p_ent = entities[ed.parent]
        c_ent = entities[ed.child]
        _, _, p_rows, p_sel, _ = ewma_stats[p_i]
        _, _, c_rows, c_sel, _ = ewma_stats[c_i]

        ewma_fan = ed.true_fanout * rng.uniform(0.85, 1.15)
        overfetch = max(1.0, 1.0 + 0.45 * max(0.0, ewma_fan - 1.0)) if ed.is_list else 1.0
        same_st = 1.0 if p_ent.store_id == c_ent.store_id else 0.0

        edge_feats[e_idx, 0] = 1.0 if ed.is_list else 0.0
        edge_feats[e_idx, 1] = 1.0 if ed.can_prune else 0.0
        edge_feats[e_idx, 2] = 1.0 if ed.has_p2c else 0.0
        edge_feats[e_idx, 3] = 1.0 if ed.has_c2p else 0.0
        edge_feats[e_idx, 4] = 1.0 if (ed.has_p2c and ed.has_c2p) else 0.0
        edge_feats[e_idx, 5] = math.log1p(max(0.0, ewma_fan)) / 5.0
        edge_feats[e_idx, 6] = math.log1p(max(0.0, overfetch)) / 3.0
        edge_feats[e_idx, 7] = same_st
        edge_feats[e_idx, 8] = p_sel
        edge_feats[e_idx, 9] = c_sel
        edge_feats[e_idx, 10] = math.log1p(max(0.0, p_rows)) / 12.0
        edge_feats[e_idx, 11] = math.log1p(max(0.0, c_rows)) / 12.0

    # Multi-hop cascaded selectivity propagation from ancestors (which 1-hop AnalyticalLinear misses)
    ancestor_sel = {0: 1.0}
    for ed in selected_edges:
        p_i = node_pos[ed.parent]
        c_i = node_pos[ed.child]
        ancestor_sel[c_i] = ancestor_sel.get(p_i, 1.0) * true_selectivity[p_i]

    # Ground-truth residual log-multiplier targets relative to AnalyticalLinearCostModel
    # Node target (7): [log_stand_ms, log_cont, log_par_ms, log_par_rows, log_child_ms, log_child_rows, log_bytes]
    node_targets = np.zeros((V, 7), dtype=np.float32)
    for i, ent_id in enumerate(selected_nodes):
        ent = entities[ent_id]
        eb, es, er, sel, _ = ewma_stats[i]
        conc = store_counts[ent.store_id] - 1

        # H1: Queuing contention surges super-linearly when concurrent store access exceeds pool_cap
        if conc > 0:
            load_ratio = (conc + 1) / max(1, ent.pool_cap)
            if load_ratio > 0.75:
                cont_mult = 1.0 + 1.8 * ((load_ratio - 0.5) ** 1.6)
            else:
                cont_mult = 0.85
        else:
            cont_mult = 1.0

        # H4: Upstream filter cache coupling
        p_ed = next((ed for ed in selected_edges if ed.child == ent_id), None)
        cache_penalty = 1.0
        if ent.store_kind == "cache" and p_ed is not None:
            p_i = node_pos[p_ed.parent]
            if node_op_info[p_i][0] == 1:  # upstream filtered -> colder cache keys
                cache_penalty = 1.0 + (1.0 - ent.cache_hit_prob) * 2.4

        # H3 + multi-hop cascade: Correlation & upstream ancestor selectivity adjustment
        corr_row_mult_par = p_ed.corr_factor if (p_ed and node_op_info[i][0] and node_op_info[node_pos[p_ed.parent]][0]) else 1.0
        if p_ed is not None:
            p_i = node_pos[p_ed.parent]
            cascaded_par_mult = ancestor_sel.get(p_i, 1.0) * corr_row_mult_par
        else:
            cascaded_par_mult = corr_row_mult_par

        c_eds = [ed for ed in selected_edges if ed.parent == ent_id]
        corr_row_mult_child = (
            min(ed.corr_factor for ed in c_eds)
            if (c_eds and node_op_info[i][0] and any(node_op_info[node_pos[ed.child]][0] for ed in c_eds))
            else 1.0
        )

        # H2: CEL & wide-row memory pressure
        cel_mult = 1.18 if node_op_info[i][4] else 1.0
        byte_mult = 1.0 + 0.08 * math.log1p(ent.bytes_per_row / 120.0)

        node_targets[i, 0] = math.log(max(0.2, min(4.0, cel_mult)))
        node_targets[i, 1] = math.log(max(0.2, min(6.0, cont_mult)))
        node_targets[i, 2] = math.log(max(0.2, min(5.0, cache_penalty * cel_mult)))
        node_targets[i, 3] = math.log(max(0.10, min(4.0, cascaded_par_mult)))
        node_targets[i, 4] = math.log(max(0.2, min(5.0, cel_mult)))
        node_targets[i, 5] = math.log(max(0.2, min(4.0, corr_row_mult_child)))
        node_targets[i, 6] = math.log(max(0.3, min(3.0, byte_mult)))

    # Edge target (4): [log_prune_extra_ms, log_prune_bytes_mult, log_stitch_ms, log_spec_bytes]
    edge_targets = np.zeros((E, 4), dtype=np.float32)
    for e_idx, ed in enumerate(selected_edges):
        p_i = node_pos[ed.parent]
        c_i = node_pos[ed.child]
        p_ent = entities[ed.parent]
        c_ent = entities[ed.child]
        fan = max(1.0, ed.true_fanout)
        if ed.is_list:
            # H2: Non-linear 1:N join & StitchingEngine amplification
            prune_ms_mult = min(5.5, 0.9 + 0.35 * (fan ** 0.55) + 0.1 * depths[ed.child])
            prune_bytes_mult = min(4.5, (fan ** 0.68) / max(1.0, 1.0 + 0.45 * (fan - 1.0)) * (p_ent.bytes_per_row / max(60.0, c_ent.bytes_per_row) * 0.6 + 0.65))
            stitch_mult = min(3.5, 1.0 + 0.18 * math.log1p(fan) * (depths[ed.child] / max(1, max_depth)))
        else:
            prune_ms_mult = 0.85
            prune_bytes_mult = 1.05
            stitch_mult = 0.95

        spec_bytes_mult = max(0.35, min(2.2, ed.corr_factor if node_op_info[c_i][0] else 1.0))

        edge_targets[e_idx, 0] = math.log(max(0.2, prune_ms_mult))
        edge_targets[e_idx, 1] = math.log(max(0.3, prune_bytes_mult))
        edge_targets[e_idx, 2] = math.log(max(0.3, stitch_mult))
        edge_targets[e_idx, 3] = math.log(max(0.3, spec_bytes_mult))

    return {
        "node_feats": node_feats,
        "edge_feats": edge_feats,
        "edge_pairs": edge_pairs,
        "same_store_pairs": same_store_pairs,
        "node_targets": node_targets,
        "edge_targets": edge_targets,
    }


def generate_dataset(num_schemas: int = 220, queries_per_schema: int = 55, seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    traces: List[Dict[str, Any]] = []
    for s_idx in range(num_schemas):
        entities, edges = generate_procedural_schema(rng, s_idx)
        generated = 0
        attempts = 0
        while generated < queries_per_schema and attempts < queries_per_schema * 4:
            attempts += 1
            tr = sample_query_trace(rng, entities, edges)
            if tr is not None:
                traces.append(tr)
                generated += 1
    return traces


if __name__ == "__main__":
    data = generate_dataset(num_schemas=10, queries_per_schema=10)
    print(f"Sampled {len(data)} traces cleanly. Example node_feats shape:", data[0]["node_feats"].shape)


# ==============================================================================
# Stage-1 Augmented Counterfactual & Dominance Generator (30D / 20D Schema-Agnostic)
# ==============================================================================

CF_NODE_DIM = 30
CF_EDGE_DIM = 20


def _sample_op_dirichlet(rng: random.Random, equality_only: bool = False) -> Tuple[float, ...]:
    if equality_only:
        return (1.0, 0.0, 0.0, 0.0, 0.0)
    # Draw Dirichlet-like operator mix probabilities per schema/query
    gammas = [rng.gammavariate(0.85, 1.0) for _ in range(5)]
    tot = sum(gammas) + 1e-9
    return tuple(g / tot for g in gammas)


def _mode_to_ctx(mode_idx: int) -> int:
    # cand idx: 0:PRUNE_JOIN, 1:CHAIN_TOP_DOWN, 2:CHAIN_BOTTOM_UP, 3:SPECULATE_PARALLEL
    # ctx idx:  0:ROOT, 1:PRUNE_JOIN, 2:CHAIN_TOP_DOWN, 3:CHAIN_BOTTOM_UP, 4:SPECULATE_PARALLEL
    return mode_idx + 1


def generate_counterfactual_schema(rng: random.Random, schema_idx: int) -> Tuple[List[SimEntity], List[SimEdge]]:
    n_entities = rng.randint(3, 8)
    n_stores = rng.randint(1, min(4, n_entities))

    # Concurrency augmentation across poolCap & httpWorkers in {1, 2, 4, 8, 16}
    cap_choices = [1, 2, 4, 8, 16]
    store_kinds = []
    store_caps = []
    for _ in range(n_stores):
        kind = rng.choice(["pool_db", "pool_db", "cache", "http_api"])
        store_kinds.append(kind)
        if kind == "pool_db":
            store_caps.append(rng.choice(cap_choices))
        elif kind == "cache":
            store_caps.append(64)
        else:
            store_caps.append(rng.choice([1, 2, 4, 8, 16]))

    # Latency-heterogeneity augmentation: scale resolver latency ratios [0.01, 100.0]
    lat_global_scale = 10 ** rng.uniform(-0.7, 0.7)
    entities: List[SimEntity] = []
    for i in range(n_entities):
        s_id = rng.randrange(n_stores)
        s_kind = store_kinds[s_id]
        total_rows = float(int(10 ** rng.uniform(1.6, 4.8)))
        bytes_per_row = rng.uniform(60.0, 2600.0)  # exposes wide parent / narrow child regimes
        per_node_het = rng.uniform(0.05, 8.0) * lat_global_scale
        if s_kind == "cache":
            base_ms = max(0.3, rng.uniform(0.3, 1.5) * min(3.0, per_node_het))
            key_slope = rng.uniform(0.002, 0.015)
            hit_prob = rng.uniform(0.45, 0.92)
        elif s_kind == "pool_db":
            base_ms = max(1.0, rng.uniform(2.0, 14.0) * per_node_het)
            key_slope = rng.uniform(0.01, 0.10)
            hit_prob = 0.0
        else:
            base_ms = max(4.0, rng.uniform(15.0, 80.0) * per_node_het)
            key_slope = rng.uniform(0.03, 0.25)
            hit_prob = 0.0

        entities.append(
            SimEntity(
                idx=i,
                total_rows=total_rows,
                bytes_per_row=bytes_per_row,
                store_id=s_id,
                store_kind=s_kind,
                pool_cap=store_caps[s_id],
                base_ms=base_ms,
                key_slope_ms=key_slope,
                cache_hit_prob=hit_prob,
            )
        )

    edges: List[SimEdge] = []
    for c in range(1, n_entities):
        if schema_idx % 2 == 0 and c > 1 and rng.random() < 0.65:
            p = c - 1
        else:
            p = rng.randrange(c)
        is_list = rng.random() < 0.55
        can_prune = rng.random() < 0.72
        has_p2c = rng.random() < 0.90
        has_c2p = rng.random() < 0.70
        true_fanout = rng.uniform(1.5, 45.0) if is_list else rng.uniform(0.65, 1.0)
        corr_factor = rng.choice([1.0, 1.0, rng.uniform(0.35, 0.7), rng.uniform(1.3, 2.2)])
        edges.append(
            SimEdge(
                parent=p,
                child=c,
                is_list=is_list,
                can_prune=can_prune,
                has_p2c=has_p2c,
                has_c2p=has_c2p,
                true_fanout=true_fanout,
                corr_factor=corr_factor,
            )
        )
    return entities, edges


def _sim_analytical_base_eval(
    V: int,
    E: int,
    edge_pairs: List[Tuple[int, int]],
    modes: List[int],
    is_list_arr: List[bool],
    ewma_base_ms: List[float],
    ewma_rows: List[float],
    ewma_bpr: List[float],
    ewma_sel: List[float],
    ewma_fanout: List[float],
    ewma_cont_slope: List[float],
    store_ids: List[int],
    stitch_ms_per_rec: float,
    mod_rets: Optional[List[float]] = None,
    ewma_key_slope: Optional[List[float]] = None,
) -> Optional[Tuple[float, float, List[float]]]:
    # Mirror packages/core/src/planner/non-greedy/cost-models.ts + pareto-search.ts evaluateEdgeModes without residuals
    pruned_by = [-1] * V
    for e, m in enumerate(modes):
        if m == 0:  # PRUNE_JOIN
            p, c = edge_pairs[e]
            pruned_by[c] = p

    def get_active(u: int) -> int:
        cur = u
        guard = 0
        while pruned_by[cur] != -1 and guard < V:
            cur = pruned_by[cur]
            guard += 1
        return cur

    deps: List[List[int]] = [[] for _ in range(V)]
    succs: List[List[int]] = [[] for _ in range(V)]
    in_deg = [0] * V
    is_active = [pruned_by[i] == -1 for i in range(V)]

    for e, m in enumerate(modes):
        if m in (0, 3):  # PRUNE_JOIN or SPECULATE_PARALLEL
            continue
        p_act = get_active(edge_pairs[e][0])
        c_act = get_active(edge_pairs[e][1])
        if p_act == c_act:
            continue
        fr, to = (p_act, c_act) if m == 1 else (c_act, p_act)
        if to not in succs[fr]:
            succs[fr].append(to)
            deps[to].append(fr)
            in_deg[to] += 1

    topo: List[int] = []
    q = [i for i in range(V) if is_active[i] and in_deg[i] == 0]
    rem = list(in_deg)
    while q:
        u = q.pop(0)
        topo.append(u)
        for v in succs[u]:
            rem[v] -= 1
            if rem[v] == 0:
                q.append(v)

    if len(topo) < sum(1 for x in is_active if x):
        return None

    prune_sel = [1.0] * V
    for e, m in enumerate(modes):
        if m == 0:
            p_act = get_active(edge_pairs[e][0])
            c_idx = edge_pairs[e][1]
            c_sel = max(0.12, min(1.0, ewma_sel[c_idx]))
            # Active filter check matches feature-extractor vec[7] (> 0.5 -> ewma_sel < 0.60 approx)
            if ewma_sel[c_idx] < 0.60:
                prune_sel[p_act] *= max(0.18, c_sel)

    # Compute standalone & parent-chain tables matching cost-models.ts (root uses standalone)
    incoming_edge = [-1] * V
    for e, (_, c) in enumerate(edge_pairs):
        incoming_edge[c] = e

    st_db_rows = [max(1.0, ewma_rows[i] * ewma_sel[i]) for i in range(V)]
    m_ret_arr = [mod_rets[i] if mod_rets else 1.0 for i in range(V)]
    st_ret_rows = [max(1.0, st_db_rows[i] * m_ret_arr[i]) for i in range(V)]
    pc_db_rows = [0.0] * V
    pc_ret_rows = [0.0] * V
    pc_base_ms = [0.0] * V
    pc_bytes = [0.0] * V

    for i in range(V):
        pe = incoming_edge[i]
        k_slope = ewma_key_slope[i] if ewma_key_slope else 0.02
        if pe == -1:
            pc_db_rows[i] = st_db_rows[i]
            pc_ret_rows[i] = st_ret_rows[i]
            pc_base_ms[i] = ewma_base_ms[i]
            pc_bytes[i] = st_db_rows[i] * ewma_bpr[i]
        else:
            p = edge_pairs[pe][0]
            est_in = max(1.0, pc_ret_rows[p])
            fan = max(0.5, ewma_fanout[pe])
            pc_db_rows[i] = min(st_db_rows[i], max(1.0, est_in * fan * ewma_sel[i]))
            pc_ret_rows[i] = max(1.0, pc_db_rows[i] * m_ret_arr[i])
            pc_base_ms[i] = ewma_base_ms[i] + k_slope * min(250.0, est_in)
            pc_bytes[i] = pc_db_rows[i] * ewma_bpr[i]

    node_base = [0.0] * V
    node_cont = [0.0] * V
    total_bytes = 0.0
    total_stitch = 0.0

    for i in range(V):
        if not is_active[i]:
            continue
        const_p = any(modes[e] == 1 and get_active(edge_pairs[e][1]) == i for e in range(E))
        const_c = any(modes[e] == 2 and get_active(edge_pairs[e][0]) == i for e in range(E))
        if const_c:
            b_bytes = st_db_rows[i] * ewma_bpr[i] * 0.25
            ms = ewma_base_ms[i] * 0.72
        elif const_p:
            b_bytes = pc_bytes[i]
            ms = pc_base_ms[i]
        else:
            b_bytes = st_db_rows[i] * ewma_bpr[i]
            ms = ewma_base_ms[i]
        node_base[i] = ms * (0.4 + 0.6 * prune_sel[i])
        node_cont[i] = ewma_cont_slope[i]
        total_bytes += b_bytes * prune_sel[i]

    for e, m in enumerate(modes):
        p, c = edge_pairs[e]
        p_act = get_active(p)
        p_r = pc_ret_rows[p]
        c_ret_r = pc_ret_rows[c]
        fan = max(1.0, ewma_fanout[e])
        if m != 0:
            total_stitch += (p_r + c_ret_r) * stitch_ms_per_rec
        else:
            c_has_flt = ewma_sel[c] < 0.60
            c_sel_eff = max(0.02, min(1.0, ewma_sel[c])) if c_has_flt else 1.0
            est_joined = p_r * c_sel_eff * fan
            join_scale = min(12.0, 1.0 + max(0.0, (est_joined - 40.0) / 160.0))
            node_base[p_act] += (0.4 + 0.12 * math.log1p(fan)) * join_scale
            p_w = max(16.0, ewma_bpr[p])
            c_w = max(16.0, ewma_bpr[c])
            width_overfetch = max(1.0, 1.0 + 0.65 * (p_w / c_w)) if is_list_arr[e] else 1.0
            total_bytes += pc_bytes[c] * width_overfetch

    start_ms = [0.0] * V
    finish_ms = [0.0] * V
    for u in topo:
        earliest = max((finish_ms[d] for d in deps[u]), default=0.0)
        start_ms[u] = earliest
        finish_ms[u] = earliest + node_base[u]

    makespan = 0.0
    crit_sink = -1
    crit_parent: Dict[int, int] = {}
    for u in topo:
        earliest = 0.0
        best_d = -1
        for d in deps[u]:
            if finish_ms[d] > earliest:
                earliest = finish_ms[d]
                best_d = d
        if best_d != -1:
            crit_parent[u] = best_d
        conc = 0
        for other in topo:
            if other != u and store_ids[u] == store_ids[other]:
                if start_ms[other] < earliest + node_base[u] and finish_ms[other] > earliest:
                    conc += 1
        eff = node_base[u] + conc * node_cont[u]
        finish_ms[u] = earliest + eff
        if finish_ms[u] > makespan:
            makespan = finish_ms[u]
            crit_sink = u

    crit_nodes = set()
    cur_c = crit_sink
    while cur_c != -1:
        crit_nodes.add(cur_c)
        cur_c = crit_parent.get(cur_c, -1)

    crit_w = []
    for e, m in enumerate(modes):
        target_u = get_active(edge_pairs[e][0]) if m == 2 else get_active(edge_pairs[e][1])
        crit_w.append(1.0 if target_u in crit_nodes else 0.0)

    return makespan + total_stitch, total_bytes, crit_w


def sample_counterfactual_query(
    rng: random.Random,
    entities: List[SimEntity],
    edges: List[SimEdge],
    equality_only: bool = False,
) -> Optional[Dict[str, Any]]:
    adj: Dict[int, List[SimEdge]] = {e.idx: [] for e in entities}
    for ed in edges:
        adj[ed.parent].append(ed)

    root_id = 0 if len(entities) <= 4 else rng.randrange(max(1, len(entities) // 2))
    sub_nodes = [root_id]
    sub_edges: List[SimEdge] = []
    target_size = rng.randint(3, min(6, len(entities)))

    frontier = list(adj[root_id])
    while frontier and len(sub_nodes) < target_size:
        ed = rng.choice(frontier)
        frontier.remove(ed)
        if ed.child not in sub_nodes:
            sub_nodes.append(ed.child)
            sub_edges.append(ed)
            frontier.extend(adj[ed.child])

    if len(sub_edges) < 1:
        return None

    idx_map = {orig_i: k for k, orig_i in enumerate(sub_nodes)}
    V = len(sub_nodes)
    E = len(sub_edges)

    depths = {root_id: 1}
    subtree = {n: 1 for n in sub_nodes}
    for ed in sub_edges:
        depths[ed.child] = depths.get(ed.parent, 1) + 1
    for ed in reversed(sub_edges):
        subtree[ed.parent] = subtree.get(ed.parent, 1) + subtree.get(ed.child, 1)
    max_depth = max(depths.values())

    op_mix = _sample_op_dirichlet(rng, equality_only=equality_only)
    use_sfmp = rng.random() < 0.65  # Symmetric SFMP dropout: model learns both with-SFMP and no-SFMP regimes
    node_ops = []
    true_sel = []
    ewma_sel = []
    true_rows = []
    ewma_rows = []
    true_bpr = []
    ewma_bpr = []
    mod_rets = []
    ewma_rows_var = []
    ewma_width_var = []
    ewma_base_ms = []
    ewma_cont_slope = []
    node_card_targs = []
    node_width_targs = []

    node_feats = np.zeros((V, CF_NODE_DIM), dtype=np.float32)
    edge_feats = np.zeros((E, CF_EDGE_DIM), dtype=np.float32)

    for k, orig_i in enumerate(sub_nodes):
        ent = entities[orig_i]
        op_draw = rng.random()
        has_active = 1.0 if op_draw < 0.72 else 0.0
        op_eq = 1.0 if (has_active and rng.random() < op_mix[0] + 0.35) else 0.0
        op_range = 1.0 if (has_active and not op_eq and not equality_only) else 0.0
        op_other = 1.0 if (has_active and not op_eq and not op_range and not equality_only) else 0.0
        has_cel = 1.0 if (not equality_only and rng.random() < op_mix[3] * 0.5) else 0.0
        has_limit = 1.0 if (not equality_only and rng.random() < op_mix[4] * 0.5) else 0.0

        # SpanQL primitive attribute type encoding matching feature-extractor.ts [25..29]
        if op_range:
            is_str, is_num, is_bool, is_id = 0.0, 1.0, 0.0, 0.0
        elif op_eq:
            kind_r = rng.random()
            if kind_r < 0.45:
                is_str, is_num, is_bool, is_id = 1.0, 0.0, 0.0, 0.0
            elif kind_r < 0.70:
                is_str, is_num, is_bool, is_id = 0.0, 0.0, 0.0, 1.0
            elif kind_r < 0.85:
                is_str, is_num, is_bool, is_id = 0.0, 0.0, 1.0, 0.0
            else:
                is_str, is_num, is_bool, is_id = 0.0, 1.0, 0.0, 0.0
        else:
            is_str, is_num, is_bool, is_id = 0.0, 0.0, 0.0, 0.0

        out_edges = [ed for ed in sub_edges if ed.parent == orig_i]
        n_list_out = sum(1 for ed in out_edges if ed.is_list)
        frac_list = min(1.0, (n_list_out + rng.randint(0, 1)) / max(2, len(out_edges) + 3))

        sel_q = rng.uniform(0.03, 0.28) if op_eq else (rng.uniform(0.15, 0.55) if op_range else rng.uniform(0.65, 1.0))
        # Decoupled pre-modifier DB rows vs post-modifier retention ratio (CEL / limit)
        mod_ret = 1.0
        if has_cel and has_limit:
            mod_ret = rng.uniform(0.06, 0.35)
        elif has_limit:
            mod_ret = rng.uniform(0.10, 0.45)
        elif has_cel:
            mod_ret = rng.uniform(0.20, 0.65)
        ewma_mod_ret = max(0.01, min(1.0, mod_ret * rng.uniform(0.85, 1.15))) if mod_ret < 1.0 else 1.0

        # SFMP selectivity is tighter and exact prior; profiler-only uses noisier EWMA
        sfmp_sel = min(1.0, max(0.005, sel_q * rng.uniform(0.92, 1.08)))
        noisy_sel = min(1.0, max(0.02, sel_q * rng.uniform(0.75, 1.35)))
        eff_sel = sfmp_sel if use_sfmp else noisy_sel

        q_rows = max(1.0, ent.total_rows * sel_q * rng.uniform(0.45, 1.55))
        prof_rows = (
            max(1.0, ent.total_rows * sfmp_sel)
            if use_sfmp
            else max(1.0, ent.total_rows * rng.uniform(0.18, 0.65) * rng.uniform(0.7, 1.4))
        )
        # Pre-modifier width (no longer corrupted by CEL/limit clipping!)
        q_bpr = ent.bytes_per_row * rng.uniform(0.75, 1.25)
        prof_bpr = ent.bytes_per_row * rng.uniform(0.85, 1.15)

        r_std = prof_rows * rng.uniform(0.12, 0.65)
        w_std = prof_bpr * rng.uniform(0.05, 0.25)
        cont_slope = rng.uniform(1.5, 5.5) if ent.store_kind == "pool_db" else rng.uniform(0.2, 2.0)

        node_ops.append((has_active, op_eq, op_range, op_other, has_cel, has_limit))
        true_sel.append(sel_q)
        ewma_sel.append(eff_sel)
        # True rows seen by DB is q_rows; retained rows downstream = q_rows * mod_ret
        true_rows.append(q_rows)
        ewma_rows.append(prof_rows)
        true_bpr.append(q_bpr)
        ewma_bpr.append(prof_bpr)
        mod_rets.append(ewma_mod_ret)
        ewma_rows_var.append(r_std ** 2)
        ewma_width_var.append(w_std ** 2)
        ewma_base_ms.append(ent.base_ms * rng.uniform(0.85, 1.30))
        ewma_cont_slope.append(cont_slope)

        c_targ = max(-2.0, min(2.0, math.log((q_rows + 0.5) / (prof_rows + 0.5))))
        w_targ = max(-1.5, min(1.5, math.log((q_bpr + 8.0) / (prof_bpr + 8.0))))
        node_card_targs.append(c_targ)
        node_width_targs.append(w_targ)

        deg = (1 if k > 0 else 0) + sum(1 for ed in sub_edges if ed.parent == orig_i)
        d = depths[orig_i]
        node_feats[k, 0] = d / max(1, max_depth)
        node_feats[k, 1] = 1.0 if d == 1 else 0.0
        node_feats[k, 2] = 1.0 if d == 2 else 0.0
        node_feats[k, 3] = 1.0 if d == 3 else 0.0
        node_feats[k, 4] = 1.0 if d >= 4 else 0.0
        node_feats[k, 5] = subtree[orig_i] / V
        node_feats[k, 6] = min(1.0, deg / 4.0)
        node_feats[k, 7] = has_active
        node_feats[k, 8] = op_eq
        node_feats[k, 9] = op_range
        node_feats[k, 10] = op_other
        node_feats[k, 11] = has_cel
        node_feats[k, 12] = has_limit
        node_feats[k, 13] = eff_sel
        node_feats[k, 14] = math.log1p(ewma_base_ms[-1]) / 6.0
        node_feats[k, 15] = math.log1p(ent.key_slope_ms * 100.0) / 6.0
        node_feats[k, 16] = math.log1p(prof_rows) / 12.0
        node_feats[k, 17] = 1.0
        node_feats[k, 18] = math.log1p(max(1.0, prof_bpr)) / 8.0
        node_feats[k, 19] = math.log1p(w_std) / 8.0
        node_feats[k, 20] = math.log1p(r_std) / 12.0
        node_feats[k, 21] = math.log1p(cont_slope) / 5.0
        node_feats[k, 22] = 1.0 if use_sfmp else 0.0
        node_feats[k, 23] = (math.log1p(ent.total_rows) / 12.0) if use_sfmp else 0.0
        node_feats[k, 24] = ewma_mod_ret
        node_feats[k, 25] = is_str
        node_feats[k, 26] = is_num
        node_feats[k, 27] = is_bool
        node_feats[k, 28] = is_id
        node_feats[k, 29] = frac_list

    edge_pairs: List[Tuple[int, int]] = []
    incoming_edge = [-1] * V
    for e_idx, ed in enumerate(sub_edges):
        p_i, c_i = idx_map[ed.parent], idx_map[ed.child]
        edge_pairs.append((p_i, c_i))
        incoming_edge[c_i] = e_idx

    parent_edge_indices: List[int] = []
    ewma_fanout: List[float] = []
    is_list_arr: List[bool] = []
    eligible_modes: List[List[int]] = []

    for e_idx, ed in enumerate(sub_edges):
        p_i, c_i = edge_pairs[e_idx]
        p_edge_idx = incoming_edge[p_i]
        parent_edge_indices.append(p_edge_idx)
        p_ent = entities[ed.parent]
        c_ent = entities[ed.child]
        same_st = 1.0 if p_ent.store_id == c_ent.store_id else 0.0
        sfmp_bf = ed.true_fanout * rng.uniform(0.92, 1.08)
        e_fan = sfmp_bf if use_sfmp else (ed.true_fanout * rng.uniform(0.75, 1.35))
        ewma_fanout.append(e_fan)
        is_list_arr.append(ed.is_list)

        pw = max(1.0, ewma_bpr[p_i])
        cw = max(1.0, ewma_bpr[c_i])
        ov_ratio = (1.0 + pw / cw) if ed.is_list else 1.05

        edge_feats[e_idx, 0] = 1.0 if ed.is_list else 0.0
        edge_feats[e_idx, 1] = 1.0 if ed.can_prune else 0.0
        edge_feats[e_idx, 2] = 1.0 if ed.has_p2c else 0.0
        edge_feats[e_idx, 3] = 1.0 if ed.has_c2p else 0.0
        edge_feats[e_idx, 4] = 1.0 if (ed.has_p2c and ed.has_c2p) else 0.0
        edge_feats[e_idx, 5] = math.log1p(e_fan) / 5.0
        edge_feats[e_idx, 6] = math.log1p(ov_ratio) / 3.0
        edge_feats[e_idx, 7] = same_st
        edge_feats[e_idx, 8] = ewma_sel[p_i]
        edge_feats[e_idx, 9] = ewma_sel[c_i]
        edge_feats[e_idx, 10] = math.log1p(ewma_rows[p_i]) / 12.0
        edge_feats[e_idx, 11] = math.log1p(ewma_rows[c_i]) / 12.0
        edge_feats[e_idx, 12] = math.log1p(pw) / 8.0
        edge_feats[e_idx, 13] = math.log1p(cw) / 8.0
        edge_feats[e_idx, 14] = min(4.0, math.log1p(pw / cw)) / 2.0
        edge_feats[e_idx, 15] = 1.0 if p_edge_idx == -1 else 0.0
        edge_feats[e_idx, 16] = 1.0 if use_sfmp else 0.0
        edge_feats[e_idx, 17] = (math.log1p(sfmp_bf) / 5.0) if use_sfmp else 0.0
        edge_feats[e_idx, 18] = mod_rets[p_i]
        edge_feats[e_idx, 19] = mod_rets[c_i]

        em = []
        if ed.can_prune:
            em.append(0)
        if ed.has_p2c:
            em.append(1)
        if ed.has_c2p:
            em.append(2)
        em.append(3)
        eligible_modes.append(em)

    same_store_pairs: List[Tuple[int, int]] = []
    store_ids = [entities[orig].store_id for orig in sub_nodes]
    for i in range(V):
        for j in range(i + 1, V):
            if store_ids[i] == store_ids[j]:
                same_store_pairs.append((i, j))

    # Base scale denominators matching TS CounterfactualResidualCostModel (parent-chain scale)
    pc_ret_scale = [max(1.0, ewma_rows[0] * ewma_sel[0] * mod_rets[0])] + [0.0] * (V - 1)
    pc_db_scale = [max(1.0, ewma_rows[0] * ewma_sel[0])] + [0.0] * (V - 1)
    for k_i in range(1, V):
        pe_k = parent_edge_indices[k_i - 1] if (k_i - 1) < len(parent_edge_indices) else -1
        # Find actual incoming edge for node k_i
        in_e = next((ei for ei, (_, ci) in enumerate(edge_pairs) if ci == k_i), -1)
        if in_e == -1:
            pc_db_scale[k_i] = max(1.0, ewma_rows[k_i] * ewma_sel[k_i])
            pc_ret_scale[k_i] = max(1.0, pc_db_scale[k_i] * mod_rets[k_i])
        else:
            pi = edge_pairs[in_e][0]
            e_in = max(1.0, pc_ret_scale[pi])
            fan_i = max(0.5, ewma_fanout[in_e])
            pc_db_scale[k_i] = min(max(1.0, ewma_rows[k_i] * ewma_sel[k_i]), max(1.0, e_in * fan_i * ewma_sel[k_i]))
            pc_ret_scale[k_i] = max(1.0, pc_db_scale[k_i] * mod_rets[k_i])

    base_scale_ms = []
    base_scale_bytes = []
    for ei, (pi, ci) in enumerate(edge_pairs):
        k_sl = entities[sub_nodes[ci]].key_slope_ms
        base_scale_ms.append(max(1.0, ewma_base_ms[ci] + k_sl * min(250.0, max(1.0, pc_ret_scale[pi]))))
        base_scale_bytes.append(max(512.0, pc_db_scale[ci] * ewma_bpr[ci]))

    ewma_ks = [entities[sub_nodes[i]].key_slope_ms for i in range(V)]

    # Enumerate up to 32 valid plans and simulate real calibrated physics (H1/H2/H4)
    all_combos: List[List[int]] = []
    cur = [0] * E

    def gen_modes(d: int) -> None:
        if len(all_combos) >= 32:
            return
        if d == E:
            res = _sim_analytical_base_eval(
                V, E, edge_pairs, cur, is_list_arr, ewma_base_ms, ewma_rows,
                ewma_bpr, ewma_sel, ewma_fanout, ewma_cont_slope, store_ids, 0.015, mod_rets, ewma_ks,
            )
            if res is not None:
                all_combos.append(list(cur))
            return
        for m in eligible_modes[d]:
            cur[d] = m
            gen_modes(d + 1)

    gen_modes(0)
    if len(all_combos) < 2:
        return None

    def eval_true_sim_physics(modes: List[int]) -> Optional[Tuple[float, float]]:
        sched = _sim_analytical_base_eval(
            V, E, edge_pairs, modes, is_list_arr, ewma_base_ms, ewma_rows,
            ewma_bpr, ewma_sel, ewma_fanout, ewma_cont_slope, store_ids, 0.015, mod_rets, ewma_ks,
        )
        if sched is None:
            return None

        # True calibrated physical simulator (H1 contention^1.4 + H2 1:N join blowup + H4 cache)
        pruned_by = [-1] * V
        for e, m in enumerate(modes):
            if m == 0:
                pruned_by[edge_pairs[e][1]] = edge_pairs[e][0]

        def get_act(u: int) -> int:
            c_u = u
            g = 0
            while pruned_by[c_u] != -1 and g < V:
                c_u = pruned_by[c_u]
                g += 1
            return c_u

        node_true_ms = [0.0] * V
        node_true_bytes = [0.0] * V
        for i in range(V):
            ent = entities[sub_nodes[i]]
            c_by_p = any(modes[e] == 1 and get_act(edge_pairs[e][1]) == i for e in range(E))
            c_by_c = any(modes[e] == 2 and get_act(edge_pairs[e][0]) == i for e in range(E))
            r_mult = 0.25 if c_by_c else (0.35 if c_by_p else 1.0)
            eff_r = max(1.0, true_rows[i] * r_mult)
            b = eff_r * true_bpr[i]
            ms = ent.base_ms + ent.key_slope_ms * min(250.0, eff_r)
            if ent.store_kind == "cache":
                # H4 upstream filter shifts cache hit rate
                hit = ent.cache_hit_prob if not c_by_p else max(0.15, ent.cache_hit_prob * 0.4)
                ms = hit * 0.4 + (1.0 - hit) * ent.base_ms
                b = b * (hit * 0.25 + (1.0 - hit))
            node_true_ms[i] = ms
            node_true_bytes[i] = b

        total_bytes = sum(node_true_bytes[i] for i in range(V) if pruned_by[i] == -1)
        total_stitch = 0.0
        for e, m in enumerate(modes):
            p, c = edge_pairs[e]
            ed = sub_edges[e]
            p_act = get_act(p)
            c_eff_rows = max(1.0, true_rows[c] * 0.38)
            c_ret_rows = max(1.0, c_eff_rows * mod_rets[c])
            if m != 0:
                total_stitch += c_ret_rows * 0.015 * (1.0 + 0.14 * math.log1p(ed.true_fanout))
            if m == 0:
                p_eff = max(1.0, true_rows[p_act] * mod_rets[p_act] * (0.45 if any(modes[x] == 1 and edge_pairs[x][1] == p_act for x in range(E)) else 1.0))
                fan = max(1.0, ed.true_fanout * (ed.corr_factor if node_ops[c][0] else 1.0))
                if ed.is_list:
                    join_rows = min(p_eff * fan, c_eff_rows * 1.4)
                    # H2 overfetch: 1:N SQL JOIN returns parent_width + child_width columns per joined child row
                    total_bytes += join_rows * (true_bpr[p] * 0.65 + true_bpr[c])
                    node_true_ms[p_act] += 0.35 + 0.18 * math.sqrt(fan)
                else:
                    total_bytes += p_eff * true_bpr[c] * 0.85
                    node_true_ms[p_act] += 0.3

        # H1 calibrated concurrency + semaphore wait
        store_loads: Dict[int, List[int]] = {}
        for i in range(V):
            if pruned_by[i] == -1:
                store_loads.setdefault(store_ids[i], []).append(i)

        # Wave timing mirroring ExecutionEngine dependencies
        deps_m: List[List[int]] = [[] for _ in range(V)]
        succs_m: List[List[int]] = [[] for _ in range(V)]
        indeg = [0] * V
        for e, m in enumerate(modes):
            if m in (0, 3):
                continue
            pa, ca = get_act(edge_pairs[e][0]), get_act(edge_pairs[e][1])
            if pa == ca:
                continue
            fr, to = (pa, ca) if m == 1 else (ca, pa)
            if to not in succs_m[fr]:
                succs_m[fr].append(to)
                deps_m[to].append(fr)
                indeg[to] += 1

        q_t = [i for i in range(V) if pruned_by[i] == -1 and indeg[i] == 0]
        topo_m = []
        rem_t = list(indeg)
        while q_t:
            u = q_t.pop(0)
            topo_m.append(u)
            for v in succs_m[u]:
                rem_t[v] -= 1
                if rem_t[v] == 0:
                    q_t.append(v)

        s_ms = [0.0] * V
        f_ms = [0.0] * V
        for u in topo_m:
            s_ms[u] = max((f_ms[d] for d in deps_m[u]), default=0.0)
            f_ms[u] = s_ms[u] + node_true_ms[u]

        mk = 0.0
        for u in topo_m:
            earl = max((f_ms[d] for d in deps_m[u]), default=0.0)
            conc = 1
            for o in topo_m:
                if o != u and store_ids[o] == store_ids[u] and s_ms[o] < earl + node_true_ms[u] and f_ms[o] > earl:
                    conc += 1
            ent_u = entities[sub_nodes[u]]
            cap = max(1, ent_u.pool_cap)
            active = min(cap, conc)
            queued = max(0, conc - cap)
            lock_pen = (3.2 * ((active - 1) ** 1.4)) if active > 1 else 0.0
            q_wait = queued * (ent_u.base_ms * 0.85)
            f_ms[u] = earl + node_true_ms[u] + lock_pen + q_wait
            if f_ms[u] > mk:
                mk = f_ms[u]

        return mk + total_stitch, max(64.0, total_bytes)

    plans_out = []
    for modes in all_combos:
        sched = _sim_analytical_base_eval(
            V, E, edge_pairs, modes, is_list_arr, ewma_base_ms, ewma_rows,
            ewma_bpr, ewma_sel, ewma_fanout, ewma_cont_slope, store_ids, 0.015, mod_rets, ewma_ks,
        )
        real_ev = eval_true_sim_physics(modes)
        if sched is None or real_ev is None:
            continue
        parent_ctx = [0 if parent_edge_indices[e] == -1 else _mode_to_ctx(modes[parent_edge_indices[e]]) for e in range(E)]
        plans_out.append({
            "mode_idx": modes,
            "parent_ctx": parent_ctx,
            "crit_w": sched[2],
            "real_ms": float(real_ev[0]),
            "real_bytes": float(real_ev[1]),
            "sched_ms": float(sched[0]),
            "sched_bytes": float(sched[1]),
        })

    if len(plans_out) < 2:
        return None

    # Build single-edge counterfactual pairs + sample dominance pairs
    cf_pairs = []
    for i in range(len(plans_out)):
        for j in range(i + 1, len(plans_out)):
            diff_e = -1
            diff_cnt = 0
            for e in range(E):
                if plans_out[i]["mode_idx"][e] != plans_out[j]["mode_idx"][e]:
                    diff_e = e
                    diff_cnt += 1
                    if diff_cnt > 1:
                        break
            if diff_cnt == 1 and plans_out[i]["parent_ctx"][diff_e] == plans_out[j]["parent_ctx"][diff_e]:
                d_true_t = plans_out[j]["real_ms"] - plans_out[i]["real_ms"]
                d_true_b = plans_out[j]["real_bytes"] - plans_out[i]["real_bytes"]
                d_sched_t = plans_out[j]["sched_ms"] - plans_out[i]["sched_ms"]
                d_sched_b = plans_out[j]["sched_bytes"] - plans_out[i]["sched_bytes"]
                cf_pairs.append([
                    diff_e,
                    plans_out[i]["parent_ctx"][diff_e],
                    plans_out[i]["mode_idx"][diff_e],
                    plans_out[j]["mode_idx"][diff_e],
                    (d_true_t - d_sched_t) / base_scale_ms[diff_e],
                    (d_true_b - d_sched_b) / base_scale_bytes[diff_e],
                    d_true_t,
                    d_true_b,
                ])

    dom_pairs = []
    for i in range(min(12, len(plans_out))):
        for j in range(min(12, len(plans_out))):
            if i == j:
                continue
            pa, pb = plans_out[i], plans_out[j]
            lT, gT = max(0.1, pa["sched_ms"]), max(0.1, pb["sched_ms"])
            lB, gB = max(64.0, pa["sched_bytes"]), max(64.0, pb["sched_bytes"])
            invE = 1.0 / max(1, E)
            feat10 = [
                min(3.0, lT / gT),
                min(4.0, lB / gB),
                max(-1.0, min(1.0, (gT - lT) / gT)),
                max(-2.0, min(1.0, (gB - lB) / gB)),
                rng.uniform(0.05, 0.25),
                sum(1 for m in pa["mode_idx"] if m == 0) * invE,
                sum(1 for m in pa["mode_idx"] if m == 3) * invE,
                sum(1 for m in pb["mode_idx"] if m == 0) * invE,
                sum(1 for m in pb["mode_idx"] if m == 3) * invE,
                min(1.0, E / 8.0),
            ]
            strict_dom = 1.0 if (pa["real_ms"] < pb["real_ms"] and pa["real_bytes"] < pb["real_bytes"]) else 0.0
            dom_pairs.append((feat10, strict_dom))

    return {
        "schema_id": -1,  # filled by caller
        "node_feats": node_feats,
        "edge_feats": edge_feats,
        "edge_pairs": edge_pairs,
        "same_store_pairs": same_store_pairs,
        "parent_edge_indices": parent_edge_indices,
        "base_scale_ms": base_scale_ms,
        "base_scale_bytes": base_scale_bytes,
        "node_card_targets": np.array(node_card_targs, dtype=np.float32),
        "node_width_targets": np.array(node_width_targs, dtype=np.float32),
        "plans": plans_out,
        "cf_pairs": cf_pairs,
        "dom_pairs": dom_pairs,
    }


def generate_counterfactual_dataset(
    num_schemas: int = 220,
    queries_per_schema: int = 25,
    seed: int = 2027,
    equality_only: bool = False,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    dataset: List[Dict[str, Any]] = []
    for s_idx in range(num_schemas):
        entities, edges = generate_counterfactual_schema(rng, s_idx)
        generated = 0
        attempts = 0
        # Exact schema-balanced count: equal queries per schema!
        while generated < queries_per_schema and attempts < queries_per_schema * 6:
            attempts += 1
            tr = sample_counterfactual_query(rng, entities, edges, equality_only=equality_only)
            if tr is not None:
                tr["schema_id"] = s_idx
                dataset.append(tr)
                generated += 1
    return dataset
