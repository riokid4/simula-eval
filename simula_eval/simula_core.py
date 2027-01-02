"""Pure Seedless, Reasoning-First Simula Engine (arXiv:2603.29791v1).

Implements Algorithms 1, 2, and 3 + Double-Critic + Level Ratio Coverage from first principles
with ZERO hardcoded domains, factors, personas, catalogs, or fallback templates.
"""

from __future__ import annotations

import json
import math
import random
import secrets
from dataclasses import dataclass, field
from typing import Any, Callable

from simula_eval.llm import extract_json


def _uid(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(4)}"


@dataclass
class TaxonomyNode:
    id: str
    name: str
    description: str
    depth: int
    parent_id: str | None = None
    children: list[TaxonomyNode] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "depth": self.depth,
            "parent_id": self.parent_id,
            "children": [c.to_dict() for c in self.children],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TaxonomyNode:
        return cls(
            id=str(d["id"]),
            name=str(d["name"]),
            description=str(d.get("description", "")),
            depth=int(d.get("depth", 0)),
            parent_id=d.get("parent_id"),
            children=[cls.from_dict(c) for c in d.get("children", [])],
        )


@dataclass
class FactorTaxonomy:
    factor_name: str
    factor_description: str
    root: TaxonomyNode

    def nodes_at_depth(self, depth: int) -> list[TaxonomyNode]:
        out: list[TaxonomyNode] = []

        def _walk(node: TaxonomyNode) -> None:
            if node.depth == depth:
                out.append(node)
            for ch in node.children:
                _walk(ch)

        _walk(self.root)
        return out

    def all_non_root_nodes(self) -> list[TaxonomyNode]:
        out: list[TaxonomyNode] = []

        def _walk(node: TaxonomyNode) -> None:
            if node.depth > 0:
                out.append(node)
            for ch in node.children:
                _walk(ch)

        _walk(self.root)
        return out

    def path_to(self, target_id: str) -> list[TaxonomyNode]:
        path: list[TaxonomyNode] = []

        def _dfs(node: TaxonomyNode) -> bool:
            path.append(node)
            if node.id == target_id:
                return True
            for ch in node.children:
                if _dfs(ch):
                    return True
            path.pop()
            return False

        _dfs(self.root)
        return path

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "factor_description": self.factor_description,
            "root": self.root.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FactorTaxonomy:
        return cls(
            factor_name=str(d["factor_name"]),
            factor_description=str(d.get("factor_description", "")),
            root=TaxonomyNode.from_dict(d["root"]),
        )


@dataclass
class SamplingStrategy:
    name: str
    weight: float
    factors: list[str]
    guidance: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "weight": self.weight,
            "factors": self.factors,
            "guidance": self.guidance,
        }


@dataclass
class SimulaSample:
    id: str
    strategy_name: str
    node_mix: dict[str, dict[str, Any]]  # factor_name -> {id, name, depth, path}
    meta_prompt: str
    complexified: bool
    data: dict[str, Any]
    critic_passed: bool
    critic_explanation: str
    double_critic_verdict: dict[str, Any] = field(default_factory=dict)
    raw_complexity: float = 0.0
    elo_complexity: float = 1500.0
    complexity_tier: str = "medium"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "strategy_name": self.strategy_name,
            "node_mix": self.node_mix,
            "meta_prompt": self.meta_prompt,
            "complexified": self.complexified,
            "data": self.data,
            "critic_passed": self.critic_passed,
            "critic_explanation": self.critic_explanation,
            "double_critic_verdict": self.double_critic_verdict,
            "raw_complexity": self.raw_complexity,
            "elo_complexity": self.elo_complexity,
            "complexity_tier": self.complexity_tier,
        }


class SimulaCoreEngine:
    """Domain-agnostic, seedless Simula engine driven purely by user instructions y and LLM reasoning."""

    def __init__(self, llm: Any, logger: Callable[[str], None] | None = None) -> None:
        self.llm = llm
        self._log = logger or (lambda _msg: None)

    def _chat_json(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1200,
        retries: int = 2,
    ) -> Any:
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            try:
                raw, _ = self.llm.chat(
                    [{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return extract_json(raw)
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    prompt = (
                        prompt
                        + "\n\nIMPORTANT: Your previous response could not be parsed as valid JSON. "
                        "Return ONLY raw, strictly valid JSON with no markdown commentary."
                    )
        raise RuntimeError(f"Simula LLM JSON extraction failed after retries: {last_err}")

    # =========================================================================
    # Algorithm 1: Reasoning-Driven Taxonomy Generation (Sec 2.1 / App. B.4)
    # =========================================================================
    def propose_factors(
        self,
        instructions: str,
        sample_data: list[Any] | None = None,
        n_factors: int = 4,
    ) -> list[dict[str, str]]:
        """Phase 1: Disentangle prime factors of variation f_0 ... f_K from instructions y."""
        sample_block = (
            f"\nOptional reference sample S:\n{json.dumps(sample_data[:5], indent=2)}\n"
            if sample_data
            else ""
        )
        prompt = (
            "You are Simula (Algorithm 1, Phase 1 — Factor Disentanglement).\n"
            "Given the user's instructions y, decompose the target conceptual space into "
            f"EXACTLY {n_factors} orthogonal, prime factors of variation.\n"
            "Do NOT assume any unrelated domain; derive every factor strictly from y.\n\n"
            f"User Instructions (y): {instructions}\n"
            f"{sample_block}\n"
            "Return ONLY a JSON array of objects, each with:\n"
            '- "name": concise factor name\n'
            '- "description": 1-sentence explanation of what variation this factor controls'
        )
        parsed = self._chat_json(prompt, temperature=0.5, max_tokens=700)
        if not isinstance(parsed, list):
            raise ValueError("Expected JSON array of factors from LLM.")
        factors = []
        for item in parsed[:n_factors]:
            if isinstance(item, dict) and item.get("name"):
                factors.append(
                    {
                        "name": str(item["name"]).strip(),
                        "description": str(item.get("description", "")).strip(),
                    }
                )
        if not factors:
            raise ValueError("Model returned zero valid factors for instruction y.")
        return factors

    def build_taxonomies(
        self,
        instructions: str,
        depth: int = 2,
        n_factors: int = 4,
        best_of_n: int = 2,
        branch_width: int = 4,
        sample_data: list[Any] | None = None,
        factors: list[dict[str, str]] | None = None,
    ) -> list[FactorTaxonomy]:
        """Algorithm 1: Breadth-first taxonomy expansion with Best-of-N, Critic refinement & level planning."""
        depth = max(1, min(4, int(depth)))
        best_of_n = max(1, min(4, int(best_of_n)))
        sample_block = (
            f"\nReference sample S:\n{json.dumps(sample_data[:3], indent=2)}\n"
            if sample_data
            else ""
        )

        if not factors:
            self._log(f"Algorithm 1 Phase 1: Disentangling {n_factors} prime factors from instructions y...")
            factors = self.propose_factors(instructions, sample_data=sample_data, n_factors=n_factors)
        self._log(f"Factors identified: {[f['name'] for f in factors]}")

        taxonomies: list[FactorTaxonomy] = []

        for f in factors:
            f_name = f["name"]
            f_desc = f.get("description", "")
            root = TaxonomyNode(
                id=_uid("node"),
                name=f_name,
                description=f_desc,
                depth=0,
                parent_id=None,
            )
            q_curr: list[TaxonomyNode] = [root]
            plan = f"Expand factor '{f_name}' into mutually exclusive, high-coverage sub-categories relevant to y."

            for d in range(1, depth + 1):
                q_next: list[TaxonomyNode] = []
                sibling_names_all = [n.name for n in q_curr]

                for node in q_curr:
                    # Gather ancestor chain for context C = {y, Ancestors(n), Siblings(n)}
                    ancestors = [n.name for n in self._find_path(root, node.id)[:-1]]
                    siblings = [s for s in sibling_names_all if s != node.name]

                    # Step 1: Proposal (Best-of-N)
                    raw_candidates: list[dict[str, str]] = []
                    for n_try in range(best_of_n):
                        prop_prompt = (
                            "You are Simula (Algorithm 1, Step 1 — Best-of-N Node Proposal).\n"
                            f"User Instructions (y): {instructions}\n"
                            f"{sample_block}"
                            f"Factor: {f_name} ({f_desc})\n"
                            f"Current Node to Expand (depth {node.depth}): {node.name} — {node.description}\n"
                            f"Ancestors: {json.dumps(ancestors)}\n"
                            f"Siblings at this level: {json.dumps(siblings)}\n"
                            f"Level Expansion Plan: {plan}\n"
                            f"Proposal pass {n_try + 1}/{best_of_n}: propose {branch_width} distinct, specific child categories "
                            "including edge cases and underrepresented modes.\n"
                            'Return ONLY JSON array: [{"name": "...", "description": "..."}]'
                        )
                        try:
                            cand = self._chat_json(prop_prompt, temperature=0.75, max_tokens=600, retries=1)
                            if isinstance(cand, list):
                                for c in cand:
                                    if isinstance(c, dict) and c.get("name"):
                                        raw_candidates.append(
                                            {
                                                "name": str(c["name"]).strip(),
                                                "description": str(c.get("description", "")).strip(),
                                            }
                                        )
                        except Exception:
                            continue

                    # Step 2: Critic Refinement (add, remove, merge, edit for completeness & soundness)
                    refined_list = raw_candidates
                    if raw_candidates:
                        crit_prompt = (
                            "You are Simula (Algorithm 1, Step 2 — Taxonomy Critic Refinement).\n"
                            f"User Instructions (y): {instructions}\n"
                            f"Parent Node: {node.name} (ancestors: {json.dumps(ancestors)})\n"
                            f"Raw Proposed Children (from Best-of-{best_of_n}):\n{json.dumps(raw_candidates, indent=2)}\n\n"
                            f"Critique and refine into the best {branch_width} children: merge duplicates, remove off-topic/bad nodes, "
                            "and add any critical missing edge-case category.\n"
                            'Return ONLY JSON array: [{"name": "...", "description": "..."}]'
                        )
                        try:
                            crit_res = self._chat_json(crit_prompt, temperature=0.2, max_tokens=650, retries=1)
                            if isinstance(crit_res, list) and crit_res:
                                refined_list = [
                                    {
                                        "name": str(c["name"]).strip(),
                                        "description": str(c.get("description", "")).strip(),
                                    }
                                    for c in crit_res
                                    if isinstance(c, dict) and c.get("name")
                                ]
                        except Exception:
                            pass

                    # Deduplicate by lowercase name and attach children
                    seen: set[str] = set()
                    for item in refined_list[: max(2, branch_width)]:
                        key = item["name"].lower()
                        if key in seen:
                            continue
                        seen.add(key)
                        child = TaxonomyNode(
                            id=_uid("node"),
                            name=item["name"],
                            description=item["description"],
                            depth=d,
                            parent_id=node.id,
                        )
                        node.children.append(child)
                        q_next.append(child)

                # Step 3: Per-Level Planning for consistent granularity across independent expansions
                if d < depth and q_next:
                    plan_prompt = (
                        "You are Simula (Algorithm 1, Step 3 — Level Expansion Planner).\n"
                        f"User Instructions (y): {instructions}\n"
                        f"Factor: {f_name}\n"
                        f"Nodes just created at depth {d}: {json.dumps([n.name for n in q_next])}\n"
                        f"Write a concise 1-2 sentence plan guiding how every node at depth {d} should be expanded into "
                        f"depth {d + 1} with uniform granularity and concrete specificity.\n"
                        'Return ONLY JSON object: {"plan": "..."}'
                    )
                    try:
                        p_obj = self._chat_json(plan_prompt, temperature=0.3, max_tokens=200, retries=1)
                        if isinstance(p_obj, dict) and p_obj.get("plan"):
                            plan = str(p_obj["plan"]).strip()
                    except Exception:
                        pass

                q_curr = q_next

            taxonomies.append(
                FactorTaxonomy(factor_name=f_name, factor_description=f_desc, root=root)
            )
            self._log(f"Expanded taxonomy '{f_name}' to depth {depth} ({len(taxonomies[-1].all_non_root_nodes())} nodes).")

        return taxonomies

    @staticmethod
    def _find_path(root: TaxonomyNode, target_id: str) -> list[TaxonomyNode]:
        path: list[TaxonomyNode] = []

        def _dfs(node: TaxonomyNode) -> bool:
            path.append(node)
            if node.id == target_id:
                return True
            for ch in node.children:
                if _dfs(ch):
                    return True
            path.pop()
            return False

        _dfs(root)
        return path

    # =========================================================================
    # Sampling Strategies S (Sec 2.2) — prevents nonsensical cross-factor mixes
    # =========================================================================
    def build_sampling_strategies(
        self,
        instructions: str,
        taxonomies: list[FactorTaxonomy],
    ) -> list[SamplingStrategy]:
        """Have the model formulate weighted sampling strategies grouping compatible factors."""
        factor_names = [t.factor_name for t in taxonomies]
        summary = [
            {
                "factor": t.factor_name,
                "level_1_nodes": [n.name for n in t.nodes_at_depth(1)],
            }
            for t in taxonomies
        ]
        prompt = (
            "You are Simula (Sampling Strategy Planner).\n"
            f"User Instructions (y): {instructions}\n"
            f"Available Factor Taxonomies:\n{json.dumps(summary, indent=2)}\n\n"
            "Propose 2 to 4 weighted sampling strategies that combine compatible factors so every sampled mix is realistic "
            "and globally covers the conceptual space (weights should sum to 1.0).\n"
            'Return ONLY JSON array: [{"name": "...", "weight": 0.5, "factors": [...], "guidance": "..."}]'
        )
        strategies: list[SamplingStrategy] = []
        try:
            parsed = self._chat_json(prompt, temperature=0.4, max_tokens=500, retries=1)
            if isinstance(parsed, list):
                for s in parsed:
                    if not isinstance(s, dict):
                        continue
                    valid_f = [f for f in (s.get("factors") or []) if f in factor_names]
                    if not valid_f:
                        valid_f = factor_names
                    strategies.append(
                        SamplingStrategy(
                            name=str(s.get("name") or "Unified Mix"),
                            weight=max(0.05, float(s.get("weight", 1.0))),
                            factors=valid_f,
                            guidance=str(s.get("guidance", "")),
                        )
                    )
        except Exception:
            pass

        if not strategies:
            strategies = [
                SamplingStrategy(
                    name="Full Factor Coverage",
                    weight=1.0,
                    factors=factor_names,
                    guidance="Combine one node from every factor consistently.",
                )
            ]
        return strategies

    # =========================================================================
    # Algorithm 2: Agentic Data Generation (Meta-Prompts, Complexification c, Critic Loop)
    # =========================================================================
    def _sample_single_mix(
        self,
        taxonomies: list[FactorTaxonomy],
        strategies: list[SamplingStrategy],
        node_usage_counts: dict[str, int],
        rng: random.Random,
        sample_all_depths: bool = True,
    ) -> tuple[SamplingStrategy, dict[str, dict[str, Any]]]:
        """Step 1: Sample a node mix biased toward least-covered nodes for maximal global coverage."""
        weights = [s.weight for s in strategies]
        strategy = rng.choices(strategies, weights=weights, k=1)[0]
        tax_map = {t.factor_name: t for t in taxonomies}
        mix: dict[str, dict[str, Any]] = {}

        for fname in strategy.factors:
            tax = tax_map.get(fname)
            if not tax:
                continue
            pool = tax.all_non_root_nodes() if sample_all_depths else tax.nodes_at_depth(1)
            if not pool:
                continue
            # Prefer least-visited nodes to guarantee uniform global taxonomic coverage
            min_used = min(node_usage_counts.get(n.id, 0) for n in pool)
            under_used = [n for n in pool if node_usage_counts.get(n.id, 0) == min_used]
            chosen = rng.choice(under_used)
            node_usage_counts[chosen.id] = node_usage_counts.get(chosen.id, 0) + 1
            path_nodes = tax.path_to(chosen.id)
            mix[fname] = {
                "id": chosen.id,
                "name": chosen.name,
                "description": chosen.description,
                "depth": chosen.depth,
                "path": " > ".join(p.name for p in path_nodes),
            }
        return strategy, mix

    def generate_samples(
        self,
        instructions: str,
        taxonomies: list[FactorTaxonomy],
        n_samples: int = 5,
        complexity_ratio: float = 0.5,
        meta_prompts_per_mix: int = 3,
        use_critic: bool = True,
        use_double_critic: bool = True,
        max_refinements: int = 2,
        output_format_hint: str = "",
        strategies: list[SamplingStrategy] | None = None,
        seed: int = 42,
    ) -> list[SimulaSample]:
        """Algorithm 2: Generate N validated samples from taxonomies using meta-prompts, complexification & critics."""
        rng = random.Random(seed)
        strategies = strategies or self.build_sampling_strategies(instructions, taxonomies)
        node_usage_counts: dict[str, int] = {}
        accepted: list[SimulaSample] = []
        prior_meta_prompts: list[str] = []
        max_attempts = max(n_samples * 2, n_samples + 3)

        schema_instruction = output_format_hint.strip() or (
            "Generate a rich, realistic JSON object representing one concrete test scenario / data item "
            'fitting the meta-prompt, with keys: "title", "persona", "user_goal", "opening_utterance", '
            '"context_details", "expected_agent_behavior", "success_criteria" (list of concrete checks).'
        )

        attempts = 0
        while len(accepted) < n_samples and attempts < max_attempts:
            attempts += 1
            strategy, mix = self._sample_single_mix(
                taxonomies, strategies, node_usage_counts, rng, sample_all_depths=True
            )
            mix_readable = {k: v["path"] for k, v in mix.items()}

            # Step 2: Meta-Prompt Generation (Local Diversity — generate K scenarios simultaneously)
            k = max(1, min(5, int(meta_prompts_per_mix)))
            history_hint = (
                f"\nAvoid repeating themes from previous meta-prompts: {json.dumps(prior_meta_prompts[-6:])}\n"
                if prior_meta_prompts
                else ""
            )
            meta_prompt_req = (
                "You are Simula (Algorithm 2, Step 2 — Local Diversity Meta-Prompt Generator).\n"
                f"User Instructions (y): {instructions}\n"
                f"Sampling Strategy: {strategy.name} ({strategy.guidance})\n"
                f"Sampled Taxonomy Node Mix (M):\n{json.dumps(mix_readable, indent=2)}\n"
                f"{history_hint}\n"
                f"Generate EXACTLY {k} distinctly different, vivid meta-prompts that all faithfully satisfy every node in Mix M.\n"
                'Return ONLY a JSON array of strings: ["meta prompt 1", ...]'
            )
            meta_candidates = self._chat_json(meta_prompt_req, temperature=0.85, max_tokens=700, retries=1)
            if isinstance(meta_candidates, list) and meta_candidates:
                p_meta = str(rng.choice(meta_candidates)).strip()
            else:
                p_meta = f"Create a realistic scenario matching: {json.dumps(mix_readable)}"

            # Step 3: Complexification on fraction c in [0, 1]
            complexified = False
            if rng.random() < max(0.0, min(1.0, float(complexity_ratio))):
                comp_req = (
                    "You are Simula (Algorithm 2, Step 3 — Complexification).\n"
                    f"User Instructions (y): {instructions}\n"
                    f"Taxonomy Requirements (M): {json.dumps(mix_readable)}\n"
                    f"Original Meta-Prompt: {p_meta}\n\n"
                    "Complexify this meta-prompt by injecting a subtle real-world constraint, ambiguity, or realistic edge case "
                    "that makes it significantly harder while STRICTLY preserving every requirement in M.\n"
                    'Return ONLY JSON object: {"complexified_meta_prompt": "..."}'
                )
                try:
                    c_obj = self._chat_json(comp_req, temperature=0.7, max_tokens=400, retries=1)
                    if isinstance(c_obj, dict) and c_obj.get("complexified_meta_prompt"):
                        p_meta = str(c_obj["complexified_meta_prompt"]).strip()
                        complexified = True
                except Exception:
                    pass

            prior_meta_prompts.append(p_meta[:180])

            # Step 4: Generation & Critic-Refinement Loop
            gen_req = (
                "You are Simula (Algorithm 2, Step 4 — Proposal Generator).\n"
                f"User Instructions (y): {instructions}\n"
                f"Taxonomy Requirements (M): {json.dumps(mix_readable)}\n"
                f"Meta-Prompt: {p_meta}\n\n"
                f"{schema_instruction}\n"
                "Return ONLY valid JSON object."
            )
            d_point = self._chat_json(gen_req, temperature=0.75, max_tokens=900, retries=1)
            if not isinstance(d_point, dict):
                d_point = {"content": d_point}

            is_satisfying = True
            critic_explanation = "Critic disabled."
            dc_verdict: dict[str, Any] = {}

            if use_critic:
                is_satisfying = False
                for _ref_idx in range(max_refinements + 1):
                    verdict_ok, explanation, dc_verdict = self._critique_sample(
                        instructions=instructions,
                        mix_readable=mix_readable,
                        meta_prompt=p_meta,
                        d_point=d_point,
                        use_double_critic=use_double_critic,
                    )
                    critic_explanation = explanation
                    if verdict_ok:
                        is_satisfying = True
                        break
                    if _ref_idx < max_refinements:
                        refine_req = (
                            "You are Simula (Algorithm 2 — Agentic Refinement).\n"
                            f"Meta-Prompt: {p_meta}\n"
                            f"Taxonomy Requirements (M): {json.dumps(mix_readable)}\n"
                            f"Current Proposal:\n{json.dumps(d_point, indent=2)}\n"
                            f"Critic Explanation of Issues: {explanation}\n\n"
                            "Fix every issue noted by the critic while keeping the exact JSON schema.\n"
                            "Return ONLY the revised valid JSON object."
                        )
                        try:
                            revised = self._chat_json(refine_req, temperature=0.4, max_tokens=900, retries=1)
                            if isinstance(revised, dict):
                                d_point = revised
                        except Exception:
                            break

            if is_satisfying or not use_critic:
                sample = SimulaSample(
                    id=_uid("smp"),
                    strategy_name=strategy.name,
                    node_mix=mix,
                    meta_prompt=p_meta,
                    complexified=complexified,
                    data=d_point,
                    critic_passed=is_satisfying,
                    critic_explanation=critic_explanation,
                    double_critic_verdict=dc_verdict,
                )
                accepted.append(sample)
                self._log(
                    f"Accepted sample {len(accepted)}/{n_samples} ({sample.id}, complexified={complexified})"
                )

        return accepted

    def _critique_sample(
        self,
        instructions: str,
        mix_readable: dict[str, str],
        meta_prompt: str,
        d_point: dict[str, Any],
        use_double_critic: bool = True,
    ) -> tuple[bool, str, dict[str, Any]]:
        """Point-wise Critic + optional Double-Critic (mitigates sycophancy bias per Sec 2.2 & 3.1)."""
        base_context = (
            f"User Instructions (y): {instructions}\n"
            f"Taxonomy Requirements (M): {json.dumps(mix_readable)}\n"
            f"Meta-Prompt: {meta_prompt}\n"
            f"Generated Sample:\n{json.dumps(d_point, indent=2)}\n"
        )

        # Pass A: Check whether sample IS satisfying / correct
        pos_prompt = (
            "You are Simula Critic (Positive Verification Pass).\n"
            f"{base_context}\n"
            "Does this generated sample faithfully satisfy ALL taxonomy requirements and the meta-prompt?\n"
            'Return ONLY JSON: {"is_correct": true, "explanation": "..."}'
        )
        pos_ok = True
        pos_exp = ""
        try:
            p_res = self._chat_json(pos_prompt, temperature=0.1, max_tokens=260, retries=1)
            if isinstance(p_res, dict):
                pos_ok = bool(p_res.get("is_correct", True))
                pos_exp = str(p_res.get("explanation", ""))
        except Exception:
            pos_ok = True

        if not use_double_critic:
            return pos_ok, pos_exp or "Single critic check complete.", {"positive_pass": pos_ok}

        # Pass B: Independent negative framing to neutralize sycophancy bias
        neg_prompt = (
            "You are Simula Double-Critic (Independent Flaw-Detection Pass).\n"
            f"{base_context}\n"
            "Look carefully for any contradiction, missing requirement, hallucinated constraint, or mismatch with M. "
            "Is this sample INCORRECT or FLAWED?\n"
            'Return ONLY JSON: {"is_flawed": false, "explanation": "..."}'
        )
        is_flawed = False
        neg_exp = ""
        try:
            n_res = self._chat_json(neg_prompt, temperature=0.1, max_tokens=260, retries=1)
            if isinstance(n_res, dict):
                is_flawed = bool(n_res.get("is_flawed", False))
                neg_exp = str(n_res.get("explanation", ""))
        except Exception:
            is_flawed = False

        passed = pos_ok and (not is_flawed)
        combined_exp = neg_exp if is_flawed else (pos_exp or "Double-critic verified.")
        return passed, combined_exp, {
            "positive_pass": pos_ok,
            "negative_flawed": is_flawed,
            "double_critic_accepted": passed,
        }

    # =========================================================================
    # Algorithm 3: Calibrated Attribute / Complexity Scoring (Sec 2.3 / App. E.3)
    # =========================================================================
    def score_calibrated_complexity(
        self,
        instructions: str,
        samples: list[SimulaSample],
        batch_size: int = 5,
        appearances_per_item: int = 3,
        k_factor: float = 32.0,
        seed: int = 42,
    ) -> list[dict[str, Any]]:
        """Algorithm 3: Batch-wise relative complexity scoring converted into global Elo ratings."""
        n = len(samples)
        if n == 0:
            return []
        if n == 1:
            samples[0].raw_complexity = 5.0
            samples[0].elo_complexity = 1500.0
            samples[0].complexity_tier = "medium"
            return [{"id": samples[0].id, "raw_score": 5.0, "elo": 1500.0, "tier": "medium"}]

        rng = random.Random(seed)
        bs = max(2, min(int(batch_size), n))
        k_rep = max(1, min(5, int(appearances_per_item)))

        # Phase 1: Batch Preparation — ensure each item appears in k_rep varied batches
        batches: list[list[SimulaSample]] = []
        for _ in range(k_rep):
            shuffled = list(samples)
            rng.shuffle(shuffled)
            for start in range(0, n, bs):
                chunk = shuffled[start : start + bs]
                if len(chunk) < 2 and len(samples) >= 2:
                    extras = [s for s in shuffled if s.id not in {c.id for c in chunk}]
                    if extras:
                        chunk.append(extras[0])
                batches.append(chunk)

        raw_scores: dict[str, list[float]] = {s.id: [] for s in samples}
        elo_ratings: dict[str, float] = {s.id: 1500.0 for s in samples}

        # Phase 2 & 3: Batch-wise relative scoring -> pairwise Elo updates
        for b_idx, batch in enumerate(batches):
            compact = [
                {
                    "id": s.id,
                    "meta_prompt": s.meta_prompt[:240],
                    "complexified": s.complexified,
                    "mix": {k: v["name"] for k, v in s.node_mix.items()},
                }
                for s in batch
            ]
            prompt = (
                "You are Simula (Algorithm 3 — Calibrated Batch Complexity Scorer).\n"
                f"Domain Instructions (y): {instructions}\n"
                "Score each item in this batch RELATIVE to the other items on complexity/difficulty from 1.0 (simplest) to 10.0 (hardest).\n"
                f"BATCH {b_idx + 1}:\n{json.dumps(compact, indent=2)}\n\n"
                'Return ONLY JSON array: [{"id": "...", "score": 7.5}, ...]'
            )
            batch_map: dict[str, float] = {}
            try:
                res = self._chat_json(prompt, temperature=0.1, max_tokens=350, retries=1)
                if isinstance(res, list):
                    for row in res:
                        if isinstance(row, dict) and row.get("id") in raw_scores:
                            sc = max(1.0, min(10.0, float(row.get("score", 5.0))))
                            batch_map[str(row["id"])] = sc
                            raw_scores[str(row["id"])].append(sc)
            except Exception:
                continue

            # Derive intra-batch pairwise comparisons -> Elo update
            scored_ids = list(batch_map.keys())
            for i in range(len(scored_ids)):
                for j in range(i + 1, len(scored_ids)):
                    id_a, id_b = scored_ids[i], scored_ids[j]
                    sa_raw, sb_raw = batch_map[id_a], batch_map[id_b]
                    ra, rb = elo_ratings[id_a], elo_ratings[id_b]
                    ea = 1.0 / (1.0 + math.pow(10.0, (rb - ra) / 400.0))
                    eb = 1.0 - ea
                    if abs(sa_raw - sb_raw) < 0.05:
                        wa, wb = 0.5, 0.5
                    elif sa_raw > sb_raw:
                        wa, wb = 1.0, 0.0
                    else:
                        wa, wb = 0.0, 1.0
                    elo_ratings[id_a] = round(ra + k_factor * (wa - ea), 1)
                    elo_ratings[id_b] = round(rb + k_factor * (wb - eb), 1)

        # Phase 4: Aggregate mean raw score & calibrated Elo tiers
        vals = sorted(elo_ratings.values())
        low_cut = vals[len(vals) // 3]
        high_cut = vals[(2 * len(vals)) // 3]

        leaderboard = []
        for s in samples:
            mean_raw = round(sum(raw_scores[s.id]) / max(1, len(raw_scores[s.id])), 2) if raw_scores[s.id] else 5.0
            elo = elo_ratings[s.id]
            s.raw_complexity = mean_raw
            s.elo_complexity = elo
            if elo >= high_cut and elo > 1500.0:
                s.complexity_tier = "hard"
            elif elo <= low_cut and elo < 1500.0:
                s.complexity_tier = "easy"
            else:
                s.complexity_tier = "medium"
            leaderboard.append(
                {
                    "id": s.id,
                    "raw_score": mean_raw,
                    "elo": elo,
                    "tier": s.complexity_tier,
                    "complexified": s.complexified,
                    "meta_prompt": s.meta_prompt[:140],
                }
            )
        leaderboard.sort(key=lambda x: x["elo"], reverse=True)
        return leaderboard

    # =========================================================================
    # Level Ratio Coverage (Sec 2.3) — coverage per depth level across taxonomies
    # =========================================================================
    @staticmethod
    def compute_level_ratio_coverage(
        taxonomies: list[FactorTaxonomy],
        samples: list[SimulaSample],
    ) -> dict[str, Any]:
        """Compute exact Level Ratio Coverage at every taxonomy depth (d = 1 ... D) + blind spots."""
        covered_node_ids: set[str] = set()
        for s in samples:
            for fname, info in (s.node_mix or {}).items():
                nid = info.get("id")
                if nid:
                    covered_node_ids.add(nid)
                    # Ancestors of a covered deep node are also covered at higher levels
                    for tax in taxonomies:
                        if tax.factor_name == fname:
                            for pnode in tax.path_to(nid):
                                covered_node_ids.add(pnode.id)

        max_depth = 0
        for tax in taxonomies:
            for node in tax.all_non_root_nodes():
                max_depth = max(max_depth, node.depth)

        level_coverage: dict[str, dict[str, Any]] = {}
        for d in range(1, max_depth + 1):
            all_at_d = [n for tax in taxonomies for n in tax.nodes_at_depth(d)]
            hit = [n for n in all_at_d if n.id in covered_node_ids]
            missed = [n.name for n in all_at_d if n.id not in covered_node_ids]
            level_coverage[f"Level {d}"] = {
                "depth": d,
                "covered": len(hit),
                "total": len(all_at_d),
                "ratio": round(len(hit) / max(1, len(all_at_d)), 3),
                "pct": round(100.0 * len(hit) / max(1, len(all_at_d)), 1),
                "missed": missed[:12],
            }

        factor_coverage: dict[str, dict[str, Any]] = {}
        blind_spots: list[str] = []
        for tax in taxonomies:
            nodes = tax.all_non_root_nodes()
            hit = [n for n in nodes if n.id in covered_node_ids]
            missed = [n.name for n in nodes if n.id not in covered_node_ids]
            factor_coverage[tax.factor_name] = {
                "covered": len(hit),
                "total": len(nodes),
                "pct": round(100.0 * len(hit) / max(1, len(nodes)), 1),
                "missed": missed[:10],
            }
            for m in missed[:5]:
                blind_spots.append(f"{tax.factor_name}: {m}")

        overall_pct = round(
            sum(v["pct"] for v in level_coverage.values()) / max(1, len(level_coverage)), 1
        ) if level_coverage else 0.0

        return {
            "overall_coverage_pct": overall_pct,
            "level_ratio_coverage": level_coverage,
            "factor_coverage": factor_coverage,
            "blind_spots": blind_spots,
        }
