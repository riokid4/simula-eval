# Simula Agent & Voice Eval Harness — Short Design Doc

Date: 2026-12-29  
Location: `/home/antigravity/simula-eval`  
Paper Reference: *Simula: Reasoning-Driven Synthetic Data Generation and Evaluation* (TMLR 03/2026, arXiv:2603.29791v1)

## Intent & Why

Build a **complete, free-to-run** end-to-end tool that tests **one target AI model or agent** using the **real Simula process** instead of random test generation:
1. Build an auditable **taxonomy tree** of factors (Algorithm 1).
2. Generate controlled, critic-filtered **scenarios & eval rubrics** with **complexification** (Algorithm 2).
3. Assign **calibrated Elo difficulty ratings** via batch-wise comparison (Algorithm 3).
4. **Run the target model/agent** against every validated scenario (multi-turn chat or voice-spec simulation).
5. Score responses with **Double-Critic evaluation** (independent "correct?" and "incorrect?" checks to reduce sycophancy bias).
6. Output a **CI/CD regression report** (Markdown + JSON) with pass rates by **Elo tier (Easy / Medium / Hard)** and **Level Ratio Coverage** across taxonomy nodes.

## Operating Modes (Both Free-Ready)

1. **CLI Mode (`simula-eval run`):** Uses pluggable `JUDGE_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` (or local Ollama via `OPENAI_BASE_URL`) to run the full Simula loop automatically against a target model (`TARGET_MODEL` / `TARGET_PROVIDER`).
2. **Demo / Offline Self-Test Mode (`--demo`):** Runs the **entire Simula pipeline end-to-end with zero API keys and \$0 cost** against a realistic built-in sample agent (e.g., an Africa/MENA banking debt-collection & KYC assistant) so you can see every algorithm, taxonomy, Elo score, double-critic check, and coverage report working immediately.
3. **MCP Server Mode (`simula-eval-mcp`):** Lets Claude Code / Antigravity / Cursor drive Simula steps with no external AI key required.

## Architecture

```text
simula-eval/
├── src/
│   ├── types.ts              # Zod schemas for Taxonomies, Strategies, Scenarios, Elo, Eval Results
│   ├── llm.ts                # Pluggable LLM client (OpenAI-compat / Gemini / Anthropic / Mock)
│   ├── simula/
│   │   ├── taxonomy.ts       # Algorithm 1: Factor disentanglement + BFS expansion (Best-of-N + Critic + Plan)
│   │   ├── generator.ts      # Algorithm 2: Sampling strategies + Meta-prompts + Complexify + Critic loop
│   │   ├── complexity.ts     # Algorithm 3: Batch-wise relative scoring + pairwise Elo calibration
│   │   └── coverage.ts       # Level Ratio Coverage calculation per taxonomy depth
│   ├── runner/
│   │   ├── target.ts         # Runs target model/agent (multi-turn chat + voice metadata)
│   │   ├── doubleCritic.ts   # Independent correct/incorrect verification (mitigates sycophancy)
│   │   └── pipeline.ts       # End-to-end Simula → Run → Evaluate → Save pipeline
│   ├── report.ts             # Renders Markdown + JSON report (Elo tiers, blind spots, regressions)
│   ├── demo.ts               # Zero-cost built-in demo agent & deterministic mock LLM for offline runs
│   ├── cli.ts                # CLI entrypoint (`run`, `--demo`, `--out`)
│   └── mcp.ts                # MCP stdio server
├── tests/                    # Unit + end-to-end tests via `node:test`
├── package.json
└── tsconfig.json
```

## Defaults / Calls Made
- **Cost-safe default:** Zero telephony/paid services required; `--demo` runs locally for \$0.
- **Voice-ready specs:** Scenarios include optional voice attributes (`audioCondition`, `interruptionStyle`, `accentOrDialect`) so the exact same suite can drive a LiveKit/Pipecat/SIP runner later.
- **Minimal dependencies:** `@modelcontextprotocol/sdk`, `dotenv`, `zod`, TypeScript 5, Node 22 built-in `fetch` and `node:test`.
