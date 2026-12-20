// TurboReflect measurements (arXiv:2612.27680)
// Sources: experiments/RESULTS_SUMMARY.md & experiments/figsrc/data/*.csv

export const VERIFY_COST_128K = {
  glm: {
    label: "GLM-4.7-Flash",
    arch: "MoE · MLA (Triton)",
    insight:
      "With FP8, attention takes 3.61× as long for 2 rows as for one and 18.32× as long at n=17. Relative to no drafting, native SuffixDecoding raises cost (+25%). Adaptive drafting keeps 2.0% of draft tokens and stays within 1.3% of the baseline.",
    nativeOverhead: "FP8 cost vs no drafting (+25%)",
    adaptiveSummary: "FP8 retains 2.0% of draft tokens. Adaptive cost sets the 1.00× baseline for BF16 and FP8.",
    bf16: {
      batch: 9,
      switchRatio: 0.0,
      points: [
        [1, 1.0],
        [2, 1.3893],
        [3, 1.4046],
        [4, 2.0347],
        [5, 2.632],
        [6, 2.6556],
        [7, 3.2485],
        [8, 3.2697],
        [9, 3.8309],
        [11, 4.4313],
        [13, 5.6083],
        [17, 6.342],
      ],
    },
    fp8: {
      batch: 19,
      switchRatio: 0.894,
      points: [
        [1, 1.0],
        [2, 3.6121],
        [3, 3.656],
        [4, 5.3906],
        [5, 7.1137],
        [6, 7.2153],
        [7, 8.8164],
        [8, 8.8778],
        [9, 10.6728],
        [11, 12.3826],
        [13, 15.6751],
        [17, 18.3245],
      ],
    },
  },
  q14: {
    label: "Qwen3-14B",
    arch: "Dense · GQA (FlashAttention-3)",
    insight:
      "With FP8, FlashAttention-3 takes nearly the same time through n=11 (1.00×–1.004×), so verifying longer drafts adds little overhead. Colocated TurboReflect reduces total cost by 2.99×–3.11× relative to vLLM.",
    nativeOverhead: "Attention time is nearly constant through n=11",
    adaptiveSummary: "Total cost at 128k is 2.99× lower than with vLLM.",
    bf16: {
      batch: 4,
      switchRatio: 0.033,
      points: [
        [1, 1.0],
        [2, 1.0342],
        [3, 1.1631],
        [4, 1.1631],
        [5, 1.1631],
        [6, 1.1631],
        [7, 1.1631],
        [8, 1.1631],
        [9, 1.1631],
        [11, 1.1631],
        [13, 1.3194],
        [17, 1.4295],
      ],
    },
    fp8: {
      batch: 9,
      switchRatio: 0.003,
      points: [
        [1, 1.0],
        [2, 1.0],
        [3, 1.0013],
        [4, 1.0013],
        [5, 1.0013],
        [6, 1.0013],
        [7, 1.0013],
        [8, 1.002],
        [9, 1.002],
        [11, 1.0044],
        [13, 1.354],
        [17, 1.3473],
      ],
    },
  },
  q38: {
    label: "Qwen3.8-27B",
    arch: "Hybrid · GQA + Gated DeltaNet",
    insight:
      "With FP8, relative attention time ranges from 1.00× to 1.196×. The kernel switching cost is small (s_B / A_B(1) = 0.096). At 128k, colocated TurboReflect reduces total cost by 2.17× relative to vLLM.",
    nativeOverhead: "FP8 attention time for multiple rows is 1.15×–1.20× the single-row time.",
    adaptiveSummary: "With drafts calibrated for FP8, total cost falls by 2.17× vs vLLM.",
    bf16: {
      batch: 6,
      switchRatio: 0.012,
      points: [
        [1, 1.0],
        [2, 1.0],
        [3, 1.0208],
        [4, 1.0248],
        [5, 1.0594],
        [6, 1.0653],
        [7, 1.0653],
        [8, 1.0653],
        [9, 1.0566],
      ],
    },
    fp8: {
      batch: 11,
      switchRatio: 0.096,
      points: [
        [1, 1.0],
        [2, 1.1505],
        [3, 1.1505],
        [4, 1.1649],
        [5, 1.1958],
        [6, 1.1958],
        [7, 1.1958],
        [8, 1.1958],
        [9, 1.1625],
      ],
    },
  },
};

export const PD_DELTA_128K = {
  q14: {
    label: "Qwen3-14B",
    homeRateAt1: 90.2,
    vllmPlusPlus: { makespan: 1042.1, dl: 7.3, cost: 0.42, split: "3P1D" },
    stdPd: { makespan: 529.1, dl: 6.7 },
    sweep: [
      { delta: 0.1, label: "δ = 0.1", makespan: 481.9, dl: 7.4, localPct: 48, note: "Decode latency is within 0.1 ms/tok of vLLM++ at >2× lower cost" },
      { delta: 0.25, label: "δ = 0.25", makespan: 442.4, dl: 7.5, localPct: 68, note: "The batch finishes 16% sooner than with standard P/D" },
      { delta: 0.5, label: "δ = 0.5", makespan: 397.4, dl: 11.3, localPct: 82, note: "Most later stages now prefill on their home decode instance" },
      { delta: 1.0, label: "δ = 1.0 (default)", makespan: 379.4, dl: 22.6, localPct: 90.2, note: "The home instance handles 90.2% of later stages. Cost is 2.73× lower than with vLLM++" },
      { delta: 1000, label: "δ = ∞ (no limit)", makespan: 368.2, dl: 38.0, localPct: 99, note: "The shortest makespan comes at a decode latency of 38 ms/tok" },
    ],
  },
  q38: {
    label: "Qwen3.8-27B",
    homeRateAt1: 85.3,
    vllmPlusPlus: { makespan: 1369.3, dl: 14.9, cost: 0.448, split: "3P1D" },
    stdPd: { makespan: 762.0, dl: 14.2 },
    sweep: [
      { delta: 0.1, label: "δ = 0.1", makespan: 687.5, dl: 15.4, localPct: 44, note: "Decode latency is within 0.5 ms/tok of vLLM++ at 2.0× lower cost" },
      { delta: 0.25, label: "δ = 0.25", makespan: 648.8, dl: 18.9, localPct: 62, note: "Compared with the tightest budget, the batch finishes sooner but decode latency rises (+3.5 ms/tok)" },
      { delta: 0.5, label: "δ = 0.5", makespan: 639.3, dl: 22.5, localPct: 75, note: "More stages run locally than at the next tighter budget, with little change in makespan" },
      { delta: 1.0, label: "δ = 1.0 (default)", makespan: 602.5, dl: 26.7, localPct: 85.3, note: "With 85.3% of later stages running locally, cost is 2.21× lower than with vLLM++" },
      { delta: 1000, label: "δ = ∞ (no limit)", makespan: 559.3, dl: 54.5, localPct: 98, note: "Removing the limit gives the shortest makespan and the highest decode latency" },
    ],
  },
  glm: {
    label: "GLM-4.7-Flash",
    homeRateAt1: 96.7,
    vllmPlusPlus: { makespan: 2695.8, dl: 42.5, cost: 0.516, split: "2P2D" },
    stdPd: { makespan: 1409.0, dl: 131.9 },
    sweep: [
      { delta: 0.1, label: "δ = 0.1", makespan: 1231.9, dl: 125.0, localPct: 72, note: "Makespan and decode latency are both lower than with standard P/D" },
      { delta: 0.25, label: "δ = 0.25", makespan: 1191.9, dl: 118.7, localPct: 84, note: "Decode latency is lowest at this budget" },
      { delta: 0.5, label: "δ = 0.5", makespan: 1236.7, dl: 131.1, localPct: 92, note: "Most feedback and refinement stages prefill locally" },
      { delta: 1.0, label: "δ = 1.0 (default)", makespan: 1242.9, dl: 139.5, localPct: 96.7, note: "The home instance handles 96.7% of later stages. Cost is 2.11× lower than with vLLM++" },
      { delta: 1000, label: "δ = ∞ (no limit)", makespan: 1105.1, dl: 212.6, localPct: 100, note: "Running 100% of later stages locally gives the shortest makespan at 212.6 ms/tok" },
    ],
  },
};

export const FP8_MEMORY = [
  {
    id: "glm",
    label: "GLM-4.7-Flash",
    arch: "MoE · MLA",
    bf16BytesPerTok: 54144,
    fp8BytesPerTok: 27072,
    bf16SeqGB: 7.1,
    fp8SeqGB: 3.55,
    bf16Batch: 9,
    fp8Batch: 19,
    ratio: "2.11×",
  },
  {
    id: "q14",
    label: "Qwen3-14B",
    arch: "Dense · GQA",
    bf16BytesPerTok: 163840,
    fp8BytesPerTok: 81920,
    bf16SeqGB: 21.47,
    fp8SeqGB: 10.74,
    bf16Batch: 4,
    fp8Batch: 9,
    ratio: "2.25×",
  },
  {
    id: "q38",
    label: "Qwen3.8-27B",
    arch: "Hybrid · GDN",
    bf16BytesPerTok: 65536,
    fp8BytesPerTok: 32768,
    bf16SeqGB: 10.58,
    fp8SeqGB: 6.26,
    bf16Batch: 6,
    fp8Batch: 11,
    ratio: "1.83×",
  },
];

export const STAGE_ATTRIBUTION_128K = [
  {
    model: "Qwen3-14B",
    vllm: { actor: 340.5, feedback: 344.0, refine: 349.7, ratio: 2.04 },
    tr: { actor: 288.8, feedback: 36.6, refine: 18.8, ratio: 0.19 },
  },
  {
    model: "Qwen3.8-27B",
    vllm: { actor: 357.4, feedback: 360.4, refine: 372.7, ratio: 2.05 },
    tr: { actor: 391.8, feedback: 61.4, refine: 48.8, ratio: 0.28 },
  },
  {
    model: "GLM-4.7-Flash",
    vllm: { actor: 639.0, feedback: 648.4, refine: 654.7, ratio: 2.04 },
    tr: { actor: 640.1, feedback: 234.5, refine: 208.9, ratio: 0.69 },
  },
];

export const BENCHMARKS = {
  colocated: {
    title: "Colocated inference (4×H200 BF16 or 4×B200 TP4 NVFP4)",
    subtitle: "Cost includes input and output tokens ($/1M tokens). On H200, later stages reuse 99–100% of the matched prefix with TurboReflect and 6–39% with colocated vLLM++.",
    unit: "$/1M tok",
    rows: [
      { model: "Qwen3-14B · 32k", hw: "4×H200", vllm: 0.273, vllmpp: 0.163, tr: 0.0878, vsVllm: "3.11×", vsPp: "1.86×" },
      { model: "Qwen3-14B · 128k", hw: "4×H200", vllm: 0.418, vllmpp: 0.310, tr: 0.140, vsVllm: "2.99×", vsPp: "2.21×" },
      { model: "Kimi-K2.6 (1T) · 128k", hw: "4×B200", vllm: 2.026, vllmpp: 1.371, tr: 0.785, vsVllm: "2.58×", vsPp: "1.75×" },
      { model: "Qwen3.8-27B · 128k", hw: "4×H200", vllm: 0.357, vllmpp: 0.363, tr: 0.165, vsVllm: "2.17×", vsPp: "2.20×" },
      { model: "Qwen3.8-27B · 32k", hw: "4×H200", vllm: 0.323, vllmpp: 0.243, tr: 0.175, vsVllm: "1.84×", vsPp: "1.39×" },
      { model: "GLM-4.7-Flash · 128k", hw: "4×H200", vllm: 0.373, vllmpp: 0.390, tr: 0.208, vsVllm: "1.79×", vsPp: "1.88×" },
      { model: "Kimi-K2.6 (1T) · 32k", hw: "4×B200", vllm: 1.624, vllmpp: 1.277, tr: 0.938, vsVllm: "1.73×", vsPp: "1.36×" },
      { model: "GLM-4.7-Flash · 32k", hw: "4×H200", vllm: 0.229, vllmpp: 0.259, tr: 0.173, vsVllm: "1.33×", vsPp: "1.50×" },
    ],
  },
  disaggregated: {
    title: "Separate prefill and decode (4×H200, 2P2D, δ = 1)",
    subtitle: "At 128k, TurboReflect reduces cost by 2.11–2.73× relative to the cheapest vLLM++ split and end-to-end latency by 2.0–3.8× relative to vLLM (4 colocated engines).",
    unit: "$/1M tok",
    rows: [
      { model: "Qwen3-14B · 128k", hw: "E2E: 929s → 245s", vllm: 0.418, vllmpp: 0.420, tr: 0.154, vsVllm: "2.71×", vsPp: "2.73×", dl: "99 → 23.7 ms/tok" },
      { model: "Qwen3-14B · 32k", hw: "E2E: 580s → 159s", vllm: 0.273, vllmpp: 0.213, tr: 0.101, vsVllm: "2.70×", vsPp: "2.11×", dl: "86 → 25.5 ms/tok" },
      { model: "Qwen3.8-27B · 128k", hw: "E2E: 1014s → 375s", vllm: 0.357, vllmpp: 0.448, tr: 0.203, vsVllm: "1.76×", vsPp: "2.21×", dl: "137 → 26.5 ms/tok" },
      { model: "GLM-4.7-Flash · 128k", hw: "E2E: 1756s → 859s", vllm: 0.373, vllmpp: 0.516, tr: 0.244, vsVllm: "1.53×", vsPp: "2.11×", dl: "225 → 141 ms/tok" },
      { model: "Qwen3.8-27B · 32k", hw: "E2E: 476s → 211s", vllm: 0.323, vllmpp: 0.309, tr: 0.213, vsVllm: "1.52×", vsPp: "1.45×", dl: "96 → 27.2 ms/tok" },
      { model: "GLM-4.7-Flash · 32k", hw: "E2E: 1024s → 658s", vllm: 0.229, vllmpp: 0.400, tr: 0.179, vsVllm: "1.28×", vsPp: "2.23×", dl: "149 → 172 ms/tok" },
    ],
  },
  multiround: {
    title: "Multi-round reflection (128k, 4×H200)",
    subtitle: "Relative to a 1-round program, each extra round adds 8–39% with colocated TurboReflect and 68–69% with vLLM. Over three rounds, cost falls by up to 6.06×.",
    unit: "$/1M tok",
    rows: [
      { model: "Qwen3-14B · 3-Stage × 3 Rounds", hw: "Colocated", vllm: 0.418, vllmpp: 0.279, tr: 0.069, vsVllm: "6.06×", vsPp: "4.04×" },
      { model: "Qwen3-14B · 2-Stage × 3 Rounds", hw: "Colocated", vllm: 0.494, vllmpp: 0.296, tr: 0.116, vsVllm: "4.26×", vsPp: "2.55×" },
      { model: "Qwen3.8-27B · 3-Stage × 3 Rounds", hw: "Colocated", vllm: 0.358, vllmpp: 0.296, tr: 0.0887, vsVllm: "4.04×", vsPp: "3.34×" },
      { model: "Qwen3.8-27B · 2-Stage × 3 Rounds", hw: "Colocated", vllm: 0.424, vllmpp: 0.366, tr: 0.152, vsVllm: "2.79×", vsPp: "2.41×" },
      { model: "GLM-4.7-Flash · 3-Stage × 3 Rounds", hw: "Colocated", vllm: 0.375, vllmpp: 0.369, tr: 0.156, vsVllm: "2.40×", vsPp: "2.37×" },
      { model: "GLM-4.7-Flash · 2-Stage × 3 Rounds", hw: "Colocated", vllm: 0.463, vllmpp: 0.476, tr: 0.276, vsVllm: "1.68×", vsPp: "1.72×" },
    ],
  },
  video: {
    title: "Video editing with up to 240k vision tokens",
    subtitle: "The 117 editing tasks cover 799 clips (8.0 hours). Later stages reuse 88–99% of the prefix with TurboReflect and 0–28% with vLLM++.",
    unit: "$/1M tok",
    rows: [
      { model: "Qwen3.8-27B · Colocated (1×H200)", hw: "Prefix reuse: 0% → 99%", vllm: 0.480, vllmpp: 0.438, tr: 0.201, vsVllm: "2.39×", vsPp: "2.18×" },
      { model: "Qwen3.8-27B · P/D 2P2D (4×H200)", hw: "Prefix reuse: 28% → 98%", vllm: null, vllmpp: 0.775, tr: 0.348, vsVllm: null, vsPp: "2.23×" },
      { model: "Kimi-K2.6 1T · Colocated (4×B200)", hw: "Prefix reuse: 0% → 88%", vllm: 3.910, vllmpp: 3.461, tr: 2.605, vsVllm: "1.50×", vsPp: "1.33×" },
    ],
  },
};

export const QUALITY_TABLE = [
  { bench: "RULER (200 items, 32k)", model: "GLM-4.7-Flash", initBf16: "88.6", initFp8: "88.1", finalBf16: "86.0", finalFp8: "88.0", p: "0.78 / 0.053" },
  { bench: "RULER (200 items, 32k)", model: "Qwen3-14B", initBf16: "93.2", initFp8: "92.2", finalBf16: "90.1", finalFp8: "89.1", p: "0.51 / 0.53" },
  { bench: "RULER (200 items, 32k)", model: "Qwen3.8-27B", initBf16: "97.2", initFp8: "98.1", finalBf16: "99.9", finalFp8: "99.5", p: "0.33 / 1.00" },
  { bench: "LongBench-v2 (503 items)", model: "GLM-4.7-Flash", initBf16: "30.8", initFp8: "32.0", finalBf16: "28.8", finalFp8: "33.6", p: "0.33 / 0.018" },
  { bench: "LongBench-v2 (503 items)", model: "Qwen3-14B", initBf16: "33.4", initFp8: "35.8", finalBf16: "32.8", finalFp8: "33.8", p: "0.096 / 0.65" },
  { bench: "LongBench-v2 (503 items)", model: "Qwen3.8-27B", initBf16: "41.7", initFp8: "40.6", finalBf16: "50.3", finalFp8: "46.1", p: "0.44 / 0.024" },
  { bench: "LongBench-Internal (Text+Video)", model: "Qwen3.8-27B (mean)", initBf16: "41.5", initFp8: "41.5", finalBf16: "50.1", finalFp8: "50.9", p: "0.93 / 0.63" },
];
