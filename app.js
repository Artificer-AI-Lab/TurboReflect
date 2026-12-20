import {
  VERIFY_COST_128K,
  PD_DELTA_128K,
  FP8_MEMORY,
  STAGE_ATTRIBUTION_128K,
  BENCHMARKS,
  QUALITY_TABLE,
} from "./data.js";

/* ==========================================================================
   1. Navigation, figure viewer, and clipboard controls
   ========================================================================== */
function initChrome() {
  const navLinks = [...document.querySelectorAll(".nav-links a")];
  const sections = navLinks
    .map((a) => document.querySelector(a.getAttribute("href")))
    .filter(Boolean);

  const navIo = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          const id = entry.target.id;
          navLinks.forEach((a) => {
            a.classList.toggle("active", a.getAttribute("href") === `#${id}`);
          });
        }
      }
    },
    { rootMargin: "-25% 0px -65% 0px" }
  );
  sections.forEach((s) => navIo.observe(s));

  // Enlarged overview
  const lightbox = document.getElementById("overview-lightbox");
  const openLightbox = () => {
    if (!lightbox) return;
    lightbox.classList.add("open");
    lightbox.setAttribute("aria-hidden", "false");
  };
  const closeLightbox = () => {
    if (!lightbox) return;
    lightbox.classList.remove("open");
    lightbox.setAttribute("aria-hidden", "true");
  };
  document.getElementById("overview-zoom-btn")?.addEventListener("click", openLightbox);
  document.getElementById("overview-img-trigger")?.addEventListener("click", openLightbox);
  document.getElementById("overview-lightbox-close")?.addEventListener("click", closeLightbox);
  lightbox?.addEventListener("click", (e) => {
    if (e.target === lightbox) closeLightbox();
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });

  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.innerText.trim());
        const prev = btn.textContent;
        btn.textContent = "Copied ✓";
        btn.classList.add("copied");
        setTimeout(() => {
          btn.textContent = prev;
          btn.classList.remove("copied");
        }, 1800);
      } catch {
        // Leave the button unchanged if clipboard access is denied.
      }
    });
  });
}

/* ==========================================================================
   2. Illustrative execution timeline
   ========================================================================== */
const HERO_SCENARIOS = {
  text128k: {
    subtitle: "Qwen3-14B · 128k · 4×H200",
    vllmTotal: 1.0,
    trTotal: 0.334,
    vllmCost: 0.418,
    trCost: 0.140,
    vllmTime: 929,
    trTime: 245,
    speedupLabel: "2.99× lower cost · 3.79× faster E2E",
    vllmSegs: [
      { start: 0.0, end: 0.14, type: "prefill", label: "S1 · 128k prefill" },
      { start: 0.14, end: 0.31, type: "decode", label: "Gen" },
      { start: 0.31, end: 0.35, type: "evict", label: "Evict" },
      { start: 0.35, end: 0.50, type: "waste", label: "Repeat 128k" },
      { start: 0.50, end: 0.66, type: "decode", label: "Feedback" },
      { start: 0.66, end: 0.70, type: "evict", label: "Evict" },
      { start: 0.70, end: 0.85, type: "waste", label: "Repeat 128k" },
      { start: 0.85, end: 1.0, type: "decode", label: "Refine" },
    ],
    trSegs: [
      { start: 0.0, end: 0.13, type: "prefill_ok", label: "S1 · FP8 KV" },
      { start: 0.13, end: 0.24, type: "decode_tr", label: "Gen" },
      { start: 0.24, end: 0.255, type: "hold", label: "" },
      { start: 0.255, end: 0.295, type: "draft", label: "FB" },
      { start: 0.295, end: 0.305, type: "hold", label: "" },
      { start: 0.305, end: 0.334, type: "draft", label: "Ref" },
    ],
  },
  multiround: {
    subtitle: "Qwen3-14B · 128k · 3 stages × 3 rounds",
    vllmTotal: 1.0,
    trTotal: 0.165,
    vllmCost: 0.418,
    trCost: 0.069,
    vllmTime: 2840,
    trTime: 468,
    speedupLabel: "6.06× lower cost · +8–39% per round",
    vllmSegs: [
      { start: 0.0, end: 0.32, type: "waste", label: "Round 1 (3× prefill)" },
      { start: 0.33, end: 0.66, type: "waste", label: "Round 2 (3× prefill)" },
      { start: 0.67, end: 1.0, type: "waste", label: "Round 3 (3× prefill)" },
    ],
    trSegs: [
      { start: 0.0, end: 0.065, type: "prefill_ok", label: "R1 KV" },
      { start: 0.065, end: 0.105, type: "draft", label: "R1" },
      { start: 0.105, end: 0.135, type: "hold", label: "R2" },
      { start: 0.135, end: 0.165, type: "draft", label: "R3" },
    ],
  },
  video240k: {
    subtitle: "Qwen3.8-27B · Up to 240k vision tokens",
    vllmTotal: 1.0,
    trTotal: 0.371,
    vllmCost: 0.480,
    trCost: 0.201,
    vllmTime: 1096,
    trTime: 407,
    speedupLabel: "2.39× lower cost · 99% reuse vs 0%",
    vllmSegs: [
      { start: 0.0, end: 0.21, type: "prefill", label: "240k vision prefill" },
      { start: 0.21, end: 0.33, type: "decode", label: "Edit 1" },
      { start: 0.33, end: 0.55, type: "waste", label: "Repeat 240k prefill" },
      { start: 0.55, end: 0.67, type: "decode", label: "Critique" },
      { start: 0.67, end: 0.89, type: "waste", label: "Repeat 240k prefill" },
      { start: 0.89, end: 1.0, type: "decode", label: "Refine" },
    ],
    trSegs: [
      { start: 0.0, end: 0.19, type: "prefill_ok", label: "Cache 240k tokens" },
      { start: 0.19, end: 0.28, type: "decode_tr", label: "Edit 1" },
      { start: 0.28, end: 0.30, type: "hold", label: "" },
      { start: 0.30, end: 0.335, type: "draft", label: "FB" },
      { start: 0.335, end: 0.371, type: "draft", label: "Ref" },
    ],
  },
};

function initHeroSimulator() {
  const canvas = document.getElementById("hero-sim-canvas");
  const playBtn = document.getElementById("hero-play-btn");
  const scrub = document.getElementById("hero-scrub-range");
  const pctEl = document.getElementById("hero-scrub-pct");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  let activeKey = "text128k";
  let playing = true;
  let visible = true;
  let progressT = 0; // 0..1
  let pauseHold = 0;
  let lastTs = performance.now();
  let lastPaint = 0;
  let rafId = null;
  const DURATION_S = 8.0;
  const HOLD_S = 2.0;

  let w = 0, h = 0, dpr = 1;
  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    w = rect.width;
    h = rect.height;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawFrame();
  }

  function scheduleLoop() {
    if (rafId == null && visible && playing) {
      lastTs = performance.now();
      rafId = requestAnimationFrame(tick);
    }
  }

  function stopLoop() {
    if (rafId != null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  // Pause rendering while the canvas is offscreen.
  const visIo = new IntersectionObserver(
    (entries) => {
      visible = entries[0]?.isIntersecting ?? true;
      if (visible && playing) scheduleLoop();
      else stopLoop();
    },
    { threshold: 0.01 }
  );
  visIo.observe(canvas);

  document.querySelectorAll("#hero-scenario-tabs button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#hero-scenario-tabs button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeKey = btn.dataset.scenario;
      progressT = 0;
      pauseHold = 0;
      playing = true;
      playBtn.textContent = "❚❚";
      drawFrame();
      scheduleLoop();
    });
  });

  playBtn?.addEventListener("click", () => {
    playing = !playing;
    if (playing && progressT >= 1) progressT = 0;
    playBtn.textContent = playing ? "❚❚" : "▶";
    if (playing) scheduleLoop();
    else stopLoop();
  });

  scrub?.addEventListener("input", () => {
    playing = false;
    stopLoop();
    playBtn.textContent = "▶";
    progressT = parseInt(scrub.value, 10) / 1000;
    drawFrame();
  });

  function roundRect(x, y, rw, rh, r) {
    if (rw <= 0) return;
    const rad = Math.min(r, rw / 2, rh / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + rw, y, x + rw, y + rh, rad);
    ctx.arcTo(x + rw, y + rh, x, y + rh, rad);
    ctx.arcTo(x, y + rh, x, y, rad);
    ctx.arcTo(x, y, x + rw, y, rad);
    ctx.closePath();
  }

  const COLORS = {
    prefill: "#94a3b8",
    decode: "#cbd5e1",
    evict: "#e2e8f0",
    waste: "#e11d48",
    prefill_ok: "#059669",
    hold: "#10b981",
    decode_tr: "#0071e3",
    draft: "#4f46e5",
  };

  function drawFrame() {
    if (pctEl) pctEl.textContent = `${Math.round(progressT * 100)}%`;
    if (scrub) scrub.value = String(Math.round(progressT * 1000));
    if (w <= 0 || h <= 0) return;

    const sc = HERO_SCENARIOS[activeKey];
    const t = progressT;
    ctx.clearRect(0, 0, w, h);

    const padX = 12;
    const trackX = padX;
    const trackW = Math.max(200, w - padX * 2);

    ctx.font = '500 12px "JetBrains Mono", monospace';
    ctx.fillStyle = "#6e6e73";
    ctx.fillText(sc.subtitle, trackX, 20);

    const badgeText = t >= sc.trTotal ? sc.speedupLabel : `Progress · ${Math.round(t * 100)}%`;
    ctx.textAlign = "right";
    ctx.fillStyle = t >= sc.trTotal ? "#0071e3" : "#86868b";
    ctx.fillText(badgeText, trackX + trackW, 20);
    ctx.textAlign = "left";

    function drawTrack(yBase, title, isTr, segs, doneAt, costMax, timeMax) {
      const progress = Math.min(t, doneAt);
      const fracDone = progress / doneAt;
      const curCost = (costMax * fracDone).toFixed(3);
      const curTime = Math.round(timeMax * fracDone);

      ctx.font = '600 14px "Inter", -apple-system, sans-serif';
      ctx.fillStyle = isTr ? "#1d1d1f" : "#6e6e73";
      ctx.fillText(title, trackX, yBase);

      ctx.font = '600 12px "JetBrains Mono", monospace';
      ctx.textAlign = "right";
      ctx.fillStyle = isTr ? "#0071e3" : "#e11d48";
      ctx.fillText(`$${curCost}/1M tok · ${curTime}s E2E`, trackX + trackW, yBase);
      ctx.textAlign = "left";

      const barY = yBase + 13;
      const barH = 52;
      roundRect(trackX, barY, trackW, barH, 12);
      ctx.fillStyle = "#f5f5f7";
      ctx.fill();
      ctx.strokeStyle = isTr ? "rgba(0,113,227,0.22)" : "rgba(0,0,0,0.08)";
      ctx.lineWidth = 1;
      ctx.stroke();

      for (const s of segs) {
        if (t <= s.start) continue;
        const segEnd = Math.min(t, s.end);
        const sx = trackX + s.start * trackW + 2;
        const sw = Math.max(0, (segEnd - s.start) * trackW - 4);
        if (sw < 1) continue;

        roundRect(sx, barY + 5, sw, barH - 10, 8);
        if (s.type === "draft") {
          const g = ctx.createLinearGradient(sx, barY, sx + sw, barY);
          g.addColorStop(0, "#0071e3");
          g.addColorStop(1, "#4f46e5");
          ctx.fillStyle = g;
        } else {
          ctx.fillStyle = COLORS[s.type] || "#94a3b8";
        }
        ctx.fill();

        if (s.label) {
          ctx.font = '600 11px "Inter", sans-serif';
          const textW = ctx.measureText(s.label).width;
          if (sw > textW + 16) {
            ctx.fillStyle = s.type === "decode" || s.type === "evict" ? "#334155" : "#ffffff";
            ctx.fillText(s.label, sx + 8, barY + 30);
          }
        }
      }

      if (isTr && t > doneAt) {
        const doneX = trackX + doneAt * trackW + 8;
        const savedW = Math.max(0, (t - doneAt) * trackW - 12);
        if (savedW > 8) {
          roundRect(doneX, barY + 5, savedW, barH - 10, 8);
          ctx.fillStyle = "rgba(5, 150, 105, 0.08)";
          ctx.fill();
          ctx.setLineDash([5, 5]);
          ctx.strokeStyle = "rgba(5, 150, 105, 0.45)";
          ctx.stroke();
          ctx.setLineDash([]);

          if (savedW > 140) {
            ctx.font = '600 12px "JetBrains Mono", monospace';
            ctx.fillStyle = "#059669";
            ctx.fillText("Program complete", doneX + 14, barY + 30);
          }
        }
      }

      const cursorX = trackX + progress * trackW;
      ctx.strokeStyle = isTr ? "#0071e3" : "#e11d48";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cursorX, barY - 3);
      ctx.lineTo(cursorX, barY + barH + 3);
      ctx.stroke();
    }

    drawTrack(60, "vLLM", false, sc.vllmSegs, sc.vllmTotal, sc.vllmCost, sc.vllmTime);
    drawTrack(176, "TurboReflect", true, sc.trSegs, sc.trTotal, sc.trCost, sc.trTime);

    ctx.font = '400 11px "JetBrains Mono", monospace';
    ctx.fillStyle = "#86868b";
    for (let i = 0; i <= 4; i++) {
      const tx = trackX + (trackW * i) / 4;
      ctx.textAlign = i === 4 ? "right" : i === 0 ? "left" : "center";
      ctx.fillText(`${Math.round((sc.vllmTime * i) / 4)}s`, tx, h - 8);
    }
    ctx.textAlign = "left";
  }

  function tick(now) {
    rafId = null;
    if (!visible || !playing) return;
    // Limit rendering to about 30 frames per second.
    if (now - lastPaint >= 32) {
      const dt = Math.min(0.06, (now - lastTs) / 1000);
      lastTs = now;
      lastPaint = now;

      if (progressT < 1) {
        progressT = Math.min(1, progressT + dt / DURATION_S);
      } else {
        pauseHold += dt;
        if (pauseHold >= HOLD_S) {
          progressT = 0;
          pauseHold = 0;
        }
      }
      drawFrame();
    }
    rafId = requestAnimationFrame(tick);
  }

  resize();
  window.addEventListener("resize", resize);
  scheduleLoop();
}

/* ==========================================================================
   3. System components in Figure 2 order
   ========================================================================== */
const STORY_META = [
  {
    title: "01 · KV cache capacity",
    badge: "BF16 vs FP8",
    caption: "<strong>KV precision</strong> also affects verification time. We measure it separately for BF16 and FP8.",
  },
  {
    title: "02 · Context reuse",
    badge: "running > held > new",
    caption: "Later stages reuse <strong>99–100%</strong> of the matched prefix. The scheduler excludes held blocks from free capacity.",
  },
  {
    title: "03 · Stage placement",
    badge: "2P2D",
    caption: "The home instance handles <strong>85–97%</strong> of later stages. Remote prefill uses NIXL to transfer only missing KV blocks.",
  },
  {
    title: "04 · Draft length",
    badge: "SuffixDecoding",
    caption: "<strong>Draft length</strong> changes how many tokens the model verifies together. The target sampling distribution stays the same.",
  },
];

/* ==========================================================================
   Component diagrams
   ========================================================================== */
function initScrollytelling() {
  const steps = [...document.querySelectorAll(".story-step")];
  const svg = document.getElementById("story-svg");
  if (!svg || !steps.length) return;

  const titleEl = document.getElementById("story-stage-title");
  const badgeEl = document.getElementById("story-stage-badge");
  const captionEl = document.getElementById("story-caption").querySelector("span");

  function renderStepSvg(idx) {
    if (idx === 0) {
      // 01. KV cache quantization
      svg.innerHTML = `
        <text x="20" y="28" fill="#0071e3" font-size="11" font-weight="600" font-family="JetBrains Mono, monospace">FP8 stores 2× as many KV entries in the same memory</text>
        <text x="20" y="64" fill="#6e6e73" font-size="11.5" font-weight="600" font-family="JetBrains Mono, monospace">BF16 (16-bit)</text>
        <rect x="130" y="44" width="198" height="34" rx="8" fill="#f1f5f9" stroke="#94a3b8" />
        <text x="229" y="65" text-anchor="middle" fill="#475569" font-size="11.5" font-weight="600" font-family="JetBrains Mono, monospace">Context A (128k)</text>
        <rect x="336" y="44" width="198" height="34" rx="8" fill="#f1f5f9" stroke="#94a3b8" />
        <text x="435" y="65" text-anchor="middle" fill="#475569" font-size="11.5" font-weight="600" font-family="JetBrains Mono, monospace">Context B (128k)</text>

        <text x="20" y="116" fill="#0071e3" font-size="11.5" font-weight="600" font-family="JetBrains Mono, monospace">FP8 (8-bit)</text>
        <rect class="svg-pulse" x="130" y="96" width="96" height="34" rx="8" fill="rgba(0,113,227,0.13)" stroke="#0071e3" />
        <text x="178" y="117" text-anchor="middle" fill="#0058b0" font-size="11" font-weight="600" font-family="JetBrains Mono, monospace">Context A</text>
        <rect class="svg-pulse" style="animation-delay:.25s" x="232" y="96" width="96" height="34" rx="8" fill="rgba(0,113,227,0.13)" stroke="#0071e3" />
        <text x="280" y="117" text-anchor="middle" fill="#0058b0" font-size="11" font-weight="600" font-family="JetBrains Mono, monospace">Context B</text>
        <rect class="svg-pulse" style="animation-delay:.5s" x="334" y="96" width="96" height="34" rx="8" fill="rgba(5,150,105,0.14)" stroke="#059669" />
        <text x="382" y="117" text-anchor="middle" fill="#047857" font-size="11" font-weight="600" font-family="JetBrains Mono, monospace">Context C</text>
        <rect class="svg-pulse" style="animation-delay:.75s" x="436" y="96" width="98" height="34" rx="8" fill="rgba(79,70,229,0.14)" stroke="#4f46e5" />
        <text x="485" y="117" text-anchor="middle" fill="#4338ca" font-size="11" font-weight="600" font-family="JetBrains Mono, monospace">Context D</text>

        <rect x="20" y="156" width="514" height="106" rx="14" fill="#f5f5f7" stroke="rgba(0,0,0,0.08)" />
        <text x="38" y="184" fill="#1d1d1f" font-size="12.5" font-weight="600" font-family="Inter, sans-serif">Verification on GLM with an FP8 KV cache</text>
        <text x="38" y="209" fill="#424245" font-size="11.5" font-family="JetBrains Mono, monospace">• Attention time A_B(n) depends on KV precision.</text>
        <text x="38" y="232" fill="#e11d48" font-size="11.5" font-weight="600" font-family="JetBrains Mono, monospace">• Native SuffixDecoding costs more than no drafting (+25%).</text>
        <text x="38" y="252" fill="#059669" font-size="11.5" font-weight="600" font-family="JetBrains Mono, monospace">• Adaptive draft length stays within 1.3% of that baseline.</text>

        <text x="20" y="298" fill="#6e6e73" font-size="10.2" font-family="JetBrains Mono, monospace">H200, 128k · GLM 9→19 (2.11×) · Qwen3-14B 4→9 (2.25×) · Qwen3.8 6→11 (1.83×)</text>
      `;
    } else if (idx === 1) {
      // 02. Program-level context reuse
      const lanes = [
        { y: 48, name: "Stage 1 · Generation", tag: "Write FP8 KV (½ the bytes)", col: "#0071e3", fill: "rgba(0,113,227,0.14)" },
        { y: 126, name: "Between stages", tag: "Hold KV blocks · 0 evictions", col: "#059669", fill: "rgba(5,150,105,0.16)" },
        { y: 204, name: "Stages 2/3 · Resume", tag: "100% reuse · prefill ℓ new tokens", col: "#4f46e5", fill: "rgba(79,70,229,0.14)" },
      ];
      const laneSvg = lanes.map((ln, lIdx) => {
        const blocks = Array.from({ length: 8 }, (_, b) => `<rect class="${lIdx === 1 ? "svg-pulse" : ""}" style="animation-delay:${b * 0.12}s" x="${312 + b * 27}" y="${ln.y + 15}" width="22" height="28" rx="5" fill="${ln.fill}" stroke="${ln.col}" />`).join("");
        return `
          <rect x="20" y="${ln.y}" width="520" height="58" rx="14" fill="#f5f5f7" stroke="rgba(0,0,0,0.08)" />
          <text x="36" y="${ln.y + 25}" fill="#1d1d1f" font-size="13" font-weight="600" font-family="Inter, sans-serif">${ln.name}</text>
          <text x="36" y="${ln.y + 44}" fill="${ln.col}" font-size="11" font-weight="600" font-family="JetBrains Mono, monospace">${ln.tag}</text>
          ${blocks}
        `;
      }).join("");
      svg.innerHTML = `
        <text x="20" y="28" fill="#059669" font-size="11" font-weight="600" font-family="JetBrains Mono, monospace">Admission priority · running &gt; held or reserved &gt; new</text>
        ${laneSvg}
        <line class="svg-flow" x1="420" y1="106" x2="420" y2="126" stroke="#059669" stroke-width="2.5" />
        <line class="svg-flow" x1="420" y1="184" x2="420" y2="204" stroke="#059669" stroke-width="2.5" />
        <text x="20" y="302" fill="#6e6e73" font-size="11.5" font-family="JetBrains Mono, monospace">Hybrid models also retain GDN/Mamba boundary states.</text>
      `;
    } else if (idx === 2) {
      // 03. Locality-aware P/D
      svg.innerHTML = `
        <text x="20" y="26" fill="#4f46e5" font-size="11" font-weight="600" font-family="JetBrains Mono, monospace">2P2D · Local prefill and incremental KV transfer</text>
        <line class="svg-flow" x1="176" y1="126" x2="384" y2="126" stroke="rgba(79,70,229,0.45)" stroke-width="2.2" />
        <line x1="176" y1="226" x2="384" y2="226" stroke="rgba(79,70,229,0.2)" stroke-width="1.8" />
        <line x1="176" y1="126" x2="384" y2="226" stroke="rgba(79,70,229,0.18)" stroke-width="1.6" stroke-dasharray="5 4" />
        <circle class="svg-nixl-dot" cx="179" cy="126" r="4.5" fill="#4f46e5" />
        <text x="280" y="112" text-anchor="middle" fill="#4f46e5" font-size="10.5" font-weight="600" font-family="JetBrains Mono, monospace">NIXL 65–75 GB/s</text>
        <path class="svg-flow" d="M 434 86 A 28 24 0 1 1 490 86" fill="none" stroke="#059669" stroke-width="2.4" />
        <polygon points="490,86 484,78 495,80" fill="#059669" />
        <text x="462" y="54" text-anchor="middle" fill="#059669" font-size="10.5" font-weight="600" font-family="JetBrains Mono, monospace">85–97% local</text>
        <rect x="20" y="90" width="156" height="72" rx="14" fill="#f5f5f7" stroke="rgba(0,0,0,0.1)" />
        <text x="34" y="119" fill="#1d1d1f" font-size="12.5" font-weight="600" font-family="Inter, sans-serif">Prefill P0</text>
        <text x="34" y="140" fill="#6e6e73" font-size="10.5" font-family="JetBrains Mono, monospace">Stage 1 or offload</text>
        <rect x="20" y="190" width="156" height="72" rx="14" fill="#f5f5f7" stroke="rgba(0,0,0,0.1)" />
        <text x="34" y="219" fill="#1d1d1f" font-size="12.5" font-weight="600" font-family="Inter, sans-serif">Prefill P1</text>
        <text x="34" y="240" fill="#6e6e73" font-size="10.5" font-family="JetBrains Mono, monospace">Stage 1 or offload</text>
        <rect x="384" y="90" width="156" height="72" rx="14" fill="rgba(0,113,227,0.08)" stroke="#0071e3" stroke-width="1.5" />
        <text x="398" y="119" fill="#1d1d1f" font-size="12.5" font-weight="600" font-family="Inter, sans-serif">Decode D0 (home)</text>
        <text x="398" y="140" fill="#0058b0" font-size="10.5" font-weight="600" font-family="JetBrains Mono, monospace">Holds this KV cache</text>
        <rect x="384" y="190" width="156" height="72" rx="14" fill="#f5f5f7" stroke="rgba(0,0,0,0.1)" />
        <text x="398" y="219" fill="#1d1d1f" font-size="12.5" font-weight="600" font-family="Inter, sans-serif">Decode D1</text>
        <text x="398" y="240" fill="#6e6e73" font-size="10.5" font-family="JetBrains Mono, monospace">Other programs</text>
        <rect x="20" y="282" width="520" height="44" rx="12" fill="rgba(5,150,105,0.08)" stroke="rgba(5,150,105,0.3)" />
        <text x="280" y="309" text-anchor="middle" fill="#047857" font-size="11.2" font-weight="600" font-family="JetBrains Mono, monospace">Ω = δ·Σ b_s p_s − Σ b_s x_s ≥ 0 · Split cost ratio 1.08–1.18×</text>
      `;
    } else {
      // 04. Adaptive draft length
      const optCut = 5;
      const toks = Array.from({ length: 12 }, (_, i) => {
        const kept = i < optCut;
        const x = 20 + i * 43.5;
        return `
          <rect class="${kept ? "svg-pulse" : ""}" style="animation-delay:${i * 0.14}s" x="${x}" y="72" width="38" height="44" rx="8" fill="${kept ? "rgba(0,113,227,0.14)" : "#f5f5f7"}" stroke="${kept ? "#0071e3" : "rgba(0,0,0,0.08)"}" />
          <text x="${x + 19}" y="98" text-anchor="middle" fill="${kept ? "#0058b0" : "#9ca3af"}" font-size="11" font-weight="600" font-family="JetBrains Mono, monospace">d${i + 1}</text>
        `;
      }).join("");
      const cutX = 20 + optCut * 43.5 - 3;
      svg.innerHTML = `
        <text x="20" y="28" fill="#0071e3" font-size="11" font-weight="600" font-family="JetBrains Mono, monospace">Choosing a draft length for one request</text>
        <text x="20" y="58" fill="#6e6e73" font-size="11.5" font-family="Inter, sans-serif">The model verifies the SuffixDecoding tokens in blue.</text>
        ${toks}
        <line class="svg-flow" x1="${cutX}" y1="62" x2="${cutX}" y2="128" stroke="#059669" stroke-width="2.4" />
        <rect x="20" y="148" width="520" height="112" rx="16" fill="#f5f5f7" stroke="rgba(0,113,227,0.22)" />
        <text x="38" y="180" fill="#1d1d1f" font-size="13" font-weight="600" font-family="JetBrains Mono, monospace">Keep k* = ${optCut} of 12 draft tokens</text>
        <text x="38" y="208" fill="#424245" font-size="12" font-family="JetBrains Mono, monospace">Estimate savings using L_B(K), A_B(n), and s_B.</text>
        <text x="38" y="236" fill="#059669" font-size="12" font-weight="600" font-family="JetBrains Mono, monospace">Verify only if expected savings cover the step overhead.</text>
        <text x="20" y="298" fill="#6e6e73" font-size="11.5" font-family="JetBrains Mono, monospace">Calibration per deployment (BF16 or FP8) · 5–21 GPU-min</text>
      `;
    }
  }

  function setStep(idx) {
    steps.forEach((el, i) => el.classList.toggle("active", i === idx));
    titleEl.textContent = STORY_META[idx].title;
    badgeEl.textContent = STORY_META[idx].badge;
    captionEl.innerHTML = STORY_META[idx].caption;
    renderStepSvg(idx);
  }

  steps.forEach((el, i) => el.addEventListener("click", () => setStep(i)));
  setStep(0);
}

/* ==========================================================================
   4. Relative verification time (verify_cost_128k.csv)
   ========================================================================== */
function initVerifyExplorer() {
  const svg = document.getElementById("verify-svg");
  const insightEl = document.getElementById("verify-insight");
  if (!svg) return;

  let modelKey = "glm";
  let kvMode = "both";

  function render() {
    const m = VERIFY_COST_128K[modelKey];
    insightEl.innerHTML = `<strong>${m.label} (${m.arch})</strong> · ${m.insight}`;

    const W = 620, H = 278;
    const pad = { l: 54, r: 24, t: 38, b: 42 };
    const cw = W - pad.l - pad.r;
    const ch = H - pad.t - pad.b;

    const allPts = [
      ...(kvMode !== "fp8" ? m.bf16.points : []),
      ...(kvMode !== "bf16" ? m.fp8.points : []),
    ];
    const maxX = Math.max(...allPts.map((p) => p[0]));
    const rawMaxY = Math.max(...allPts.map((p) => p[1]));
    const maxY = rawMaxY < 1.6 ? 1.8 : Math.ceil(rawMaxY * 1.12);
    const minY = 0.75;

    const sx = (x) => pad.l + ((x - 1) / (maxX - 1)) * cw;
    const sy = (y) => pad.t + ch - ((y - minY) / (maxY - minY)) * ch;

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const val = minY + ((maxY - minY) * i) / 4;
      const y = sy(val);
      grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="rgba(0,0,0,0.06)" />`;
      grid += `<text x="${pad.l - 10}" y="${y + 4}" text-anchor="end" fill="#6e6e73" font-size="11" font-family="JetBrains Mono, monospace">${val.toFixed(1)}×</text>`;
    }

    const xMarks = maxX > 10 ? [1, 3, 5, 7, 9, 13, 17] : [1, 2, 3, 4, 5, 6, 7, 8, 9];
    xMarks.forEach((xm) => {
      const x = sx(xm);
      grid += `<text x="${x}" y="${H - 16}" text-anchor="middle" fill="#6e6e73" font-size="11" font-family="JetBrains Mono, monospace">n=${xm}</text>`;
    });

    function buildSeries(pts, color, areaColor, label) {
      const d = pts.map(([x, y], i) => `${i === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(" ");
      const last = pts[pts.length - 1];
      const areaD = `${d} L${sx(last[0]).toFixed(1)},${pad.t + ch} L${sx(pts[0][0]).toFixed(1)},${pad.t + ch} Z`;
      const dots = pts
        .map(
          ([x, y]) =>
            `<circle cx="${sx(x).toFixed(1)}" cy="${sy(y).toFixed(1)}" r="4.2" fill="${color}" stroke="#ffffff" stroke-width="1.8">
              <title>${label} · n=${x} · ${y.toFixed(2)}× single-row attention time</title>
            </circle>`
        )
        .join("");
      return `
        <path d="${areaD}" fill="${areaColor}" />
        <path d="${d}" fill="none" stroke="${color}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" />
        ${dots}
      `;
    }

    let curves = "";
    const legendItems = [];
    if (kvMode !== "fp8") {
      const lastB = m.bf16.points[m.bf16.points.length - 1][1];
      curves += buildSeries(m.bf16.points, "#64748b", "rgba(100,116,139,0.08)", `BF16 (B=${m.bf16.batch})`);
      legendItems.push({ color: "#64748b", text: `BF16 (B=${m.bf16.batch}) · final ${lastB.toFixed(2)}×` });
    }
    if (kvMode !== "bf16") {
      const fp8Color = modelKey === "glm" ? "#e11d48" : "#0071e3";
      const fp8Area = modelKey === "glm" ? "rgba(225,29,72,0.11)" : "rgba(0,113,227,0.11)";
      const lastF = m.fp8.points[m.fp8.points.length - 1][1];
      curves += buildSeries(m.fp8.points, fp8Color, fp8Area, `FP8 (B=${m.fp8.batch})`);
      legendItems.push({ color: fp8Color, text: `FP8 (B=${m.fp8.batch}) · final ${lastF.toFixed(2)}×` });
    }

    // Place the legend above the curves.
    let legendSvg = "";
    let lx = pad.l;
    legendItems.forEach((it) => {
      legendSvg += `<rect x="${lx}" y="11" width="10" height="10" rx="3" fill="${it.color}" />`;
      legendSvg += `<text x="${lx + 15}" y="20" fill="${it.color}" font-size="11" font-weight="600" font-family="JetBrains Mono, monospace">${it.text}</text>`;
      lx += it.text.length * 6.9 + 30;
    });
    legendSvg += `<line x1="${W - pad.r - 122}" y1="16" x2="${W - pad.r - 102}" y2="16" stroke="#059669" stroke-width="1.6" stroke-dasharray="4 3" />`;
    legendSvg += `<text x="${W - pad.r}" y="20" text-anchor="end" fill="#059669" font-size="10.5" font-weight="600" font-family="JetBrains Mono, monospace">1.0× baseline</text>`;

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = `
      ${legendSvg}
      ${grid}
      <line x1="${pad.l}" y1="${sy(1.0)}" x2="${W - pad.r}" y2="${sy(1.0)}" stroke="rgba(5,150,105,0.45)" stroke-dasharray="4 4" />
      ${curves}
      <text x="${W / 2}" y="${H - 2}" text-anchor="middle" fill="#86868b" font-size="10.5" font-family="Inter, sans-serif">Query rows n = draft length + 1</text>
    `;
  }

  document.querySelectorAll("#verify-model-tabs button").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#verify-model-tabs button").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      modelKey = b.dataset.model;
      render();
    });
  });

  document.querySelectorAll("#verify-kv-tabs button").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#verify-kv-tabs button").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      kvMode = b.dataset.kv;
      render();
    });
  });

  render();
}

/* ==========================================================================
   5. KV cache capacity (e3b_summary.json)
   ========================================================================== */
function initVramMatrix() {
  const listEl = document.getElementById("vram-list");
  const insightEl = document.getElementById("vram-insight");
  if (!listEl) return;

  let prec = "fp8";

  function render() {
    listEl.innerHTML = FP8_MEMORY.map((m) => {
      const activeCount = prec === "fp8" ? m.fp8Batch : m.bf16Batch;
      const maxSlots = 20;
      const gb = prec === "fp8" ? m.fp8SeqGB : m.bf16SeqGB;
      const slots = Array.from({ length: maxSlots }, (_, i) => {
        const cls = i < activeCount ? (prec === "fp8" ? "slot filled-fp8" : "slot filled-bf16") : "slot";
        return `<span class="${cls}"></span>`;
      }).join("");

      return `
        <div>
          <div class="vram-row-head">
            <span><strong>${m.label}</strong> <span style="color:var(--ink-faint);font-size:.76rem;">${m.arch}</span></span>
            <span class="mono" style="color:${prec === "fp8" ? "#0071e3" : "#6e6e73"};font-weight:600;">${activeCount} × ${gb} GB/128k ${prec === "fp8" ? `(${m.ratio})` : ""}</span>
          </div>
          <div class="slot-grid">${slots}</div>
        </div>
      `;
    }).join("");

    insightEl.innerHTML =
      prec === "fp8"
        ? `With <strong>FP8</strong>, more 128k sequences fit on each GPU (GLM <strong>9→19</strong>, Qwen3-14B <strong>4→9</strong>, Qwen3.8-27B <strong>6→11</strong>).`
        : `With <strong>BF16</strong>, each 128k sequence occupies 7.1–21.5 GB. A single H200 holds 4–9 sequences, depending on the model.`;
  }

  document.querySelectorAll("#vram-precision-toggle button").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#vram-precision-toggle button").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      prec = b.dataset.prec;
      render();
    });
  });

  render();
}

/* ==========================================================================
   6. Decode latency budget (pd_delta_128k.csv)
   ========================================================================== */
function initPdSimulator() {
  const svg = document.getElementById("pd-svg");
  const segWrap = document.getElementById("delta-segmented");
  const thumb = document.getElementById("delta-thumb");
  const readout = document.getElementById("delta-readout");
  const metricsRow = document.getElementById("pd-metrics-row");
  const noteEl = document.getElementById("pd-note");
  if (!svg || !segWrap) return;

  const segBtns = [...segWrap.querySelectorAll("button")];
  let modelKey = "q14";
  let idx = 3;

  function setIdx(newIdx) {
    idx = newIdx;
    segBtns.forEach((b, i) => b.classList.toggle("active", i === idx));
    if (thumb) thumb.style.transform = `translateX(${idx * 100}%)`;
    render();
  }

  function render() {
    const m = PD_DELTA_128K[modelKey];
    const cur = m.sweep[idx];
    readout.textContent = cur.label;
    noteEl.innerHTML = `<strong>${m.label} · ${cur.label}</strong> · ${cur.note}.`;

    const vsVllmPp = (m.vllmPlusPlus.makespan / cur.makespan).toFixed(2);
    metricsRow.innerHTML = `
      <div class="mini-stat"><div class="k">Makespan</div><div class="v mono">${cur.makespan.toFixed(1)}s <span style="font-size:.74rem;color:#059669;">(${vsVllmPp}× vs vLLM++)</span></div></div>
      <div class="mini-stat"><div class="k">Decode latency</div><div class="v mono">${cur.dl.toFixed(1)} <span style="font-size:.74rem;color:var(--ink-faint);">ms/tok</span></div></div>
      <div class="mini-stat"><div class="k">Local prefill</div><div class="v mono" style="color:#0071e3;">~${cur.localPct}%</div></div>
    `;

    const W = 620, H = 258;
    const pad = { l: 60, r: 30, t: 38, b: 44 };
    const cw = W - pad.l - pad.r;
    const ch = H - pad.t - pad.b;

    const dls = [...m.sweep.map((p) => p.dl), m.stdPd.dl, m.vllmPlusPlus.dl];
    const mss = [...m.sweep.map((p) => p.makespan), m.stdPd.makespan, m.vllmPlusPlus.makespan];

    const minX = Math.max(0, Math.min(...dls) * 0.72);
    const maxX = Math.max(...dls) * 1.14;
    const minY = Math.min(...mss) * 0.80;
    const maxY = Math.max(...mss) * 1.10;

    const sx = (x) => pad.l + ((x - minX) / (maxX - minX)) * cw;
    const sy = (y) => pad.t + ch - ((y - minY) / (maxY - minY)) * ch;

    let grid = "";
    for (let i = 0; i <= 3; i++) {
      const yv = minY + ((maxY - minY) * i) / 3;
      const y = sy(yv);
      grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="rgba(0,0,0,0.06)" />`;
      grid += `<text x="${pad.l - 10}" y="${y + 4}" text-anchor="end" fill="#6e6e73" font-size="10.5" font-family="JetBrains Mono, monospace">${Math.round(yv)}s</text>`;
    }
    for (let i = 0; i <= 4; i++) {
      const xv = minX + ((maxX - minX) * i) / 4;
      const x = sx(xv);
      grid += `<text x="${x}" y="${H - 22}" text-anchor="middle" fill="#86868b" font-size="10" font-family="JetBrains Mono, monospace">${Math.round(xv)}ms</text>`;
    }

    const pathD = m.sweep.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.dl).toFixed(1)},${sy(p.makespan).toFixed(1)}`).join(" ");

    const pts = m.sweep
      .map((p, i) => {
        const isSel = i === idx;
        const cx = sx(p.dl);
        const cy = sy(p.makespan);
        return `
          <g class="pd-point-hit" data-pd-idx="${i}">
            <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="15" fill="transparent" />
            ${isSel ? `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="13" fill="rgba(0,113,227,0.16)" />` : ""}
            <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isSel ? 6.5 : 4.5}" fill="${isSel ? "#0071e3" : "#4f46e5"}" stroke="#ffffff" stroke-width="1.8">
              <title>${p.label} · ${p.makespan}s makespan, ${p.dl} ms/tok</title>
            </circle>
          </g>
        `;
      })
      .join("");

    const selX = sx(cur.dl);
    const selY = sy(cur.makespan);
    const pillTxt = `${cur.delta === 1000 ? "δ=∞" : `δ=${cur.delta}`} · ${Math.round(cur.makespan)}s, ${cur.dl}ms`;
    const pillW = pillTxt.length * 6.4 + 16;
    const pillX = Math.min(W - pad.r - pillW, Math.max(pad.l + 4, selX - pillW / 2));
    const pillY = selY - 32 < pad.t ? selY + 14 : selY - 32;
    const activeCallout = `
      <rect x="${pillX.toFixed(1)}" y="${pillY.toFixed(1)}" width="${pillW.toFixed(1)}" height="22" rx="11" fill="#1d1d1f" style="pointer-events:none;" />
      <text x="${(pillX + pillW / 2).toFixed(1)}" y="${(pillY + 14.5).toFixed(1)}" text-anchor="middle" fill="#ffffff" font-size="10.5" font-weight="600" font-family="JetBrains Mono, monospace" style="pointer-events:none;">${pillTxt}</text>
    `;

    const vpx = sx(m.vllmPlusPlus.dl);
    const vpy = sy(m.vllmPlusPlus.makespan);
    const spx = sx(m.stdPd.dl);
    const spy = sy(m.stdPd.makespan);

    const topLegend = `
      <rect x="${pad.l}" y="11" width="9" height="9" rx="2" fill="#e11d48" />
      <text x="${pad.l + 14}" y="19" fill="#be123c" font-size="10.5" font-weight="600" font-family="JetBrains Mono, monospace">vLLM++ (${m.vllmPlusPlus.split}, ${Math.round(m.vllmPlusPlus.makespan)}s)</text>
      <polygon points="${pad.l + 195},11 ${pad.l + 200},20 ${pad.l + 190},20" fill="#64748b" />
      <text x="${pad.l + 206}" y="19" fill="#64748b" font-size="10.5" font-weight="600" font-family="JetBrains Mono, monospace">Standard P/D (${Math.round(m.stdPd.makespan)}s)</text>
      <text x="${W - pad.r}" y="19" text-anchor="end" fill="#059669" font-size="10.5" font-weight="600" font-family="JetBrains Mono, monospace">↙ Lower is better</text>
    `;

    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = `
      ${topLegend}
      ${grid}
      <path d="${pathD}" fill="none" stroke="url(#pdGrad)" stroke-width="2.6" />
      <defs>
        <linearGradient id="pdGrad" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="#059669" />
          <stop offset="55%" stop-color="#0071e3" />
          <stop offset="100%" stop-color="#4f46e5" />
        </linearGradient>
      </defs>
      <rect x="${(vpx - 5).toFixed(1)}" y="${(vpy - 5).toFixed(1)}" width="10" height="10" rx="2" fill="#e11d48" stroke="#ffffff" stroke-width="1.4"><title>vLLM++ (${m.vllmPlusPlus.split}) · ${m.vllmPlusPlus.makespan}s, ${m.vllmPlusPlus.dl} ms/tok</title></rect>
      <polygon points="${spx.toFixed(1)},${(spy - 6).toFixed(1)} ${(spx + 6).toFixed(1)},${(spy + 5).toFixed(1)} ${(spx - 6).toFixed(1)},${(spy + 5).toFixed(1)}" fill="#64748b" stroke="#ffffff" stroke-width="1.2"><title>Standard P/D · ${m.stdPd.makespan}s, ${m.stdPd.dl} ms/tok</title></polygon>
      ${pts}
      ${activeCallout}
      <text x="${W / 2}" y="${H - 4}" text-anchor="middle" fill="#86868b" font-size="10.5" font-family="Inter, sans-serif">Mean decode latency (ms/token) · 2P2D on 4×H200</text>
    `;

    svg.querySelectorAll(".pd-point-hit").forEach((g) => {
      g.addEventListener("click", () => setIdx(parseInt(g.dataset.pdIdx, 10)));
    });
  }

  segBtns.forEach((b) => {
    b.addEventListener("click", () => setIdx(parseInt(b.dataset.idx, 10)));
  });

  document.querySelectorAll("#pd-model-tabs button").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#pd-model-tabs button").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      modelKey = b.dataset.model;
      render();
    });
  });

  setIdx(3);
}

/* ==========================================================================
   7. GPU busy time by stage
   ========================================================================== */
function initStageAttribution() {
  const el = document.getElementById("attr-list");
  if (!el) return;

  el.innerHTML = STAGE_ATTRIBUTION_128K.map((row) => {
    const vTot = row.vllm.actor + row.vllm.feedback + row.vllm.refine;
    const tTot = row.tr.actor + row.tr.feedback + row.tr.refine;
    const maxTot = vTot;

    const vGen = (row.vllm.actor / maxTot) * 100;
    const vFb = (row.vllm.feedback / maxTot) * 100;
    const vRef = (row.vllm.refine / maxTot) * 100;

    const tGen = (row.tr.actor / maxTot) * 100;
    const tFb = (row.tr.feedback / maxTot) * 100;
    const tRef = (row.tr.refine / maxTot) * 100;

    return `
      <div>
        <div class="attr-model-head">
          <strong>${row.model}</strong>
          <span class="attr-badge mono">+${Math.round(row.vllm.ratio * 100)}% → +${Math.round(row.tr.ratio * 100)}%</span>
        </div>
        <div class="stacked-bar-row">
          <span class="stacked-bar-lbl mono">vLLM</span>
          <div class="stacked-track">
            <div class="seg-gen" style="width:${vGen.toFixed(1)}%" title="Generation · ${row.vllm.actor}s"></div>
            <div class="seg-fb-bad" style="width:${vFb.toFixed(1)}%" title="Feedback · ${row.vllm.feedback}s"></div>
            <div class="seg-ref-bad" style="width:${vRef.toFixed(1)}%" title="Refinement · ${row.vllm.refine}s"></div>
          </div>
          <span class="stacked-val mono">${Math.round(vTot)}s</span>
        </div>
        <div class="stacked-bar-row">
          <span class="stacked-bar-lbl mono" style="color:#0071e3;font-weight:600;">TR</span>
          <div class="stacked-track">
            <div class="seg-gen" style="width:${tGen.toFixed(1)}%" title="Generation · ${row.tr.actor}s"></div>
            <div class="seg-fb-tr" style="width:${tFb.toFixed(1)}%" title="Feedback · ${row.tr.feedback}s"></div>
            <div class="seg-ref-tr" style="width:${tRef.toFixed(1)}%" title="Refinement · ${row.tr.refine}s"></div>
          </div>
          <span class="stacked-val mono" style="color:#1d1d1f;font-weight:600;">${Math.round(tTot)}s</span>
        </div>
      </div>
    `;
  }).join("");
}

/* ==========================================================================
   8. Benchmark comparisons and task scores
   ========================================================================== */
const BENCH_VISUAL = {
  colocated: {
    metaphorTitle: "Batches per dollar · Qwen3-14B at 32k",
    metaphorSub: "vLLM = 1× · Costs below cover 32k and 128k",
    lanes: [
      { name: "vLLM", mult: 1.0, cls: "", label: "1.00×" },
      { name: "vLLM++", mult: 1.67, cls: "pp", label: "1.67×" },
      { name: "TurboReflect", mult: 3.11, cls: "tr", label: "3.11×" },
    ],
    cards: [
      {
        name: "Qwen3-14B",
        arch: "Dense · GQA (FA3) · 4×H200",
        peak: "3.11×",
        peakSub: "lower cost vs vLLM",
        splits: [
          { ctx: "32k", gain: "3.11× vs vLLM", cost: "$0.273 → <strong>$0.0878</strong>" },
          { ctx: "128k", gain: "2.99× vs vLLM", cost: "$0.418 → <strong>$0.140</strong>" },
        ],
      },
      {
        name: "Kimi-K2.6 (1T)",
        arch: "1T MoE · MLA · 4×B200 TP4",
        peak: "2.58×",
        peakSub: "lower cost vs vLLM",
        splits: [
          { ctx: "128k", gain: "2.58× vs vLLM", cost: "$2.026 → <strong>$0.785</strong>" },
          { ctx: "32k", gain: "1.73× vs vLLM", cost: "$1.624 → <strong>$0.938</strong>" },
        ],
      },
      {
        name: "Qwen3.8-27B",
        arch: "Hybrid · GQA + GDN · 4×H200",
        peak: "2.17×",
        peakSub: "lower cost vs vLLM",
        splits: [
          { ctx: "128k", gain: "2.17× vs vLLM", cost: "$0.357 → <strong>$0.165</strong>" },
          { ctx: "32k", gain: "1.84× vs vLLM", cost: "$0.323 → <strong>$0.175</strong>" },
        ],
      },
      {
        name: "GLM-4.7-Flash",
        arch: "MoE · MLA · 4×H200",
        peak: "1.79×",
        peakSub: "lower cost vs vLLM",
        splits: [
          { ctx: "128k", gain: "1.88× vs vLLM++", cost: "$0.373 → <strong>$0.208</strong>" },
          { ctx: "32k", gain: "1.50× vs vLLM++", cost: "$0.229 → <strong>$0.173</strong>" },
        ],
      },
    ],
  },
  disaggregated: {
    metaphorTitle: "Batches per dollar · Qwen3-14B, 128k, 4×H200 (2P2D, δ=1)",
    metaphorSub: "Across models · 2.11–2.73× lower cost vs vLLM++ · 2.0–3.8× faster E2E vs vLLM",
    lanes: [
      { name: "vLLM++ (3P1D)", mult: 1.0, cls: "pp", label: "1.00×" },
      { name: "vLLM (coloc.)", mult: 1.01, cls: "", label: "1.01×" },
      { name: "TurboReflect", mult: 2.73, cls: "tr", label: "2.73×" },
    ],
    cards: [
      {
        name: "Qwen3-14B (2P2D)",
        arch: "4×H200 · Decode 99 → 23.7 ms/tok",
        peak: "2.73×",
        peakSub: "lower cost vs vLLM++",
        splits: [
          { ctx: "128k", gain: "E2E 929s → 245s", cost: "$0.420 → <strong>$0.154</strong>" },
          { ctx: "32k", gain: "E2E 580s → 159s", cost: "$0.213 → <strong>$0.101</strong>" },
        ],
      },
      {
        name: "Qwen3.8-27B (2P2D)",
        arch: "4×H200 · Decode 137 → 26.5 ms/tok",
        peak: "2.21×",
        peakSub: "lower cost vs vLLM++",
        splits: [
          { ctx: "128k", gain: "E2E 1014s → 375s", cost: "$0.448 → <strong>$0.203</strong>" },
          { ctx: "32k", gain: "E2E 476s → 211s", cost: "$0.309 → <strong>$0.213</strong>" },
        ],
      },
      {
        name: "GLM-4.7-Flash (2P2D)",
        arch: "4×H200 · P/D p99 2,629 → 454 ms",
        peak: "2.23×",
        peakSub: "lower cost vs vLLM++",
        splits: [
          { ctx: "128k", gain: "E2E 1756s → 859s", cost: "$0.516 → <strong>$0.244</strong>" },
          { ctx: "32k", gain: "E2E 1024s → 658s", cost: "$0.400 → <strong>$0.179</strong>" },
        ],
      },
      {
        name: "Cost by P/D split",
        arch: "1P3D, 2P2D, 3P1D",
        peak: "1.08×",
        peakSub: "smallest spread vs up to 2.9× for baselines",
        splits: [
          { ctx: "Later stages", gain: "85–97% local", cost: "Prefill on the home GPU" },
          { ctx: "δ = 0.1", gain: "≤0.5 ms gap", cost: "Qwen · <strong>2×</strong> lower cost vs vLLM++" },
        ],
      },
    ],
  },
  multiround: {
    metaphorTitle: "Batches per dollar · Qwen3-14B, 128k, 3 rounds × 3 stages",
    metaphorSub: "Added cost per round across models · 8–39% with TurboReflect and 68–69% with vLLM",
    lanes: [
      { name: "vLLM", mult: 1.0, cls: "", label: "1.00×" },
      { name: "vLLM++", mult: 1.50, cls: "pp", label: "1.50×" },
      { name: "TurboReflect", mult: 6.06, cls: "tr", label: "6.06×" },
    ],
    cards: [
      {
        name: "Qwen3-14B · 3 rounds",
        arch: "4×H200 · 128k context",
        peak: "6.06×",
        peakSub: "lower cost vs vLLM",
        splits: [
          { ctx: "3 stages, 3R", gain: "6.06× vs vLLM", cost: "$0.418 → <strong>$0.0690</strong>" },
          { ctx: "2 stages, 3R", gain: "4.26× vs vLLM", cost: "$0.494 → <strong>$0.116</strong>" },
        ],
      },
      {
        name: "Qwen3.8-27B · 3 rounds",
        arch: "4×H200 · Hybrid GDN · 128k",
        peak: "4.04×",
        peakSub: "lower cost vs vLLM",
        splits: [
          { ctx: "3 stages, 3R", gain: "4.04× vs vLLM", cost: "$0.358 → <strong>$0.0887</strong>" },
          { ctx: "2 stages, 3R", gain: "2.79× vs vLLM", cost: "$0.424 → <strong>$0.152</strong>" },
        ],
      },
      {
        name: "GLM-4.7-Flash · 3 rounds",
        arch: "4×H200 · MoE MLA · 128k",
        peak: "2.40×",
        peakSub: "lower cost vs vLLM",
        splits: [
          { ctx: "3 stages, 3R", gain: "2.40× vs vLLM", cost: "$0.375 → <strong>$0.156</strong>" },
          { ctx: "2 stages, 3R", gain: "1.68× vs vLLM", cost: "$0.463 → <strong>$0.276</strong>" },
        ],
      },
      {
        name: "Cost per extra round",
        arch: "Relative to one round",
        peak: "8–39%",
        peakSub: "vs 68–69% with vLLM",
        splits: [
          { ctx: "KV cache", gain: "Retained", cost: "Reused across rounds" },
          { ctx: "2 stages, 1R", gain: "1.41–2.27×", cost: "Lower cost vs vLLM" },
        ],
      },
    ],
  },
  video: {
    metaphorTitle: "Batches per dollar · Qwen3.8-27B, up to 240k vision tokens",
    metaphorSub: "799 clips (8.0 h) · Prefix reuse rises from 0% to 99% on one H200",
    lanes: [
      { name: "vLLM", mult: 1.0, cls: "", label: "1.00×" },
      { name: "vLLM++", mult: 1.10, cls: "pp", label: "1.10×" },
      { name: "TurboReflect", mult: 2.39, cls: "tr", label: "2.39×" },
    ],
    cards: [
      {
        name: "Qwen3.8-27B · Colocated",
        arch: "1×H200 · 24 video-editing tasks",
        peak: "2.39×",
        peakSub: "lower cost vs vLLM",
        splits: [
          { ctx: "Prefix reuse", gain: "0% → 99%", cost: "$0.480 → <strong>$0.201</strong>" },
          { ctx: "Mean E2E", gain: "2.69× faster", cost: "1,096s → <strong>407s</strong>" },
        ],
      },
      {
        name: "Qwen3.8-27B · P/D 2P2D",
        arch: "4×H200 · 48 video-editing tasks",
        peak: "2.23×",
        peakSub: "lower cost vs vLLM++",
        splits: [
          { ctx: "Prefix reuse", gain: "28% → 98%", cost: "$0.775 → <strong>$0.348</strong>" },
          { ctx: "Mean E2E", gain: "3.08× faster", cost: "688s → <strong>223s</strong>" },
        ],
      },
      {
        name: "Kimi-K2.6 (1T) · Video",
        arch: "4×B200 TP4 · 12 video-editing tasks",
        peak: "1.50×",
        peakSub: "lower cost vs vLLM",
        splits: [
          { ctx: "Prefix reuse", gain: "0% → 88%", cost: "$3.910 → <strong>$2.605</strong>" },
          { ctx: "Mean E2E", gain: "1.65× faster", cost: "390s → <strong>237s</strong>" },
        ],
      },
      {
        name: "Video workload",
        arch: "76 storyline and 41 talking-head tasks",
        peak: "240k",
        peakSub: "vision tokens per task (max.)",
        splits: [
          { ctx: "Mean score", gain: "50.1 → 50.9", cost: "Text + video · BF16 → FP8" },
          { ctx: "Retraining", gain: "None", cost: "One engine for text and video" },
        ],
      },
    ],
  },
};

function initBenchmarks() {
  const titleEl = document.getElementById("bench-title");
  const subEl = document.getElementById("bench-subtitle");
  const tpEl = document.getElementById("throughput-stage");
  const cardsEl = document.getElementById("bench-cards");
  const rawEl = document.getElementById("bench-raw-table");
  if (!cardsEl || !tpEl) return;

  function renderBlocks(mult, cls) {
    const full = Math.floor(mult * 2); // 1.0x = 2 blocks, 3.11x = 6 blocks, 6.06x = 12 blocks
    const rem = mult * 2 - full;
    let html = "";
    for (let i = 0; i < full; i++) {
      html += `<span class="tp-unit ${cls}" style="animation-delay:${i * 35}ms"></span>`;
    }
    if (rem > 0.15) {
      const w = Math.max(10, Math.round(34 * rem));
      html += `<span class="tp-unit ${cls} partial" style="width:${w}px;animation-delay:${full * 35}ms"></span>`;
    }
    return html;
  }

  function render(key) {
    const b = BENCHMARKS[key];
    const v = BENCH_VISUAL[key];
    titleEl.textContent = b.title;
    subEl.textContent = b.subtitle;

    // 1. Relative batches per dollar
    tpEl.innerHTML = `
      <div class="tp-header">
        <span class="tp-title">${v.metaphorTitle}</span>
        <span class="tp-sub mono">${v.metaphorSub}</span>
      </div>
      <div class="tp-lanes">
        ${v.lanes
          .map(
            (ln) => `
          <div class="tp-lane">
            <span class="tp-name mono ${ln.cls}">${ln.name}</span>
            <div class="tp-blocks">${renderBlocks(ln.mult, ln.cls)}</div>
            <span class="tp-mult mono ${ln.cls}">${ln.label}</span>
          </div>`
          )
          .join("")}
      </div>
    `;

    // 2. Per-model results
    cardsEl.innerHTML = v.cards
      .map(
        (c) => `
      <div class="model-card">
        <div class="mc-head">
          <div>
            <div class="mc-name">${c.name}</div>
            <div class="mc-arch mono">${c.arch}</div>
          </div>
          <div style="text-align:right;">
            <div class="mc-hero-num mono">${c.peak}</div>
            <div class="mc-hero-lbl">${c.peakSub}</div>
          </div>
        </div>
        <div class="mc-splits">
          ${c.splits
            .map(
              (s) => `
            <div class="mc-chip">
              <div class="mc-chip-top">
                <span class="mc-chip-ctx mono">${s.ctx}</span>
                <span class="mc-chip-gain mono">${s.gain}</span>
              </div>
              <div class="mc-chip-cost mono">${s.cost}</div>
            </div>`
            )
            .join("")}
        </div>
      </div>`
      )
      .join("");

    // 3. Blended costs
    rawEl.innerHTML = `
      <table class="precision-table">
        <thead>
          <tr><th>Setting</th><th>vLLM</th><th>vLLM++</th><th>TurboReflect</th><th>Cost reduction</th></tr>
        </thead>
        <tbody>
          ${b.rows
            .map(
              (r) => `
            <tr>
              <td class="strong">${r.model} <span style="color:var(--ink-faint);font-weight:400;">(${r.hw})</span></td>
              <td class="mono">${r.vllm != null ? `$${r.vllm.toFixed(3)}` : "—"}</td>
              <td class="mono">$${r.vllmpp.toFixed(3)}</td>
              <td class="mono" style="color:var(--blue-deep);font-weight:700;">$${r.tr.toFixed(r.tr < 0.1 ? 4 : 3)}</td>
              <td class="mono" style="color:var(--emerald);font-weight:600;">${r.vsVllm ? `${r.vsVllm} vs vLLM · ` : ""}${r.vsPp} vs vLLM++</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;
  }

  document.querySelectorAll("#bench-tabs button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#bench-tabs button").forEach((x) => x.classList.remove("active"));
      btn.classList.add("active");
      render(btn.dataset.bench);
    });
  });

  render("colocated");
}

function initQualityTable() {
  const parityEl = document.getElementById("parity-grid");
  if (parityEl) {
    const groups = [
      {
        title: "RULER (200 items, 32k)",
        badge: "Refined scores",
        items: [
          { name: "GLM-4.7-Flash", bf16: 86.0, fp8: 88.0 },
          { name: "Qwen3-14B", bf16: 90.1, fp8: 89.1 },
          { name: "Qwen3.8-27B", bf16: 99.9, fp8: 99.5 },
        ],
      },
      {
        title: "LongBench-v2 (503 items)",
        badge: "Refined scores",
        items: [
          { name: "GLM-4.7-Flash", bf16: 28.8, fp8: 33.6 },
          { name: "Qwen3-14B", bf16: 32.8, fp8: 33.8 },
          { name: "Qwen3.8-27B", bf16: 50.3, fp8: 46.1 },
        ],
      },
      {
        title: "LongBench-Internal (Text + Video)",
        badge: "Mean · p = 0.63",
        items: [
          { name: "Qwen3.8 text (200)", bf16: 37.5, fp8: 43.5 },
          { name: "Qwen3.8 video (48)", bf16: 62.7, fp8: 58.3 },
          { name: "Qwen3.8 mean", bf16: 50.1, fp8: 50.9 },
        ],
      },
    ];

    parityEl.innerHTML = groups
      .map(
        (g) => `
      <div class="parity-card">
        <div class="parity-head">
          <span class="parity-title">${g.title}</span>
          <span class="parity-pill mono">${g.badge}</span>
        </div>
        <div class="parity-items">
          ${g.items
            .map(
              (it) => `
            <div>
              <div class="parity-row-top">
                <span class="mono" style="color:var(--ink-secondary);">${it.name}</span>
                <span class="mono" style="color:var(--ink-muted);">BF16 ${it.bf16} · <strong style="color:var(--blue-deep);">FP8 ${it.fp8}</strong></span>
              </div>
              <div class="parity-track">
                <div class="parity-bar-bf16" style="width:${it.bf16}%"></div>
                <div class="parity-bar-fp8" style="width:${it.fp8}%"></div>
              </div>
            </div>`
            )
            .join("")}
        </div>
      </div>`
      )
      .join("");
  }

  const tbody = document.getElementById("quality-tbody");
  if (!tbody) return;
  tbody.innerHTML = QUALITY_TABLE.map(
    (q) => `
      <tr>
        <td class="strong">${q.bench}</td>
        <td class="mono">${q.model}</td>
        <td class="mono">${q.initBf16} → <strong style="color:var(--ink-primary);">${q.initFp8}</strong></td>
        <td class="mono">${q.finalBf16} → <strong style="color:var(--ink-primary);">${q.finalFp8}</strong></td>
        <td class="mono">${q.p}</td>
      </tr>
    `
  ).join("");
}

window.addEventListener("DOMContentLoaded", () => {
  initChrome();
  initHeroSimulator();
  initScrollytelling();
  initVerifyExplorer();
  initVramMatrix();
  initPdSimulator();
  initStageAttribution();
  initBenchmarks();
  initQualityTable();
});
