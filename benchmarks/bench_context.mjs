#!/usr/bin/env node
/**
 * Context-scaling benchmark for SmallTide (Qwen4-35B-A3B-NVFP4)
 * Tests 1K, 10K, 70K, 100K, 150K input context lengths with 256 output tokens.
 */
import fs from "node:fs";
import http from "node:http";
import path from "node:path";

const BASE = process.env.BENCH_BASE || "http://127.0.0.1:8000";
const MODEL = process.env.BENCH_MODEL || "qwen4-35b-a3b";
const TARGETS = (process.env.BENCH_TARGETS || "1024,10240,71680,102400,153600")
  .split(",")
  .map((s) => parseInt(s.trim(), 10))
  .filter((n) => Number.isFinite(n) && n > 0);
const OSL = parseInt(process.env.BENCH_OSL || "256", 10);
const OUT_FILE = process.env.BENCH_OUT || path.resolve("benchmark_results.json");

const QUESTION =
  "\n\nIgnore the log archive above. Write a clear, continuous technical essay (around 300 words, no bullet points) explaining how Mixture-of-Experts models with hybrid linear and sparse attention achieve high throughput on consumer GPUs.";

const TOPICS = [
  "distributed storage compaction",
  "kernel scheduler latency",
  "PCIe DMA ring buffer arbitration",
  "sparse attention block indexing",
  "quantized matrix multiplication",
  "NVMe queue depth saturation",
  "page table walk amortization",
  "speculative draft verification",
  "cache line eviction telemetry",
  "recurrent state compression",
];

const ACTIONS = [
  "observed steady throughput across",
  "rebalanced shard allocation during",
  "recorded minor tail latency spikes in",
  "completed asynchronous promotion for",
  "validated checksum integrity over",
  "flushed dirty writeback buffers from",
  "adjusted threshold gating parameters on",
  "synchronized device memory pools across",
];

function makeSeededRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function buildParagraphPool(targetTokens, seed) {
  const rng = makeSeededRng(seed);
  // Each paragraph is roughly ~40 tokens; generate plenty of headroom
  const count = Math.ceil((targetTokens / 25) * 1.4) + 32;
  const paragraphs = [];
  for (let i = 0; i < count; i++) {
    const t1 = TOPICS[Math.floor(rng() * TOPICS.length)];
    const t2 = TOPICS[Math.floor(rng() * TOPICS.length)];
    const act = ACTIONS[Math.floor(rng() * ACTIONS.length)];
    const node = `node-${1000 + Math.floor(rng() * 8999)}`;
    const lat = (0.5 + rng() * 48.0).toFixed(2);
    const bw = (12.0 + rng() * 42.0).toFixed(1);
    const hit = (85.0 + rng() * 14.5).toFixed(2);
    paragraphs.push(
      `[Entry #${i + 1} | ${node}] Subsystem ${t1} ${act} ${t2} with median latency ${lat} ms, transfer rate ${bw} GB/s, and residency hit ratio ${hit}%.`
    );
  }
  return paragraphs;
}

async function getJson(urlPath) {
  const res = await fetch(`${BASE}${urlPath}`);
  if (!res.ok) throw new Error(`GET ${urlPath} failed: ${res.status}`);
  return res.json();
}

async function tokenLen(prompt) {
  const res = await fetch(`${BASE}/v1/debug/prompt`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: MODEL,
      messages: [{ role: "user", content: prompt }],
      reasoning_effort: "none",
    }),
  });
  if (!res.ok) {
    throw new Error(`/v1/debug/prompt failed: ${res.status} ${await res.text()}`);
  }
  const data = await res.json();
  return data.prompt_tokens;
}

async function fitPrompt(targetTokens, seed) {
  const pool = buildParagraphPool(targetTokens, seed);
  let k = Math.min(pool.length, Math.max(4, Math.floor(targetTokens / 35)));
  let bestTxt = null;
  let bestN = null;

  for (let iter = 0; iter < 7; iter++) {
    const txt = pool.slice(0, k).join("\n") + QUESTION;
    const n = await tokenLen(txt);
    if (bestN === null || Math.abs(n - targetTokens) < Math.abs(bestN - targetTokens)) {
      bestTxt = txt;
      bestN = n;
    }
    if (Math.abs(n - targetTokens) <= Math.max(32, Math.floor(targetTokens * 0.01))) {
      return { prompt: txt, promptTokens: n };
    }
    const nextK = Math.max(1, Math.min(pool.length, Math.round((k * targetTokens) / Math.max(n, 1))));
    if (nextK === k) break;
    k = nextK;
  }
  return { prompt: bestTxt, promptTokens: bestN };
}

async function runSingle(targetTokens, idx) {
  const label = `${Math.round(targetTokens / 1024)}K`;
  console.log(`\n=== [${label}] Calibrating prompt (~${targetTokens} tokens) ===`);
  const { prompt, promptTokens } = await fitPrompt(targetTokens, 4242 + idx * 101);
  console.log(`[${label}] Calibrated prompt_tokens = ${promptTokens}`);

  let stBefore = null;
  try {
    stBefore = await getJson("/v1/tide/stats");
  } catch {}

  const t0 = performance.now();
  let ttftMs = null;
  let actualPromptTokens = null;
  let cachedTokens = null;
  let completionTokens = null;
  let finishReason = null;
  let engineStats = {};
  let textChunks = 0;
  let generatedText = "";

  const reqBody = JSON.stringify({
    model: MODEL,
    messages: [{ role: "user", content: prompt }],
    max_tokens: OSL,
    temperature: 0.6,
    top_p: 0.95,
    stream: true,
    cache_prompt: false,
    reasoning_effort: "none",
    seed: 12345 + idx,
  });

  const url = new URL(`${BASE}/v1/chat/completions`);
  await new Promise((resolve, reject) => {
    const req = http.request(
      {
        hostname: url.hostname,
        port: url.port || 80,
        path: url.pathname,
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": Buffer.byteLength(reqBody),
        },
        timeout: 0,
      },
      (res) => {
        if (res.statusCode < 200 || res.statusCode >= 300) {
          let errBody = "";
          res.on("data", (d) => (errBody += d));
          res.on("end", () => reject(new Error(`HTTP ${res.statusCode}: ${errBody}`)));
          return;
        }
        let buffer = "";
        res.setEncoding("utf8");
        res.on("data", (chunkStr) => {
          buffer += chunkStr;
          let nl;
          while ((nl = buffer.indexOf("\n")) !== -1) {
            const line = buffer.slice(0, nl).trim();
            buffer = buffer.slice(nl + 1);
            if (!line.startsWith("data:")) continue;
            const chunk = line.slice(5).trim();
            if (chunk === "[DONE]") continue;
            let obj;
            try {
              obj = JSON.parse(chunk);
            } catch {
              continue;
            }
            if (obj.error) {
              reject(new Error(`Server stream error: ${JSON.stringify(obj.error)}`));
              return;
            }
            if (obj.x_engine_stats) engineStats = obj.x_engine_stats;
            if (obj.usage) {
              actualPromptTokens = obj.usage.prompt_tokens ?? actualPromptTokens;
              completionTokens = obj.usage.completion_tokens ?? completionTokens;
              cachedTokens = obj.usage.prompt_tokens_details?.cached_tokens ?? cachedTokens;
            }
            const ch = obj.choices?.[0];
            if (ch) {
              if (ch.finish_reason) finishReason = ch.finish_reason;
              const d = ch.delta || {};
              if (d.content || d.reasoning_content) {
                textChunks++;
                if (d.content) generatedText += d.content;
                if (ttftMs === null) {
                  ttftMs = performance.now() - t0;
                }
              }
            }
          }
        });
        res.on("end", resolve);
        res.on("error", reject);
      }
    );
    req.setTimeout(0);
    req.on("error", reject);
    req.write(reqBody);
    req.end();
  });

  const totalMs = performance.now() - t0;
  let stAfter = null;
  try {
    stAfter = await getJson("/v1/tide/stats");
  } catch {}

  if (!completionTokens) {
    throw new Error("Server returned no usage.completion_tokens");
  }
  if (ttftMs === null) ttftMs = totalMs;

  const ttftS = ttftMs / 1000.0;
  const decodeS = Math.max((totalMs - ttftMs) / 1000.0, 1e-6);
  const decodeTokS = (completionTokens - 1) / decodeS;
  const prefillTokS = (actualPromptTokens || promptTokens) / Math.max(ttftS, 1e-6);

  let tideDelta = {};
  if (stBefore && stAfter) {
    const dWTot = Math.max(0, (stAfter.routed_weight_total || 0) - (stBefore.routed_weight_total || 0));
    const dWSkip = Math.max(0, (stAfter.routed_weight_skipped || 0) - (stBefore.routed_weight_skipped || 0));
    const dRescues = Math.max(0, (stAfter.stage1_sync_rescues || 0) - (stBefore.stage1_sync_rescues || 0));
    const dDisk = Math.max(0, (stAfter.stage2_disk_reads || 0) - (stBefore.stage2_disk_reads || 0));
    tideDelta = {
      vram_hit_rate_pct: stAfter.vram_hit_rate_pct ?? null,
      skipped_weight_pct: dWTot > 0 ? Number(((100 * dWSkip) / dWTot).toFixed(2)) : null,
      rescues_per_tok: Number((dRescues / Math.max(completionTokens, 1)).toFixed(2)),
      disk_reads: dDisk,
    };
  }

  const result = {
    label,
    target_tokens: targetTokens,
    prompt_tokens: actualPromptTokens || promptTokens,
    cached_tokens: cachedTokens || 0,
    completion_tokens: completionTokens,
    finish_reason: finishReason,
    ttft_s: Number(ttftS.toFixed(2)),
    prefill_tok_s: Number(prefillTokS.toFixed(1)),
    decode_tok_s: Number(decodeTokS.toFixed(2)),
    total_s: Number((totalMs / 1000.0).toFixed(2)),
    tide: tideDelta,
    engine_stats: engineStats,
    preview: generatedText.slice(0, 500),
  };

  console.log(
    `[${label}] prompt=${result.prompt_tokens} | TTFT=${result.ttft_s}s (${result.prefill_tok_s} tok/s) | decode=${result.decode_tok_s} tok/s (${result.completion_tokens} tok) | disk_reads=${tideDelta.disk_reads ?? "?"} | skip=${tideDelta.skipped_weight_pct ?? "?"}%`
  );
  console.log(`[${label}] preview: ${generatedText.slice(0, 350).replace(/\s+/g, " ")}`);
  return result;
}

async function main() {
  const health = await getJson("/health");
  const models = await getJson("/v1/models");
  console.log("Server health:", JSON.stringify(health));
  console.log("Served models:", JSON.stringify(models));

  const results = [];
  for (let i = 0; i < TARGETS.length; i++) {
    try {
      const r = await runSingle(TARGETS[i], i);
      results.push(r);
      fs.writeFileSync(OUT_FILE, JSON.stringify({ model: MODEL, results }, null, 2));
    } catch (err) {
      console.error(`[${Math.round(TARGETS[i] / 1024)}K] FAILED:`, err.message);
      results.push({
        label: `${Math.round(TARGETS[i] / 1024)}K`,
        target_tokens: TARGETS[i],
        error: err.message,
      });
      fs.writeFileSync(OUT_FILE, JSON.stringify({ model: MODEL, results }, null, 2));
    }
  }

  console.log("\n=== SUMMARY ===");
  console.table(
    results.map((r) => ({
      Context: r.label,
      PromptTok: r.prompt_tokens ?? "ERR",
      "TTFT (s)": r.ttft_s ?? "-",
      "Prefill (t/s)": r.prefill_tok_s ?? "-",
      "Decode (t/s)": r.decode_tok_s ?? "-",
      OutTok: r.completion_tokens ?? "-",
      "Skip %": r.tide?.skipped_weight_pct ?? "-",
      Error: r.error ?? "",
    }))
  );
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});
