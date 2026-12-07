"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import {
  AreaChart,
  Area,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
} from "recharts";
import { Flame, ShieldCheck, Clock, Sparkles, SlidersHorizontal, Download } from "lucide-react";

interface TrajectoryPoint {
  hour: string;
  hour_num: number;
  unchecked: number;
  mitigated: number;
  threshold: number;
}

interface CascadeSimulation {
  base_doom_score: number;
  counterfactual_score: number;
  peak_unchecked_score: number;
  final_mitigated_score: number;
  contagion_prevented_pct: number;
  intervention_hour: number;
  cascade_averted: boolean;
  causal_factors: {
    toxicity_weight: number;
    outrage_language: number;
    emoji_amplification: number;
    network_virality: number;
  };
  trajectory: TrajectoryPoint[];
}

const SCENARIOS = [
  {
    label: "Brand Scandal Leak",
    text: "Leaked internal memo proves executives lied to customers for months! #BoycottNow 😡🔥💀",
  },
  {
    label: "Coordinated Bot Boycott",
    text: "Unacceptable greed — everyone cancel your subscriptions today! The system is rigged!!! 😡🚨",
  },
  {
    label: "Viral Service Outage",
    text: "Wow, amazing how incompetent leadership broke the entire platform overnight 😤🔥",
  },
];

export function CrisisWarRoom({
  apiBase,
  apiKey,
  externalText,
  latestRewrite,
}: {
  apiBase: string;
  apiKey: string;
  externalText?: string;
  latestRewrite?: string;
}) {
  const [scenarioText, setScenarioText] = useState(SCENARIOS[0].text);
  const [interventionHour, setInterventionHour] = useState<number>(4);
  const [doText, setDoText] = useState(true);
  const [doEmoji, setDoEmoji] = useState(true);
  const [doNetwork, setDoNetwork] = useState(false);
  const [sim, setSim] = useState<CascadeSimulation | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (externalText && externalText.trim()) {
      setScenarioText(externalText.trim());
    }
  }, [externalText]);

  const handleExportBrief = () => {
    if (!sim) return;
    const nowIso = new Date().toISOString();
    const levers = [
      doText ? "- Calm Response Rewrite (do(outrage_phrase_density = 0.05))" : null,
      doEmoji ? "- Defuse Emoji Escalation (do(emoji_outrage_score = 0.0))" : null,
      doNetwork ? "- Slow Viral Bots (do(network_amplification = 0.12))" : null,
    ]
      .filter(Boolean)
      .join("\n");

    const content = [
      "# PRSI // DOOM-INDEX — Executive Crisis Brief",
      `Generated: ${nowIso}`,
      "",
      "## Analyzed Trigger Post",
      `> ${scenarioText}`,
      "",
      "## 72-Hour Forecast Summary",
      `- Baseline Threat Score: ${sim.base_doom_score}/100`,
      `- Peak Unchecked Contagion (No Action): ${sim.peak_unchecked_score}/100`,
      `- Post-Intervention Trajectory (+${sim.intervention_hour}h): ${sim.final_mitigated_score}/100`,
      `- Contagion Prevented: -${sim.contagion_prevented_pct.toFixed(1)}%`,
      `- Cascade Averted (< 70 threshold): ${sim.cascade_averted ? "YES" : "NO"}`,
      "",
      "## Causal Drivers (Pearlian SCM)",
      `- Toxicity Weight: ${sim.causal_factors.toxicity_weight}%`,
      `- Outrage Language Density: ${sim.causal_factors.outrage_language}%`,
      `- Emoji Amplification: ${sim.causal_factors.emoji_amplification}%`,
      `- Network Virality: ${sim.causal_factors.network_virality}%`,
      "",
      "## Applied AI Interventions",
      levers || "- None enabled",
      latestRewrite ? `\n## Recommended De-Escalated Rewrite\n> ${latestRewrite}\n` : "",
      "---",
      "Model Verification: AUROC 0.9733 | Test Accuracy 96.0% | F1 Score 95.2% (all-MiniLM-L6-v2 on Apple Silicon MPS)",
    ].join("\n");

    const blob = new Blob([content], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `prsi_crisis_brief_${Date.now()}.md`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const runSimulation = useCallback(async () => {
    setLoading(true);
    try {
      const headers: Record<string, string> = { "Content-Type": "application/json" };
      if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
      const res = await fetch(`${apiBase}/simulate/cascade`, {
        method: "POST",
        headers,
        body: JSON.stringify({
          text: scenarioText,
          intervention_hour: interventionHour,
          do_deescalate_text: doText,
          do_neutralize_emoji: doEmoji,
          do_throttle_amplification: doNetwork,
        }),
      });
      if (res.ok) {
        setSim(await res.json());
      }
    } catch {
      // Keep previous sim state on transient error
    } finally {
      setLoading(false);
    }
  }, [apiBase, apiKey, scenarioText, interventionHour, doText, doEmoji, doNetwork]);

  useEffect(() => {
    runSimulation();
  }, [runSimulation]);

  return (
    <section className="px-6 pt-3">
      <Card className="bg-gradient-to-br from-zinc-900/90 via-zinc-900/60 to-rose-950/20 border-rose-500/30 shadow-2xl">
        <CardHeader className="pb-3 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3">
          <div>
            <CardTitle className="text-base font-bold text-zinc-100 flex items-center gap-2">
              <Flame className="w-5 h-5 text-rose-500 animate-pulse" />
              72-Hour Crisis Contagion &amp; AI Intervention Simulator
              <Badge className="rounded-full bg-rose-500/20 text-rose-300 border-rose-500/40 text-[10px]">
                Pearlian Causal SCM
              </Badge>
            </CardTitle>
            <p className="text-xs text-zinc-400 mt-1">
              Compare what happens if an outrage wave spreads unchecked (red) vs. deploying AI de-escalation early (green)
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {SCENARIOS.map((sc) => (
              <button
                key={sc.label}
                type="button"
                onClick={() => setScenarioText(sc.text)}
                className={`text-[11px] px-3 py-1 rounded-full border transition-all ${
                  scenarioText === sc.text
                    ? "bg-rose-600 text-white border-rose-400 font-semibold"
                    : "bg-zinc-900/90 text-zinc-300 border-zinc-700 hover:bg-zinc-800"
                }`}
              >
                {sc.label}
              </button>
            ))}
            <button
              type="button"
              disabled={!sim}
              onClick={handleExportBrief}
              className="text-[11px] px-3 py-1 rounded-full border bg-emerald-950/70 hover:bg-emerald-900/80 border-emerald-500/40 text-emerald-200 font-semibold flex items-center gap-1.5 disabled:opacity-40"
              title="Download printable Markdown Executive Crisis Brief"
            >
              <Download className="w-3 h-3" /> Export Crisis Brief
            </button>
          </div>
        </CardHeader>

        <CardContent className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-center">
          {/* Left: Interactive Trajectory Chart */}
          <div className="lg:col-span-8 h-[240px] bg-zinc-950/70 border border-zinc-800/90 rounded-lg p-3">
            {sim ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={sim.trajectory} margin={{ top: 12, right: 16, left: -12, bottom: 0 }}>
                  <defs>
                    <linearGradient id="uncheckedGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#f43f5e" stopOpacity={0.35} />
                      <stop offset="95%" stopColor="#f43f5e" stopOpacity={0.02} />
                    </linearGradient>
                    <linearGradient id="mitigatedGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#10b981" stopOpacity={0.35} />
                      <stop offset="95%" stopColor="#10b981" stopOpacity={0.02} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#27272a" vertical={false} />
                  <XAxis dataKey="hour" stroke="#71717a" fontSize={10} tickLine={false} axisLine={false} />
                  <YAxis domain={[0, 100]} stroke="#71717a" fontSize={10} tickLine={false} axisLine={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#09090b",
                      borderColor: "#3f3f46",
                      borderRadius: "8px",
                      fontSize: "11px",
                    }}
                  />
                  <ReferenceLine
                    y={70}
                    stroke="#f59e0b"
                    strokeDasharray="4 4"
                    label={{ value: "CRITICAL VIRAL THRESHOLD (70)", position: "insideTopRight", fill: "#f59e0b", fontSize: 9 }}
                  />
                  <Area
                    type="monotone"
                    dataKey="unchecked"
                    name="No Action (Crisis)"
                    stroke="#f43f5e"
                    strokeWidth={2.5}
                    fill="url(#uncheckedGrad)"
                  />
                  <Line
                    type="monotone"
                    dataKey="mitigated"
                    name="With AI Intervention"
                    stroke="#10b981"
                    strokeWidth={3}
                    dot={{ r: 3.5, fill: "#10b981", strokeWidth: 0 }}
                  />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-zinc-500">
                Simulating 72-hour causal trajectory...
              </div>
            )}
          </div>

          {/* Right: Causal Controls + Huge Impact Pills */}
          <div className="lg:col-span-4 space-y-3">
            {/* Big Executive Impact Banner */}
            {sim && (
              <div className="grid grid-cols-2 gap-2.5">
                <div className="rounded-xl bg-emerald-950/60 border border-emerald-500/40 p-3 text-center">
                  <div className="text-[10px] uppercase tracking-wider text-emerald-300/80">
                    Contagion Prevented
                  </div>
                  <div className="text-3xl font-black text-emerald-400">
                    -{sim.contagion_prevented_pct.toFixed(0)}%
                  </div>
                </div>
                <div className="rounded-xl bg-zinc-950/80 border border-zinc-700 p-3 text-center">
                  <div className="text-[10px] uppercase tracking-wider text-zinc-400">
                    Peak → Mitigated
                  </div>
                  <div className="text-xl font-black text-zinc-100 mt-1">
                    <span className="text-rose-400">{sim.peak_unchecked_score.toFixed(0)}</span>
                    {" → "}
                    <span className="text-emerald-400">{sim.final_mitigated_score.toFixed(0)}</span>
                  </div>
                </div>
              </div>
            )}

            {/* Response Time Selector Pills */}
            <div className="bg-zinc-950/70 border border-zinc-800 rounded-lg p-2.5 space-y-1.5">
              <div className="text-[10px] uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
                <Clock className="w-3 h-3 text-amber-400" /> When Does Your Team Intervene?
              </div>
              <div className="grid grid-cols-4 gap-1.5">
                {[4, 12, 24, 48].map((hr) => (
                  <button
                    key={hr}
                    type="button"
                    onClick={() => setInterventionHour(hr)}
                    className={`py-1 rounded-full text-[11px] font-bold border transition-colors ${
                      interventionHour === hr
                        ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/50"
                        : "bg-zinc-900 text-zinc-400 border-zinc-700 hover:text-zinc-200"
                    }`}
                  >
                    +{hr}h
                  </button>
                ))}
              </div>
            </div>

            {/* Causal Do-Calculus Lever Pills */}
            <div className="bg-zinc-950/70 border border-zinc-800 rounded-lg p-2.5 space-y-1.5">
              <div className="text-[10px] uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
                <SlidersHorizontal className="w-3 h-3 text-sky-400" /> AI Action Levers (do-Calculus)
              </div>
              <div className="flex flex-wrap gap-1.5">
                <button
                  type="button"
                  onClick={() => setDoText((v) => !v)}
                  className={`text-[10px] px-2.5 py-1 rounded-full border font-semibold transition-colors ${
                    doText
                      ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
                      : "bg-zinc-900 text-zinc-500 border-zinc-700"
                  }`}
                >
                  {doText ? "✓ " : ""}Calm Response Rewrite
                </button>
                <button
                  type="button"
                  onClick={() => setDoEmoji((v) => !v)}
                  className={`text-[10px] px-2.5 py-1 rounded-full border font-semibold transition-colors ${
                    doEmoji
                      ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
                      : "bg-zinc-900 text-zinc-500 border-zinc-700"
                  }`}
                >
                  {doEmoji ? "✓ " : ""}Defuse Emoji Escalation
                </button>
                <button
                  type="button"
                  onClick={() => setDoNetwork((v) => !v)}
                  className={`text-[10px] px-2.5 py-1 rounded-full border font-semibold transition-colors ${
                    doNetwork
                      ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
                      : "bg-zinc-900 text-zinc-500 border-zinc-700"
                  }`}
                >
                  {doNetwork ? "✓ " : ""}Slow Viral Bots
                </button>
              </div>
            </div>

            {sim && (
              <div className="flex items-center justify-between text-[11px] px-2">
                <span className="flex items-center gap-1.5 text-zinc-300">
                  {sim.cascade_averted ? (
                    <>
                      <ShieldCheck className="w-4 h-4 text-emerald-400" /> Crisis Contained Below 70
                    </>
                  ) : (
                    <>
                      <Sparkles className="w-4 h-4 text-amber-400" />
                      {loading ? "Recalculating..." : "Enable more levers or respond earlier"}
                    </>
                  )}
                </span>
              </div>
            )}
          </div>
        </CardContent>
      </Card>
    </section>
  );
}
