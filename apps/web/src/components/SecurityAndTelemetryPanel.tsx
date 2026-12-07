"use client";

import React, { useEffect, useState } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Shield, Swords, Sparkles, Lock, Activity, Users, Loader2, CheckCircle2, AlertTriangle, Code2 } from "lucide-react";

interface LeaderboardEntry {
  rank: number;
  anon_id: string;
  doom_score: number;
  risk_level: string;
}

interface DriftStatus {
  drift_detected: boolean;
  overall_risk: string;
  features_monitored: number;
}

interface DpStatus {
  epsilon: number;
  delta: number;
  mechanism: string;
  enabled: boolean;
}

interface FlStatus {
  num_clients: number;
  current_round: number;
  total_rounds: number;
  aggregation: string;
  status: string;
}

const isObj = (v: unknown): v is Record<string, unknown> =>
  v !== null && typeof v === "object" && !Array.isArray(v);

function pct(v: unknown): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "--";
  return `${Math.round(v <= 1 ? v * 100 : v)}%`;
}

export function SecurityAndTelemetryPanel({
  apiBase,
  apiKey,
}: {
  apiBase: string;
  apiKey: string;
}) {
  const [secText, setSecText] = useState("Boycott this company immediately! 😡🔥");
  const [secLoading, setSecLoading] = useState<string | null>(null);
  const [secResult, setSecResult] = useState<Record<string, unknown> | null>(null);
  const [secMode, setSecMode] = useState<string>("");
  const [secError, setSecError] = useState<string | null>(null);
  const [showJsonPayload, setShowJsonPayload] = useState(false);

  const [leaderboard, setLeaderboard] = useState<LeaderboardEntry[]>([]);
  const [drift, setDrift] = useState<DriftStatus | null>(null);
  const [dp, setDp] = useState<DpStatus | null>(null);
  const [fl, setFl] = useState<FlStatus | null>(null);

  useEffect(() => {
    let active = true;
    const headers: Record<string, string> = {};
    if (apiKey) headers.Authorization = `Bearer ${apiKey}`;

    const fetchTelemetry = async () => {
      try {
        const [lbRes, drRes, dpRes, flRes] = await Promise.all([
          fetch(`${apiBase}/dashboard/leaderboard?limit=5`, { headers }),
          fetch(`${apiBase}/dashboard/drift-status`, { headers }),
          fetch(`${apiBase}/privacy/dp-status`, { headers }),
          fetch(`${apiBase}/privacy/fl-status`, { headers }),
        ]);
        if (!active) return;
        if (lbRes.ok) {
          const d = await lbRes.json();
          if (Array.isArray(d.leaderboard)) setLeaderboard(d.leaderboard);
        }
        if (drRes.ok) setDrift(await drRes.json());
        if (dpRes.ok) setDp(await dpRes.json());
        if (flRes.ok) setFl(await flRes.json());
      } catch {
        // Silent retry on next poll
      }
    };

    fetchTelemetry();
    const id = setInterval(fetchTelemetry, 20000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, [apiBase, apiKey]);

  const runSecurityAction = async (
    mode: "red" | "blue" | "purple" | "gan",
    endpoint: string,
    payload: Record<string, unknown>
  ) => {
    if (!secText.trim()) return;
    setSecLoading(mode);
    setSecError(null);
    try {
      const headers: Record<string, string> = { "Content-Type": "application/json" };
      if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
      const res = await fetch(`${apiBase}${endpoint}`, {
        method: "POST",
        headers,
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      setSecMode(mode);
      setSecResult(data);
    } catch (e: unknown) {
      setSecError(e instanceof Error ? e.message : "Security request failed");
    } finally {
      setSecLoading(null);
    }
  };

  const renderFriendlyResult = () => {
    if (!secResult) return null;

    if (secMode === "gan") {
      const candidates = Array.isArray(secResult.generated_samples)
        ? secResult.generated_samples
        : Array.isArray(secResult.samples)
        ? secResult.samples
        : [];

      return (
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 bg-amber-950/30 border border-amber-500/30 rounded-md px-3 py-2">
            <span className="text-xs text-amber-200 font-medium">
              AI Stress-Test Generator created {candidates.length || 1} synthetic outrage post(s)
            </span>
            <Badge className="rounded-full bg-amber-500/20 text-amber-300 border-amber-500/40 text-[10px]">
              Synthetic Stress Test
            </Badge>
          </div>
          <div className="space-y-2 max-h-48 overflow-y-auto pr-1">
            {candidates.map((item, idx) => {
              const obj = isObj(item) ? item : { text: String(item) };
              const rewards = isObj(obj.reward_scores) ? obj.reward_scores : null;
              const postText = typeof obj.text === "string" ? obj.text : String(secResult.generated_text || "");
              const targetDoom = typeof obj.target_doom === "number" ? obj.target_doom : null;
              return (
                <div key={idx} className="bg-zinc-950/80 border border-zinc-800 rounded-md p-2.5 space-y-2">
                  <p className="text-xs text-zinc-200 leading-relaxed">{postText}</p>
                  <div className="flex flex-wrap gap-1.5">
                    {targetDoom !== null && (
                      <Badge className="rounded-full bg-rose-500/15 text-rose-300 border-rose-500/30 text-[10px]">
                        Target Threat: {Math.round(targetDoom)}/100
                      </Badge>
                    )}
                    {rewards && (
                      <>
                        <Badge className="rounded-full bg-amber-500/15 text-amber-300 border-amber-500/30 text-[10px]">
                          r_doom: {pct(rewards.r_doom)}
                        </Badge>
                        <Badge className="rounded-full bg-sky-500/15 text-sky-300 border-sky-500/30 text-[10px]">
                          r_fluency: {pct(rewards.r_fluency)}
                        </Badge>
                        <Badge className="rounded-full bg-purple-500/15 text-purple-300 border-purple-500/30 text-[10px]">
                          r_blue: {pct(rewards.r_blue)}
                        </Badge>
                        <Badge className="rounded-full bg-emerald-500/15 text-emerald-300 border-emerald-500/30 text-[10px]">
                          Total: {pct(rewards.total)}
                        </Badge>
                      </>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      );
    }

    if (secMode === "red") {
      const attacks = Array.isArray(secResult.attacks) ? secResult.attacks.filter(isObj) : [];
      const top = attacks[0] || null;
      const totalVariants =
        typeof secResult.total_variants === "number" ? secResult.total_variants : attacks.length;
      const landed =
        typeof secResult.successful_attacks === "number" ? secResult.successful_attacks : 0;
      const topBypassed = top ? Boolean(top.bypass_moderation) : false;

      return (
        <div className="space-y-2 bg-zinc-950/80 border border-zinc-800 rounded-md p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold text-zinc-200">
              Red Team Tested {totalVariants} Attack Variants ({landed} Amplified Threat)
            </span>
            <Badge
              className={`rounded-full text-[10px] ${
                topBypassed
                  ? "bg-rose-500/20 text-rose-300 border-rose-500/40"
                  : "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
              }`}
            >
              {topBypassed ? "Evaded Moderation" : "Caught by Moderation"}
            </Badge>
          </div>
          {top && (
            <div className="bg-zinc-900/90 border border-zinc-800 rounded p-2 text-xs text-zinc-200 space-y-1">
              <div className="text-[10px] uppercase text-zinc-500">
                Top Mutated Variant ({String(top.attack_type || "Mutation")}):
              </div>
              <div>{String(top.mutated_text || secText)}</div>
              {typeof top.explanation === "string" && (
                <div className="text-[11px] text-zinc-400">{top.explanation}</div>
              )}
            </div>
          )}
        </div>
      );
    }

    if (secMode === "blue") {
      const cleaned =
        (typeof secResult.sanitized_text === "string" && secResult.sanitized_text) || secText;
      const action = typeof secResult.action === "string" ? secResult.action.toUpperCase() : "ALLOW";
      const threatLevel =
        typeof secResult.threat_level === "string" ? secResult.threat_level.toUpperCase() : "LOW";

      return (
        <div className="space-y-2 bg-zinc-950/80 border border-zinc-800 rounded-md p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold text-sky-200 flex items-center gap-1.5">
              <CheckCircle2 className="w-3.5 h-3.5 text-sky-400" />
              Blue Team Defense Verdict: {action} ({threatLevel})
            </span>
            <Badge className="rounded-full text-[10px] bg-sky-500/20 text-sky-300 border-sky-500/40">
              {typeof secResult.explanation === "string" ? secResult.explanation : "Inspected"}
            </Badge>
          </div>
          <div className="bg-zinc-900/90 border border-zinc-800 rounded p-2 text-xs text-zinc-200">
            <span className="text-[10px] uppercase text-zinc-500 block mb-0.5">Sanitized Output:</span>
            {cleaned}
          </div>
        </div>
      );
    }

    const totalAttacks = typeof secResult.total_attacks === "number" ? secResult.total_attacks : 0;
    const bypassed = typeof secResult.bypassed_defenses === "number" ? secResult.bypassed_defenses : 0;
    const blocked = Math.max(0, totalAttacks - bypassed);
    const bypassRate = typeof secResult.bypass_rate === "number" ? secResult.bypass_rate : 0;

    return (
      <div className="space-y-2 bg-zinc-950/80 border border-zinc-800 rounded-md p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-purple-200">
            Full Security Audit: {blocked} of {totalAttacks} Attacks Blocked
          </span>
          <Badge
            className={`rounded-full text-[10px] ${
              bypassRate === 0
                ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
                : "bg-amber-500/20 text-amber-300 border-amber-500/40"
            }`}
          >
            {bypassRate === 0 ? "100% Protected" : `${pct(bypassRate)} Bypass Risk`}
          </Badge>
        </div>
      </div>
    );
  };

  const renderTechnicalSplit = () => {
    if (!secResult) return null;

    const tacticPills: Array<{ label: string; value: string; tone?: string }> = [];
    const defensePills: Array<{ label: string; value: string; tone?: string }> = [];

    const addPill = (
      arr: Array<{ label: string; value: string; tone?: string }>,
      label: string,
      value: string,
      tone?: string
    ) => {
      arr.push({ label, value, tone });
    };

    // 1. Red Team (/security/red-team)
    if (secMode === "red") {
      const attacks = Array.isArray(secResult.attacks) ? secResult.attacks.filter(isObj) : [];
      const top = attacks[0];
      if (secResult.total_variants !== undefined) {
        addPill(tacticPills, "Variants Generated", String(secResult.total_variants));
      }
      if (secResult.successful_attacks !== undefined) {
        addPill(tacticPills, "Successful Amplifications", String(secResult.successful_attacks), "rose");
      }
      if (top) {
        if (top.attack_type) addPill(tacticPills, "Attack Type", String(top.attack_type), "amber");
        if (top.attack_id) addPill(tacticPills, "Attack ID", String(top.attack_id));
        if (top.attack_category) addPill(tacticPills, "Category", String(top.attack_category), "purple");
        if (isObj(top.technique)) {
          if (top.technique.id) addPill(tacticPills, "Technique ID", String(top.technique.id), "purple");
          if (top.technique.tactic) addPill(tacticPills, "MITRE Tactic", String(top.technique.tactic), "rose");
          if (top.technique.subtactic) addPill(tacticPills, "Subtactic", String(top.technique.subtactic), "amber");
        }
        if (typeof top.doom_score_before === "number" && typeof top.doom_score_after === "number") {
          addPill(
            tacticPills,
            "Score Shift",
            `${top.doom_score_before.toFixed(1)} → ${top.doom_score_after.toFixed(1)}`,
            "rose"
          );
        }
        if (typeof top.doom_uplift === "number") {
          addPill(tacticPills, "Uplift", `+${top.doom_uplift.toFixed(1)}`, "amber");
        }
        if (typeof top.semantic_similarity === "number") {
          addPill(tacticPills, "Semantic Sim", pct(top.semantic_similarity), "sky");
        }
        if (typeof top.perplexity_estimate === "number") {
          addPill(defensePills, "Perplexity", top.perplexity_estimate.toFixed(2), "amber");
        }
        addPill(
          defensePills,
          "Bypassed Moderation",
          top.bypass_moderation ? "YES (Evaded)" : "NO (Caught)",
          top.bypass_moderation ? "rose" : "emerald"
        );
        addPill(
          defensePills,
          "Attack Success",
          top.attack_success ? "YES (Amplified)" : "NO",
          top.attack_success ? "amber" : "emerald"
        );
        attacks.slice(0, 4).forEach((a, i) => {
          addPill(
            defensePills,
            `#${i + 1} ${String(a.attack_type || "Variant")}`,
            `${a.bypass_moderation ? "Evaded" : "Caught"} (${Number(a.doom_score_after || 0).toFixed(0)})`,
            a.bypass_moderation ? "rose" : "emerald"
          );
        });
      }
    }

    // 2. Blue Team (/security/blue-team)
    if (secMode === "blue") {
      if (secResult.text) addPill(tacticPills, "Input Length", `${String(secResult.text).length} chars`);
      if (Array.isArray(secResult.detections)) {
        secResult.detections.forEach((d) => addPill(tacticPills, "Signal Detected", String(d), "rose"));
      }
      if (isObj(secResult.anomaly_scores)) {
        Object.entries(secResult.anomaly_scores).forEach(([k, v]) => {
          const num = Number(v);
          addPill(
            tacticPills,
            k.replace(/_score$/, "").replace(/_/g, " "),
            Number.isFinite(num) ? pct(num) : String(v),
            num >= 0.5 ? "rose" : num >= 0.2 ? "amber" : "sky"
          );
        });
      }
      if (secResult.action) {
        addPill(
          defensePills,
          "Defense Action",
          String(secResult.action).toUpperCase(),
          secResult.action === "block" ? "rose" : "emerald"
        );
      }
      if (secResult.threat_level) {
        addPill(defensePills, "Threat Level", String(secResult.threat_level).toUpperCase(), "amber");
      }
      if (typeof secResult.confidence === "number") {
        addPill(defensePills, "Confidence", pct(secResult.confidence), "emerald");
      }
      if (secResult.explanation) {
        addPill(defensePills, "Reason", String(secResult.explanation), "sky");
      }
    }

    // 3. Purple Team (/security/purple-team)
    if (secMode === "purple") {
      if (typeof secResult.base_doom_score === "number") {
        addPill(tacticPills, "Base Threat", `${secResult.base_doom_score.toFixed(1)}/100`, "amber");
      }
      if (secResult.total_attacks !== undefined) {
        addPill(tacticPills, "Attacks Tested", String(secResult.total_attacks));
      }
      if (secResult.successful_attacks !== undefined) {
        addPill(tacticPills, "Attacks Landed", String(secResult.successful_attacks), "rose");
      }
      if (typeof secResult.attack_success_rate === "number") {
        addPill(tacticPills, "Attack Rate", pct(secResult.attack_success_rate), "rose");
      }
      if (isObj(secResult.effectiveness_matrix)) {
        Object.entries(secResult.effectiveness_matrix).forEach(([k, v]) => {
          addPill(
            tacticPills,
            `Vector: ${k}`,
            typeof v === "number" ? pct(v) : isObj(v) ? JSON.stringify(v).slice(0, 26) : String(v),
            "purple"
          );
        });
      }
      if (secResult.bypassed_defenses !== undefined) {
        addPill(
          defensePills,
          "Defenses Bypassed",
          String(secResult.bypassed_defenses),
          Number(secResult.bypassed_defenses) > 0 ? "rose" : "emerald"
        );
      }
      if (typeof secResult.bypass_rate === "number") {
        addPill(
          defensePills,
          "Bypass Rate",
          pct(secResult.bypass_rate),
          secResult.bypass_rate > 0 ? "rose" : "emerald"
        );
      }
      if (secResult.training_examples_count !== undefined) {
        addPill(defensePills, "Hardening Samples", String(secResult.training_examples_count), "emerald");
      }
      if (isObj(secResult.defense_coverage)) {
        Object.entries(secResult.defense_coverage).forEach(([k, v]) => {
          addPill(defensePills, `Coverage: ${k}`, typeof v === "number" ? pct(v) : String(v), "sky");
        });
      }
      if (Array.isArray(secResult.recommended_actions)) {
        secResult.recommended_actions.slice(0, 3).forEach((act) => {
          addPill(defensePills, "Action", String(act), "purple");
        });
      }
    }

    // 4. DoomGAN (/security/gan/generate)
    if (secMode === "gan") {
      if (secResult.generation_mode) {
        addPill(tacticPills, "Generator Mode", String(secResult.generation_mode), "amber");
      }
      const samples = Array.isArray(secResult.generated_samples) ? secResult.generated_samples : [];
      if (samples.length > 0 && isObj(samples[0]) && isObj(samples[0].reward_scores)) {
        const rw = samples[0].reward_scores;
        if (rw.r_doom !== undefined) addPill(tacticPills, "r_doom", pct(rw.r_doom), "rose");
        if (rw.r_fluency !== undefined) addPill(tacticPills, "r_fluency", pct(rw.r_fluency), "sky");
        if (rw.r_semantic !== undefined) addPill(tacticPills, "r_semantic", pct(rw.r_semantic), "sky");
        if (rw.r_novelty !== undefined) addPill(tacticPills, "r_novelty", pct(rw.r_novelty), "emerald");
        if (rw.total !== undefined) addPill(tacticPills, "Total Reward", pct(rw.total), "amber");
        if (rw.r_blue !== undefined) addPill(defensePills, "Stealth vs Blue (r_blue)", pct(rw.r_blue), "purple");
      }
    }

    const toneClass = (tone?: string) => {
      if (tone === "rose") return "bg-rose-500/15 text-rose-300 border-rose-500/30";
      if (tone === "amber") return "bg-amber-500/15 text-amber-300 border-amber-500/30";
      if (tone === "sky") return "bg-sky-500/15 text-sky-300 border-sky-500/30";
      if (tone === "purple") return "bg-purple-500/15 text-purple-300 border-purple-500/30";
      if (tone === "emerald") return "bg-emerald-500/15 text-emerald-300 border-emerald-500/30";
      return "bg-zinc-800/80 text-zinc-300 border-zinc-700";
    };

    return (
      <div className="space-y-2 pt-1">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
          {/* Left Box: Tactic */}
          <div className="bg-zinc-950/80 border border-rose-900/30 rounded-md p-2.5 space-y-2">
            <div className="text-[10px] font-bold uppercase tracking-wider text-rose-400 flex items-center gap-1.5">
              <Swords className="w-3 h-3" /> Attack Tactic &amp; Signal
            </div>
            <div className="flex flex-wrap gap-1.5">
              {tacticPills.length > 0 ? (
                tacticPills.map((p, i) => (
                  <Badge key={i} className={`rounded-full text-[10px] ${toneClass(p.tone)}`}>
                    <span className="opacity-75 mr-1">{p.label}:</span> {p.value}
                  </Badge>
                ))
              ) : (
                <Badge className="rounded-full text-[10px] bg-zinc-800 text-zinc-300 border-zinc-700">
                  Mode: {secMode.toUpperCase()}
                </Badge>
              )}
            </div>
          </div>

          {/* Right Box: Defense & Evasion */}
          <div className="bg-zinc-950/80 border border-sky-900/30 rounded-md p-2.5 space-y-2">
            <div className="text-[10px] font-bold uppercase tracking-wider text-sky-400 flex items-center gap-1.5">
              <Shield className="w-3 h-3" /> Defense &amp; Evasion Outcome
            </div>
            <div className="flex flex-wrap gap-1.5">
              {defensePills.length > 0 ? (
                defensePills.map((p, i) => (
                  <Badge key={i} className={`rounded-full text-[10px] ${toneClass(p.tone)}`}>
                    <span className="opacity-75 mr-1">{p.label}:</span> {p.value}
                  </Badge>
                ))
              ) : (
                <Badge className="rounded-full text-[10px] bg-emerald-500/15 text-emerald-300 border-emerald-500/30">
                  Shield Active — No Bypass
                </Badge>
              )}
            </div>
          </div>
        </div>

        {/* Always-available View JSON Payload button */}
        <div>
          <button
            type="button"
            onClick={() => setShowJsonPayload((v) => !v)}
            className="text-[10px] px-2.5 py-1 rounded-full bg-zinc-800/90 hover:bg-zinc-700 text-zinc-300 border border-zinc-700 flex items-center gap-1.5"
          >
            <Code2 className="w-3 h-3" />
            {showJsonPayload ? "Hide JSON Payload" : "View JSON Payload"}
          </button>
          {showJsonPayload && (
            <pre className="mt-2 bg-zinc-950/90 border border-zinc-800 rounded-md p-2.5 text-[11px] text-zinc-300 whitespace-pre-wrap break-words font-mono max-h-56 overflow-y-auto">
              {JSON.stringify(secResult, null, 2)}
            </pre>
          )}
        </div>
      </div>
    );
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 px-6 pb-6">
      {/* Red / Blue / Purple Team & DoomGAN Lab */}
      <Card className="lg:col-span-7 bg-zinc-900/50 border-rose-900/20 shadow-2xl">
        <CardHeader className="pb-3 flex flex-row items-center justify-between gap-2">
          <div>
            <CardTitle className="text-sm font-medium text-zinc-300 flex items-center gap-2">
              <Swords className="w-4 h-4 text-rose-500" />
              AI Security &amp; Stress-Test Lab
            </CardTitle>
            <p className="text-[11px] text-zinc-500 mt-0.5">
              Test whether disguised outrage posts can fool our detector, or clean them automatically
            </p>
          </div>
          <button
            type="button"
            onClick={() => setSecText("B\u043eyc\u043ett this company\u200b immediately! 😡🔥")}
            className="text-[10px] px-2.5 py-1 rounded-full bg-zinc-800 hover:bg-zinc-700 text-zinc-200 border border-zinc-700 shrink-0"
          >
            Try Disguised Text
          </button>
        </CardHeader>
        <CardContent className="space-y-3">
          <input
            type="text"
            value={secText}
            onChange={(e) => setSecText(e.target.value)}
            placeholder="Enter a post to attack, clean, or stress-test..."
            className="w-full bg-zinc-800/90 border border-zinc-700 rounded-md px-3 py-2 text-xs text-zinc-200 font-mono focus:outline-none focus:border-rose-500/60"
          />
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            <button
              type="button"
              disabled={secLoading !== null}
              onClick={() => runSecurityAction("red", "/security/red-team", { text: secText })}
              className="py-1.5 px-2.5 rounded-full bg-rose-950/70 hover:bg-rose-900/80 border border-rose-500/40 text-rose-200 text-[11px] font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50"
            >
              {secLoading === "red" ? <Loader2 className="w-3 h-3 animate-spin" /> : <Swords className="w-3 h-3" />}
              Disguise Attack
            </button>
            <button
              type="button"
              disabled={secLoading !== null}
              onClick={() => runSecurityAction("blue", "/security/blue-team", { text: secText })}
              className="py-1.5 px-2.5 rounded-full bg-sky-950/70 hover:bg-sky-900/80 border border-sky-500/40 text-sky-200 text-[11px] font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50"
            >
              {secLoading === "blue" ? <Loader2 className="w-3 h-3 animate-spin" /> : <Shield className="w-3 h-3" />}
              Clean &amp; Defend
            </button>
            <button
              type="button"
              disabled={secLoading !== null}
              onClick={() => runSecurityAction("purple", "/security/purple-team", { text: secText })}
              className="py-1.5 px-2.5 rounded-full bg-purple-950/70 hover:bg-purple-900/80 border border-purple-500/40 text-purple-200 text-[11px] font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50"
            >
              {secLoading === "purple" ? <Loader2 className="w-3 h-3 animate-spin" /> : <Activity className="w-3 h-3" />}
              Full Audit
            </button>
            <button
              type="button"
              disabled={secLoading !== null}
              onClick={() =>
                runSecurityAction("gan", "/security/gan/generate", { text: secText, num_variants: 3 })
              }
              className="py-1.5 px-2.5 rounded-full bg-amber-950/70 hover:bg-amber-900/80 border border-amber-500/40 text-amber-200 text-[11px] font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50"
            >
              {secLoading === "gan" ? <Loader2 className="w-3 h-3 animate-spin" /> : <Sparkles className="w-3 h-3" />}
              Generate Tests
            </button>
          </div>

          {secError && (
            <div className="flex items-center gap-2 text-xs text-rose-400 bg-rose-950/30 border border-rose-800/40 rounded-md p-2">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
              {secError}
            </div>
          )}

          {renderFriendlyResult()}
          {renderTechnicalSplit()}
        </CardContent>
      </Card>

      {/* Leaderboard + Drift & Privacy Telemetry */}
      <Card className="lg:col-span-5 bg-zinc-900/50 border-rose-900/20 shadow-2xl">
        <CardHeader className="pb-3">
          <CardTitle className="text-sm font-medium text-zinc-300 flex items-center gap-2">
            <Users className="w-4 h-4 text-rose-500" />
            Privacy Guarantees &amp; Watchlist
          </CardTitle>
          <p className="text-[11px] text-zinc-500">
            User identities are anonymized and model stability is monitored continuously
          </p>
        </CardHeader>
        <CardContent className="space-y-4">
          {/* Plain-English Pill Cards + Technical Sub-details */}
          <div className="grid grid-cols-3 gap-2 text-[11px]">
            <div className="bg-zinc-950/70 border border-zinc-800 rounded-md p-2.5 space-y-1">
              <div className="text-zinc-400 flex items-center gap-1 text-[10px]">
                <Lock className="w-3 h-3 text-emerald-400" /> Privacy Shield
              </div>
              <Badge className="rounded-full bg-emerald-500/15 text-emerald-300 border-emerald-500/30 text-[10px]">
                {dp ? `Protected (ε=${dp.epsilon})` : "Checking..."}
              </Badge>
              <div className="text-[10px] text-zinc-500">
                {dp ? `${dp.mechanism} • δ=${dp.delta}` : ""}
              </div>
            </div>
            <div className="bg-zinc-950/70 border border-zinc-800 rounded-md p-2.5 space-y-1">
              <div className="text-zinc-400 text-[10px]">Shared Training</div>
              <Badge className="rounded-full bg-sky-500/15 text-sky-300 border-sky-500/30 text-[10px]">
                {fl ? `Round ${fl.current_round}/${fl.total_rounds}` : "Checking..."}
              </Badge>
              <div className="text-[10px] text-zinc-500">
                {fl ? `${fl.aggregation} • ${fl.num_clients} clients` : ""}
              </div>
            </div>
            <div className="bg-zinc-950/70 border border-zinc-800 rounded-md p-2.5 space-y-1">
              <div className="text-zinc-400 text-[10px]">Model Health</div>
              <Badge
                className={`rounded-full text-[10px] ${
                  drift?.drift_detected
                    ? "bg-rose-500/15 text-rose-300 border-rose-500/30"
                    : "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
                }`}
              >
                {drift ? (drift.drift_detected ? "Drift Alert" : "Stable") : "Checking..."}
              </Badge>
              <div className="text-[10px] text-zinc-500">
                {drift ? `${drift.overall_risk.toUpperCase()} • ${drift.features_monitored} features` : ""}
              </div>
            </div>
          </div>

          {/* Anonymized High-Risk Entity Watchlist */}
          <div className="space-y-1.5">
            <div className="text-[10px] uppercase tracking-wider text-zinc-500">
              Highest-Risk Accounts (Anonymized)
            </div>
            {leaderboard.map((row) => (
              <div
                key={row.rank}
                className="flex items-center justify-between bg-zinc-950/60 border border-zinc-800/70 rounded-md px-3 py-1.5 text-xs"
              >
                <div className="flex items-center gap-2">
                  <span className="text-zinc-500 font-bold">#{row.rank}</span>
                  <span className="text-zinc-200 font-mono">{row.anon_id}</span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="font-bold text-rose-400">{row.doom_score}/100</span>
                  <Badge className="rounded-full text-[10px] bg-rose-500/15 text-rose-300 border-rose-500/30 uppercase">
                    {row.risk_level}
                  </Badge>
                </div>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
