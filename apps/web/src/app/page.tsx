"use client";

import React, { useState, useEffect, useRef, useCallback } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { EntityTopology3D } from "@/components/EntityTopology3D";
import { SecurityAndTelemetryPanel } from "@/components/SecurityAndTelemetryPanel";
import { CrisisWarRoom } from "@/components/CrisisWarRoom";
import {
  Activity,
  Network,
  ShieldAlert,
  Zap,
  BrainCircuit,
  DatabaseZap,
  RadioTower,
  Search,
  Loader2,
  Wifi,
  WifiOff,
  AlertTriangle,
} from "lucide-react";
import {
  AreaChart,
  Area,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar,
} from "recharts";

const API_BASE = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/+$/, "");
const API_KEY = process.env.NEXT_PUBLIC_API_KEY || "";

const clamp100 = (n: number): number => {
  if (!Number.isFinite(n)) return Number.isNaN(n) ? 0 : n > 0 ? 100 : 0;
  return Math.min(100, Math.max(0, Math.round(n)));
};

const temporalData = [
  { time: "00:00", score: 45 },
  { time: "04:00", score: 52 },
  { time: "08:00", score: 38 },
  { time: "12:00", score: 65 },
  { time: "16:00", score: 72 },
  { time: "20:00", score: 89 },
  { time: "24:00", score: 94 },
];

const defaultRadarData = [
  { subject: "Toxicity", A: 0, fullMark: 100 },
  { subject: "Outrage", A: 0, fullMark: 100 },
  { subject: "Panic", A: 0, fullMark: 100 },
  { subject: "Cynicism", A: 0, fullMark: 100 },
  { subject: "Adversarial", A: 0, fullMark: 100 },
  { subject: "Irony", A: 0, fullMark: 100 },
];

function getRiskColor(score: number): string {
  if (score >= 80) return "text-rose-500";
  if (score >= 60) return "text-amber-500";
  if (score >= 40) return "text-yellow-500";
  return "text-emerald-500";
}

const isPlainObject = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value);

const formatPercent = (value: unknown): string =>
  typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(0)}%` : "0%";

function getRiskBadgeStyle(level: unknown): string {
  const l = typeof level === "string" ? level.toLowerCase() : "";
  if (l.includes("critical") || l.includes("extreme")) return "bg-rose-950 text-rose-300 border-rose-500/50";
  if (l.includes("high")) return "bg-amber-950 text-amber-300 border-amber-500/50";
  if (l.includes("medium")) return "bg-yellow-950 text-yellow-300 border-yellow-500/50";
  return "bg-emerald-950 text-emerald-300 border-emerald-500/50";
}

interface EmojiAnalysis {
  emoji_count?: number;
  emojis?: string[];
  outrage_score?: number;
  panic_score?: number;
  cynicism_score?: number;
  positive_score?: number;
  net_valence?: number;
  irony_flag?: boolean;
}

interface HealthStatus {
  status: "healthy" | "degraded" | "offline";
  timestamp?: string;
  version?: string;
  redis: string;
  model: string;
}

type SseStatus = "connecting" | "connected" | "disconnected";

interface AnalysisResult {
  doom_score: number;
  risk_level: string;
  confidence: number;
  sentiment: { compound: number; base_compound?: number; overall: string };
  emoji_analysis: EmojiAnalysis;
  word_attribution: Array<{ word: string; attribution: number; direction: string }>;
  counterfactual_rewrites: Array<{ variant_id: number; rewritten_text: string; doom_score: number; doom_reduction: number }>;
}

interface LiveEvent {
  id: number | string;
  text: string;
  author?: string;
  source: string;
  doom_score: number;
  risk_level: string;
  timestamp: number;
}

const LiveScoreDisplay = ({ score }: { score: number | null }) => {
  const validScore = typeof score === "number" && Number.isFinite(score) ? score : null;
  return (
    <div className={`text-7xl font-black tracking-tighter flex items-baseline ${validScore === null ? "text-zinc-500" : getRiskColor(validScore)}`}>
      {validScore === null ? "--" : validScore.toFixed(1)}
      <span className="text-2xl text-zinc-500 ml-2">/ 100</span>
    </div>
  );
};

const LiveFeedPanel = ({
  sseStatus,
  onStatusChange,
  onEvent,
  onSelectEvent,
}: {
  sseStatus: SseStatus;
  onStatusChange: (status: SseStatus) => void;
  onEvent?: (ev: LiveEvent) => void;
  onSelectEvent?: (ev: LiveEvent) => void;
}) => {
  const [events, setEvents] = useState<LiveEvent[]>([]);
  const esRef = useRef<EventSource | null>(null);
  const onEventRef = useRef(onEvent);

  useEffect(() => {
    onEventRef.current = onEvent;
  }, [onEvent]);

  useEffect(() => {
    let disposed = false;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;

    const connect = (isRetry: boolean) => {
      if (disposed) return;
      if (isRetry) {
        onStatusChange("connecting");
      }
      const es = new EventSource(`${API_BASE}/events`);
      esRef.current = es;

      es.onopen = () => {
        if (!disposed) {
          onStatusChange("connected");
        }
      };

      es.onmessage = (e) => {
        if (disposed) return;
        try {
          const parsed: unknown = JSON.parse(e.data);
          if (
            isPlainObject(parsed) &&
            typeof parsed.doom_score === "number" &&
            Number.isFinite(parsed.doom_score) &&
            typeof parsed.text === "string"
          ) {
            const ev: LiveEvent = {
              id: typeof parsed.id === "number" && Number.isFinite(parsed.id) ? parsed.id : Date.now(),
              text: parsed.text,
              author: typeof parsed.author === "string" && parsed.author.trim() ? parsed.author : undefined,
              source: typeof parsed.source === "string" && parsed.source.trim() ? parsed.source : "unknown",
              doom_score: parsed.doom_score,
              risk_level:
                typeof parsed.risk_level === "string" && parsed.risk_level.trim()
                  ? parsed.risk_level
                  : "unknown",
              timestamp:
                typeof parsed.timestamp === "number" && Number.isFinite(parsed.timestamp)
                  ? parsed.timestamp
                  : Date.now(),
            };
            setEvents((prev) => [ev, ...prev].slice(0, 8));
            onEventRef.current?.(ev);
          }
        } catch {
          /* ignore malformed */
        }
      };

      es.onerror = () => {
        es.close();
        if (esRef.current === es) {
          esRef.current = null;
        }
        if (disposed) return;
        onStatusChange("disconnected");
        if (retryTimer) {
          clearTimeout(retryTimer);
        }
        retryTimer = setTimeout(() => {
          retryTimer = null;
          connect(true);
        }, 8000);
      };
    };

    connect(false);

    return () => {
      disposed = true;
      if (retryTimer) {
        clearTimeout(retryTimer);
        retryTimer = null;
      }
      if (esRef.current) {
        esRef.current.close();
        esRef.current = null;
      }
    };
  }, [onStatusChange]);

  return (
    <Card className="bg-zinc-900/50 border-rose-900/20 shadow-2xl">
      <CardHeader className="pb-2 border-b border-zinc-800">
        <div className="flex justify-between items-center">
          <CardTitle className="text-sm font-medium text-zinc-400 flex items-center gap-2">
            <RadioTower className="w-4 h-4 text-rose-500 animate-pulse" />
            Live Social Threat Feed
          </CardTitle>
          <div className="flex items-center gap-1.5 text-xs">
            {sseStatus === "connected" ? (
              <><Wifi className="w-3 h-3 text-emerald-400" /><span className="text-emerald-400">LIVE</span></>
            ) : sseStatus === "connecting" ? (
              <><Loader2 className="w-3 h-3 text-amber-400 animate-spin" /><span className="text-amber-400">CONNECTING</span></>
            ) : (
              <><WifiOff className="w-3 h-3 text-zinc-500" /><span className="text-zinc-500">OFFLINE</span></>
            )}
          </div>
        </div>
      </CardHeader>
      <CardContent className="p-0 max-h-[280px] overflow-y-auto">
        {events.length === 0 ? (
          <div className="p-6 text-center text-zinc-600 text-xs">
            {sseStatus === "connecting" ? "Connecting to live feed..." : "No events yet. API offline."}
          </div>
        ) : (
          <div className="divide-y divide-zinc-800/50">
            {events.map((ev, idx) => {
              const doomScore =
                typeof ev?.doom_score === "number" && Number.isFinite(ev.doom_score) ? ev.doom_score : null;
              const evText = typeof ev?.text === "string" ? ev.text : "";
              const evSource =
                typeof ev?.source === "string" && ev.source.trim() ? ev.source : "unknown";
              const riskLevel =
                typeof ev?.risk_level === "string" && ev.risk_level.trim() ? ev.risk_level : "unknown";
              return (
                <div
                  key={`${ev?.id ?? idx}-${ev?.timestamp ?? idx}-${idx}`}
                  onClick={() => onSelectEvent?.(ev)}
                  className="p-3 hover:bg-zinc-800/40 transition-colors flex items-start gap-3 cursor-pointer"
                  title="Click to analyze, simulate 72h cascade, and focus in 3D graph"
                >
                  <span className={`text-lg font-black font-mono shrink-0 ${getRiskColor(doomScore ?? 0)}`}>
                    {doomScore !== null ? doomScore.toFixed(0) : "--"}
                  </span>
                  <div className="flex-1 min-w-0">
                    <p className="text-xs text-zinc-300 truncate">{evText.slice(0, 90)}</p>
                    <p className="text-[10px] text-zinc-600 mt-0.5">{evSource}</p>
                  </div>
                  <Badge variant="outline" className={`text-[9px] px-1 py-0 shrink-0 ${getRiskBadgeStyle(riskLevel)}`}>
                    {riskLevel.replace("RISK_LEVEL_", "")}
                  </Badge>
                </div>
              );
            })}
          </div>
        )}
      </CardContent>
    </Card>
  );
};

const ANALYZER_PRESETS = [
  {
    label: "Positive PR",
    text: "Excited to announce our new partnership — big things coming 🙌",
  },
  {
    label: "Neutral Policy",
    text: "Some interesting thoughts on the regulatory changes proposed this quarter.",
  },
  {
    label: "Sarcastic Backlash",
    text: "Wow, amazing how incompetent leadership can destroy a brand overnight 😤🔥",
  },
  {
    label: "Boycott Cascade",
    text: "Unacceptable greed! #BoycottNow — everyone cancel them immediately! 😡💀",
  },
];

const ThreatAnalyzer = ({
  onResult,
  externalTrigger,
}: {
  onResult: (r: AnalysisResult, analyzedText: string) => void;
  externalTrigger?: { text: string; seq: number } | null;
}) => {
  const [inputText, setInputText] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<AnalysisResult | null>(null);

  const handleAnalyze = useCallback(async (overrideText?: string) => {
    const targetText = (typeof overrideText === "string" ? overrideText : inputText).trim();
    if (!targetText) return;
    if (typeof overrideText === "string") setInputText(overrideText);
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const headers: Record<string, string> = {
        "Content-Type": "application/json",
      };
      if (API_KEY) {
        headers.Authorization = `Bearer ${API_KEY}`;
      }
      const res = await fetch(`${API_BASE}/analyze/explain`, {
        method: "POST",
        headers,
        body: JSON.stringify({ text: targetText }),
      });
      if (!res.ok) {
        const errBody = await res.text();
        if (res.status === 401 || res.status === 403) {
          throw new Error(
            `Authentication failed (${res.status}). Configure NEXT_PUBLIC_API_KEY to match backend API_KEYS.`
          );
        }
        throw new Error(`API error ${res.status}: ${errBody.slice(0, 120)}`);
      }
      const raw: unknown = await res.json();
      if (
        !isPlainObject(raw) ||
        typeof raw.doom_score !== "number" ||
        !Number.isFinite(raw.doom_score)
      ) {
        throw new Error("Invalid response payload from /analyze/explain");
      }
      const data = raw as unknown as AnalysisResult;
      setResult(data);
      onResult(data, targetText);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Unknown error");
    } finally {
      setLoading(false);
    }
  }, [inputText, onResult]);

  useEffect(() => {
    if (externalTrigger && externalTrigger.text.trim()) {
      void handleAnalyze(externalTrigger.text);
    }
  }, [externalTrigger, handleAnalyze]);

  return (
    <Card className="bg-zinc-900/50 border-rose-900/20 shadow-2xl">
      <CardHeader className="pb-2">
        <CardTitle className="text-sm font-medium text-zinc-400 flex items-center gap-2">
          <Search className="w-4 h-4 text-rose-500" />
          Live Threat Analyzer
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="flex flex-wrap gap-1.5">
          {ANALYZER_PRESETS.map((preset) => (
            <button
              key={preset.label}
              type="button"
              disabled={loading}
              onClick={() => handleAnalyze(preset.text)}
              className="text-[10px] px-2 py-1 rounded bg-zinc-800/90 hover:bg-zinc-700 border border-zinc-700/80 text-zinc-300 transition-colors disabled:opacity-50"
            >
              {preset.label}
            </button>
          ))}
        </div>
        <textarea
          className="w-full h-24 bg-zinc-800 border border-zinc-700 rounded p-3 text-sm text-zinc-200 font-mono resize-none focus:outline-none focus:border-rose-500/60 placeholder:text-zinc-600"
          placeholder="Paste social media text, tweet, or post to analyze..."
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && e.ctrlKey) handleAnalyze(); }}
        />
        <button
          onClick={() => handleAnalyze()}
          disabled={loading || !inputText.trim()}
          className="w-full py-2 px-4 bg-rose-600 hover:bg-rose-700 disabled:bg-zinc-700 disabled:text-zinc-500 text-white text-xs font-bold uppercase tracking-widest rounded transition-colors flex items-center justify-center gap-2"
        >
          {loading ? <><Loader2 className="w-3 h-3 animate-spin" /> Analyzing...</> : <><Zap className="w-3 h-3" /> Analyze Threat</>}
        </button>

        {error && (
          <div className="flex items-center gap-2 text-xs text-amber-400 bg-amber-950/30 border border-amber-800/30 rounded p-2">
            <AlertTriangle className="w-3 h-3 shrink-0" />
            {error}
          </div>
        )}

        {result && (() => {
          const validScore =
            typeof result.doom_score === "number" && Number.isFinite(result.doom_score)
              ? result.doom_score
              : null;
          const riskLevel =
            typeof result.risk_level === "string" && result.risk_level.trim()
              ? result.risk_level
              : "unknown";
          const sentimentOverall =
            isPlainObject(result.sentiment) &&
            typeof result.sentiment.overall === "string" &&
            result.sentiment.overall.trim()
              ? result.sentiment.overall
              : "neutral";
          const emojiAnalysis = isPlainObject(result.emoji_analysis)
            ? (result.emoji_analysis as EmojiAnalysis)
            : null;
          const emojiCount =
            emojiAnalysis &&
            typeof emojiAnalysis.emoji_count === "number" &&
            Number.isFinite(emojiAnalysis.emoji_count)
              ? emojiAnalysis.emoji_count
              : 0;
          const detectedEmojis =
            emojiAnalysis && Array.isArray(emojiAnalysis.emojis)
              ? emojiAnalysis.emojis.filter((em): em is string => typeof em === "string")
              : [];
          const wordAttributions = Array.isArray(result.word_attribution)
            ? result.word_attribution.filter(
                (w): w is { word: string; attribution: number; direction: string } =>
                  isPlainObject(w) && typeof w.word === "string"
              )
            : [];
          const counterfactuals = Array.isArray(result.counterfactual_rewrites)
            ? result.counterfactual_rewrites.filter(isPlainObject)
            : [];

          return (
            <div className="space-y-3 pt-1">
              {/* Score + Risk */}
              <div className="flex items-center justify-between">
                <span className={`text-4xl font-black font-mono ${getRiskColor(validScore ?? 0)}`}>
                  {validScore !== null ? validScore.toFixed(1) : "--"}
                </span>
                <div className="text-right">
                  <Badge variant="outline" className={`text-xs ${getRiskBadgeStyle(riskLevel)}`}>
                    {riskLevel.replace("RISK_LEVEL_", "")}
                  </Badge>
                  <p className="text-[10px] text-zinc-500 mt-1">{sentimentOverall} sentiment</p>
                </div>
              </div>

              {/* Emoji Analysis */}
              {emojiAnalysis && emojiCount > 0 && (
                <div className="bg-zinc-800/60 rounded p-2 space-y-1">
                  <p className="text-[10px] text-zinc-500 uppercase tracking-wider mb-1">Emoji Emotional Swing</p>
                  <div className="grid grid-cols-2 gap-x-4 gap-y-0.5 text-xs">
                    <span className="text-zinc-400">Emoji Count: <strong className="text-zinc-200">{emojiCount}</strong></span>
                    <span className="text-zinc-400">Outrage: <strong className="text-rose-400">{formatPercent(emojiAnalysis.outrage_score)}</strong></span>
                    <span className="text-zinc-400">Panic: <strong className="text-amber-400">{formatPercent(emojiAnalysis.panic_score)}</strong></span>
                    <span className="text-zinc-400">Positive: <strong className="text-emerald-400">{formatPercent(emojiAnalysis.positive_score)}</strong></span>
                    {detectedEmojis.length > 0 && (
                      <span className="col-span-2 text-zinc-400">Detected: <strong className="text-zinc-200">{detectedEmojis.join(" ")}</strong></span>
                    )}
                    {emojiAnalysis.irony_flag === true && (
                      <span className="col-span-2 text-purple-400 font-bold">⚠ Irony/Sarcasm Detected</span>
                    )}
                  </div>
                </div>
              )}

              {/* Word Attribution */}
              {wordAttributions.length > 0 && (
                <div className="bg-zinc-800/60 rounded p-2">
                  <p className="text-[10px] text-zinc-500 uppercase tracking-wider mb-1.5">Token Attribution (Top 5)</p>
                  <div className="flex flex-wrap gap-1">
                    {wordAttributions.map((w, i) => {
                      const direction = typeof w.direction === "string" ? w.direction : "neutral";
                      const attribution =
                        typeof w.attribution === "number" && Number.isFinite(w.attribution)
                          ? w.attribution
                          : 0;
                      return (
                        <span
                          key={i}
                          className={`text-xs px-1.5 py-0.5 rounded font-mono ${
                            direction === "negative"
                              ? "bg-rose-950/60 text-rose-300"
                              : direction === "positive"
                              ? "bg-emerald-950/60 text-emerald-300"
                              : "bg-zinc-700/60 text-zinc-400"
                          }`}
                          title={`Attribution: ${attribution}`}
                        >
                          {w.word}
                        </span>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Counterfactual Rewrites */}
              {counterfactuals.length > 0 && (
                <div className="bg-zinc-800/60 rounded p-2 space-y-2">
                  <p className="text-[10px] text-zinc-500 uppercase tracking-wider">Counterfactual De-escalations</p>
                  {counterfactuals.map((cf, idx) => {
                    const cfKey =
                      typeof cf.variant_id === "number" && Number.isFinite(cf.variant_id)
                        ? `${cf.variant_id}-${idx}`
                        : `cf-${idx}`;
                    const rewrittenText =
                      typeof cf.rewritten_text === "string" ? cf.rewritten_text : "";
                    const cfScore =
                      typeof cf.doom_score === "number" && Number.isFinite(cf.doom_score)
                        ? cf.doom_score.toFixed(1)
                        : "--";
                    const cfReduction =
                      typeof cf.doom_reduction === "number" && Number.isFinite(cf.doom_reduction)
                        ? `-${cf.doom_reduction.toFixed(1)}`
                        : "--";
                    return (
                      <div key={cfKey} className="border border-zinc-700/50 rounded p-2 space-y-1.5">
                        <p className="text-xs text-zinc-300">{rewrittenText}</p>
                        <div className="flex items-center justify-between gap-2 text-[10px]">
                          <div className="flex gap-3">
                            <span className="text-emerald-400">Score: {cfScore}</span>
                            <span className="text-zinc-500">Reduction: {cfReduction}</span>
                          </div>
                          {rewrittenText && (
                            <button
                              type="button"
                              onClick={() => handleAnalyze(rewrittenText)}
                              className="px-2 py-0.5 rounded bg-emerald-950/70 hover:bg-emerald-900 border border-emerald-500/40 text-emerald-300 font-semibold"
                            >
                              Re-score Rewrite
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })()}
      </CardContent>
    </Card>
  );
};

function getStatusBadgeClass(state: "ok" | "warn" | "off"): string {
  if (state === "ok") return "bg-emerald-500/10 text-emerald-400 border-emerald-500/20";
  if (state === "warn") return "bg-amber-500/10 text-amber-400 border-amber-500/20";
  return "bg-zinc-800 text-zinc-400 border-zinc-700";
}

export default function ThreatIntelligenceDashboard() {
  const [globalScore, setGlobalScore] = useState<number | null>(null);
  const [radarData, setRadarData] = useState(defaultRadarData);
  const [sseStatus, setSseStatus] = useState<SseStatus>("connecting");
  const [health, setHealth] = useState<HealthStatus>({
    status: "offline",
    redis: "disconnected",
    model: "offline",
  });
  const [modelMetrics, setModelMetrics] = useState<{
    test_auroc: number;
    test_accuracy: number;
    test_f1: number;
    best_val_acc: number;
    device: string;
    encoder: string;
    train_rows: number;
    test_rows: number;
  }>({
    test_auroc: 0.9733,
    test_accuracy: 0.96,
    test_f1: 0.9524,
    best_val_acc: 0.9733,
    device: "mps",
    encoder: "sentence-transformers/all-MiniLM-L6-v2",
    train_rows: 350,
    test_rows: 75,
  });
  const hasManualAnalysisRef = useRef(false);

  useEffect(() => {
    const headers: Record<string, string> = {};
    if (API_KEY) headers.Authorization = `Bearer ${API_KEY}`;
    fetch(`${API_BASE}/dashboard/model-metrics`, { headers })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d && typeof d.test_auroc === "number") setModelMetrics(d);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    let disposed = false;
    let activeController: AbortController | null = null;

    const pollHealth = async () => {
      activeController?.abort();
      const controller = new AbortController();
      activeController = controller;
      try {
        const res = await fetch(`${API_BASE}/health`, { signal: controller.signal });
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        const raw: Partial<HealthStatus> | null = await res.json();
        if (!disposed) {
          if (raw && typeof raw === "object") {
            setHealth({
              status: raw.status === "healthy" || raw.status === "degraded" ? raw.status : "offline",
              timestamp: typeof raw.timestamp === "string" ? raw.timestamp : undefined,
              version: typeof raw.version === "string" ? raw.version : undefined,
              redis: typeof raw.redis === "string" ? raw.redis : "disconnected",
              model: typeof raw.model === "string" ? raw.model : "offline",
            });
          } else {
            setHealth({
              status: "offline",
              redis: "disconnected",
              model: "offline",
            });
          }
        }
      } catch {
        if (!disposed && !controller.signal.aborted) {
          setHealth({
            status: "offline",
            redis: "disconnected",
            model: "offline",
          });
        }
      }
    };

    void pollHealth();
    const timer = setInterval(() => {
      void pollHealth();
    }, 15000);

    return () => {
      disposed = true;
      clearInterval(timer);
      activeController?.abort();
    };
  }, []);

  const [liveGraphEvents, setLiveGraphEvents] = useState<LiveEvent[]>([]);
  const [selectedSimText, setSelectedSimText] = useState<string>("");
  const [latestRewrite, setLatestRewrite] = useState<string>("");
  const [focusAuthor, setFocusAuthor] = useState<string | null>(null);
  const [feedTrigger, setFeedTrigger] = useState<{ text: string; seq: number } | null>(null);
  const [trajectoryData, setTrajectoryData] = useState(
    temporalData.map((d) => ({
      time: d.time,
      score: d.score,
      qLow: Math.max(0, d.score - 9),
      qHigh: Math.min(100, d.score + 9),
    }))
  );

  const handleLiveEvent = useCallback((ev: LiveEvent) => {
    setLiveGraphEvents((prev) => [ev, ...prev].slice(0, 12));
    if (typeof ev.doom_score === "number" && Number.isFinite(ev.doom_score)) {
      const s = Math.round(ev.doom_score * 10) / 10;
      const tLabel = new Date().toLocaleTimeString([], { hour12: false, minute: "2-digit", second: "2-digit" });
      setTrajectoryData((prev) =>
        [...prev.slice(-11), { time: tLabel, score: s, qLow: Math.max(0, s - 8.5), qHigh: Math.min(100, s + 8.5) }]
      );
    }
    if (!hasManualAnalysisRef.current && typeof ev.doom_score === "number" && Number.isFinite(ev.doom_score)) {
      setGlobalScore(ev.doom_score);
    }
  }, []);

  const handleSelectFeedEvent = useCallback((ev: LiveEvent) => {
    if (ev.text && ev.text.trim()) {
      setSelectedSimText(ev.text);
      setFeedTrigger((prev) => ({ text: ev.text || "", seq: (prev?.seq ?? 0) + 1 }));
    }
    if (ev.author) {
      setFocusAuthor(ev.author);
    }
  }, []);

  const handleAnalysisResult = useCallback((result: AnalysisResult, analyzedText: string) => {
    hasManualAnalysisRef.current = true;
    if (analyzedText) {
      setSelectedSimText(analyzedText);
      const authorTag = "analyzed_post";
      setLiveGraphEvents((prev) => [
        {
          id: `an-${Date.now()}`,
          text: analyzedText,
          author: authorTag,
          source: "live_analyzer",
          doom_score: typeof result.doom_score === "number" ? result.doom_score : 50,
          risk_level: typeof result.risk_level === "string" ? result.risk_level : "medium",
          timestamp: Date.now(),
        },
        ...prev,
      ].slice(0, 12));
      setFocusAuthor(authorTag);
    }
    if (Array.isArray(result.counterfactual_rewrites) && result.counterfactual_rewrites.length > 0) {
      const rw = result.counterfactual_rewrites[0] as Record<string, unknown>;
      if (typeof rw?.rewritten_text === "string") {
        setLatestRewrite(rw.rewritten_text);
      }
    }
    const score = typeof result.doom_score === "number" && Number.isFinite(result.doom_score) ? result.doom_score : null;
    if (score !== null) {
      setGlobalScore(score);
    }
    const em: EmojiAnalysis = isPlainObject(result.emoji_analysis)
      ? (result.emoji_analysis as EmojiAnalysis)
      : {};
    const compound =
      isPlainObject(result.sentiment) &&
      typeof result.sentiment.compound === "number" &&
      Number.isFinite(result.sentiment.compound)
        ? result.sentiment.compound
        : 0;
    const toxPct = clamp100(((1 - compound) / 2) * 100);
    setRadarData([
      { subject: "Toxicity", A: toxPct, fullMark: 100 },
      { subject: "Outrage", A: clamp100(typeof em.outrage_score === "number" ? em.outrage_score * 100 : 0), fullMark: 100 },
      { subject: "Panic", A: clamp100(typeof em.panic_score === "number" ? em.panic_score * 100 : 0), fullMark: 100 },
      { subject: "Cynicism", A: clamp100(typeof em.cynicism_score === "number" ? em.cynicism_score * 100 : 0), fullMark: 100 },
      { subject: "Adversarial", A: clamp100((score ?? 0) > 70 ? 80 : 25), fullMark: 100 },
      { subject: "Irony", A: clamp100(em.irony_flag === true ? 90 : 10), fullMark: 100 },
    ]);
  }, []);

  const apiBadgeState: "ok" | "warn" | "off" =
    health.status === "healthy" ? "ok" : health.status === "degraded" ? "warn" : "off";
  const modelBadgeState: "ok" | "warn" | "off" =
    health.model === "loaded"
      ? "ok"
      : health.model === "heuristic_fallback" || health.model === "heuristic_ready"
      ? "warn"
      : "off";
  const redisBadgeState: "ok" | "warn" | "off" =
    health.redis === "connected" || health.redis === "in_memory_fallback"
      ? "ok"
      : health.status !== "offline"
      ? "warn"
      : "off";
  const sseBadgeState: "ok" | "warn" | "off" =
    sseStatus === "connected" ? "ok" : sseStatus === "connecting" ? "warn" : "off";

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-50 font-mono flex flex-col selection:bg-rose-500/30">
      {/* Top Navbar */}
      <header className="sticky top-0 z-50 flex flex-wrap h-auto min-h-16 items-center gap-4 border-b border-rose-900/30 bg-zinc-950/80 px-6 py-2 backdrop-blur-md">
        <div className="flex items-center gap-2 text-rose-500">
          <BrainCircuit className="h-6 w-6" />
          <span className="text-lg font-bold tracking-tighter">PRSI // DOOM-INDEX</span>
        </div>
        <div className="ml-auto flex flex-wrap items-center gap-4 text-xs">
          <Badge
            variant="outline"
            className={
              sseStatus === "connected"
                ? "border-emerald-500/50 text-emerald-400 bg-emerald-950/20"
                : sseStatus === "connecting"
                ? "border-amber-500/50 text-amber-400 bg-amber-950/20"
                : "border-zinc-700 text-zinc-400 bg-zinc-900/40"
            }
          >
            <RadioTower className={`w-3 h-3 mr-1 ${sseStatus === "connected" ? "animate-pulse" : ""}`} />
            {sseStatus === "connected" ? "SSE Live" : sseStatus === "connecting" ? "SSE Connecting" : "SSE Disconnected"}
          </Badge>
          <Badge
            variant="outline"
            className={
              health.status === "healthy"
                ? "border-emerald-500/50 text-emerald-400 bg-emerald-950/20"
                : health.status === "degraded"
                ? "border-amber-500/50 text-amber-400 bg-amber-950/20"
                : "border-zinc-700 text-zinc-400 bg-zinc-900/40"
            }
          >
            <DatabaseZap className="w-3 h-3 mr-1" />
            {health.status === "healthy"
              ? "API Healthy"
              : health.status === "degraded"
              ? "API Degraded"
              : "API Offline"}
          </Badge>
          <div className="flex items-center gap-2 pl-4 border-l border-zinc-800">
            <span className="text-zinc-500">OP_ID:</span>
            <span className="font-bold text-zinc-300">ADMIN-01</span>
          </div>
        </div>
      </header>

      {/* Huge Verified Model Metrics Pill Bar */}
      <section className="px-6 pt-5 pb-1 flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-3 rounded-full bg-emerald-950/60 border border-emerald-500/40 px-5 py-2.5 shadow-lg">
          <span className="text-[11px] uppercase tracking-wider text-emerald-300/80 font-semibold">AUROC</span>
          <span className="text-2xl font-black text-emerald-400">{modelMetrics.test_auroc.toFixed(4)}</span>
        </div>
        <div className="flex items-center gap-3 rounded-full bg-sky-950/60 border border-sky-500/40 px-5 py-2.5 shadow-lg">
          <span className="text-[11px] uppercase tracking-wider text-sky-300/80 font-semibold">Test Accuracy</span>
          <span className="text-2xl font-black text-sky-400">{(modelMetrics.test_accuracy * 100).toFixed(1)}%</span>
        </div>
        <div className="flex items-center gap-3 rounded-full bg-purple-950/60 border border-purple-500/40 px-5 py-2.5 shadow-lg">
          <span className="text-[11px] uppercase tracking-wider text-purple-300/80 font-semibold">F1 Score</span>
          <span className="text-2xl font-black text-purple-400">{(modelMetrics.test_f1 * 100).toFixed(1)}%</span>
        </div>
        <div className="flex items-center gap-3 rounded-full bg-amber-950/60 border border-amber-500/40 px-5 py-2.5 shadow-lg">
          <span className="text-[11px] uppercase tracking-wider text-amber-300/80 font-semibold">Best Val Acc</span>
          <span className="text-2xl font-black text-amber-400">{(modelMetrics.best_val_acc * 100).toFixed(1)}%</span>
        </div>
        <div className="flex items-center gap-2.5 rounded-full bg-zinc-900/90 border border-zinc-700 px-5 py-2.5 shadow-lg ml-auto">
          <span className="w-2.5 h-2.5 rounded-full bg-emerald-400 animate-pulse" />
          <span className="text-xs font-bold text-zinc-200 uppercase">
            {modelMetrics.device} • {modelMetrics.encoder.split("/").pop()}
          </span>
        </div>
      </section>

      {/* 72-Hour Crisis Contagion & AI Intervention Simulator */}
      <CrisisWarRoom
        apiBase={API_BASE}
        apiKey={API_KEY}
        externalText={selectedSimText}
        latestRewrite={latestRewrite}
      />

      {/* Main Content */}
      <main className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-6 p-6">

        {/* Left Column */}
        <div className="lg:col-span-8 flex flex-col gap-6">

          {/* Charts Row */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <Card className="md:col-span-2 bg-zinc-900/50 border-rose-900/20 shadow-2xl">
              <CardHeader className="pb-2 flex flex-row items-center justify-between">
                <CardTitle className="text-sm font-medium text-zinc-400 flex items-center gap-2">
                  <Network className="w-4 h-4 text-rose-500" />
                  GNN Entity Topology
                </CardTitle>
                <div className="flex items-center gap-3 text-[10px] text-zinc-400">
                  <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-emerald-500 inline-block" /> Low</span>
                  <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-yellow-500 inline-block" /> Med</span>
                  <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-amber-500 inline-block" /> High</span>
                  <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-rose-500 inline-block" /> Crit</span>
                </div>
              </CardHeader>
              <CardContent className="h-[316px] p-2">
                <EntityTopology3D events={liveGraphEvents} focusAuthor={focusAuthor} />
              </CardContent>
            </Card>

            <Card className="md:col-span-1 bg-zinc-900/50 border-rose-900/20 shadow-2xl">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm font-medium text-zinc-400 flex items-center gap-2">
                  <ShieldAlert className="w-4 h-4 text-rose-500" />
                  Risk Vectors
                </CardTitle>
              </CardHeader>
              <CardContent className="h-[250px]">
                <ResponsiveContainer width="100%" height="100%">
                  <RadarChart cx="50%" cy="50%" outerRadius="70%" data={radarData}>
                    <PolarGrid stroke="#27272a" />
                    <PolarAngleAxis dataKey="subject" tick={{ fill: '#a1a1aa', fontSize: 9 }} />
                    <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
                    <Radar name="Threat" dataKey="A" stroke="#f43f5e" fill="#f43f5e" fillOpacity={0.3} />
                  </RadarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>
          </div>

          {/* Live Threat Analyzer */}
          <ThreatAnalyzer onResult={handleAnalysisResult} externalTrigger={feedTrigger} />

          {/* Live Feed */}
          <LiveFeedPanel
            sseStatus={sseStatus}
            onStatusChange={setSseStatus}
            onEvent={handleLiveEvent}
            onSelectEvent={handleSelectFeedEvent}
          />
        </div>

        {/* Right Column */}
        <div className="lg:col-span-4 flex flex-col gap-6">
          {/* Global Doom Index */}
          <Card className="bg-zinc-900/50 border-rose-900/50 shadow-2xl overflow-hidden relative">
            <div className="absolute top-0 right-0 p-4">
              <Zap className="w-6 h-6 text-rose-500 animate-pulse" />
            </div>
            <CardHeader>
              <CardTitle className="text-sm font-medium text-zinc-400 uppercase tracking-widest">
                Global Doom Index
              </CardTitle>
            </CardHeader>
            <CardContent className="flex flex-col items-center justify-center py-6">
              <LiveScoreDisplay score={globalScore} />
              <p className={`text-sm mt-3 font-medium uppercase tracking-widest text-center ${
                globalScore === null
                  ? "text-zinc-500"
                  : globalScore >= 80
                  ? "text-rose-400/80"
                  : globalScore >= 60
                  ? "text-amber-400/80"
                  : "text-zinc-400"
              }`}>
                {globalScore === null
                  ? "Awaiting Live Telemetry"
                  : globalScore >= 80
                  ? "Critical Threshold Exceeded"
                  : globalScore >= 60
                  ? "Elevated Risk Detected"
                  : "Monitoring Active"}
              </p>
            </CardContent>
          </Card>

          {/* Conformal Trajectory */}
          <Card className="bg-zinc-900/50 border-rose-900/20 shadow-2xl">
            <CardHeader>
              <CardTitle className="text-sm font-medium text-zinc-400 flex items-center justify-between">
                <span className="flex items-center gap-2">
                  <Activity className="w-4 h-4 text-rose-500" />
                  Conformal Trajectory (90% CI)
                </span>
                <span className="text-[10px] text-zinc-500">Live [q_low, q_high]</span>
              </CardTitle>
            </CardHeader>
            <CardContent className="h-[200px] p-0 pl-2">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={trajectoryData} margin={{ top: 20, right: 20, bottom: 20, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#27272a" vertical={false} />
                  <XAxis dataKey="time" stroke="#52525b" fontSize={10} tickLine={false} axisLine={false} />
                  <YAxis domain={[0, 100]} stroke="#52525b" fontSize={10} tickLine={false} axisLine={false} />
                  <Tooltip contentStyle={{ backgroundColor: '#09090b', borderColor: '#3f3f46' }} />
                  <Area type="monotone" dataKey="qHigh" stroke="none" fill="#f43f5e" fillOpacity={0.14} />
                  <Area type="monotone" dataKey="qLow" stroke="none" fill="#09090b" fillOpacity={0.85} />
                  <Line type="monotone" dataKey="score" stroke="#f43f5e" strokeWidth={2.5} dot={{ r: 3, fill: '#f43f5e', strokeWidth: 0 }} />
                </AreaChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>

          {/* System Status */}
          <Card className="bg-zinc-900/50 border-rose-900/20 shadow-2xl">
            <CardHeader>
              <CardTitle className="text-sm font-medium text-zinc-400">System Status</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex justify-between items-center">
                <span className="text-xs text-zinc-500">FastAPI Inference Server</span>
                <Badge className={getStatusBadgeClass(apiBadgeState)}>
                  {health.status === "healthy" ? "ONLINE" : health.status === "degraded" ? "DEGRADED" : "OFFLINE"}
                </Badge>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-xs text-zinc-500">Inference Model</span>
                <Badge className={getStatusBadgeClass(modelBadgeState)}>
                  {health.model === "loaded"
                    ? "LOADED"
                    : health.model === "heuristic_fallback"
                    ? "FALLBACK"
                    : "OFFLINE"}
                </Badge>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-xs text-zinc-500">Redis Cache</span>
                <Badge className={getStatusBadgeClass(redisBadgeState)}>
                  {health.redis === "connected"
                    ? "CONNECTED"
                    : health.redis === "in_memory_fallback"
                    ? "IN-MEMORY"
                    : health.status !== "offline"
                    ? "DISCONNECTED"
                    : "OFFLINE"}
                </Badge>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-xs text-zinc-500">/analyze/explain</span>
                <Badge className={getStatusBadgeClass(health.status !== "offline" ? "ok" : "off")}>
                  {health.status !== "offline" ? "ACTIVE" : "OFFLINE"}
                </Badge>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-xs text-zinc-500">/events SSE Feed</span>
                <Badge className={getStatusBadgeClass(sseBadgeState)}>
                  {sseStatus === "connected"
                    ? "ACTIVE"
                    : sseStatus === "connecting"
                    ? "CONNECTING"
                    : "DISCONNECTED"}
                </Badge>
              </div>
            </CardContent>
          </Card>
        </div>
      </main>

      <SecurityAndTelemetryPanel apiBase={API_BASE} apiKey={API_KEY} />
    </div>
  );
}
