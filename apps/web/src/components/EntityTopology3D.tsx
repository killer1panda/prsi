"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { RotateCcw, ZoomIn, ZoomOut, Pause, Play, X } from "lucide-react";

export interface TopologyEventInput {
  id?: number | string;
  text?: string;
  author?: string;
  source?: string;
  doom_score?: number;
  risk_level?: string;
  timestamp?: number;
}

type NodeKind = "hub" | "user" | "post";

interface GraphNode3D {
  id: string;
  label: string;
  kind: NodeKind;
  x: number;
  y: number;
  z: number;
  score: number;
  risk: string;
  detail: string;
  source?: string;
}

interface GraphEdge3D {
  source: string;
  target: string;
  relation: string;
  weight: number;
}

interface ProjectedNode {
  node: GraphNode3D;
  sx: number;
  sy: number;
  scale: number;
  depth: number;
  radius: number;
}

function getRiskColor(score: number): string {
  if (score >= 80) return "#f43f5e";
  if (score >= 60) return "#f59e0b";
  if (score >= 40) return "#eab308";
  return "#10b981";
}

function getRiskLabel(score: number): string {
  if (score >= 80) return "CRITICAL";
  if (score >= 60) return "HIGH";
  if (score >= 40) return "MEDIUM";
  return "LOW";
}

const SEED_POSTS: TopologyEventInput[] = [
  {
    id: "seed-1",
    author: "civic_watch",
    source: "reddit.com/r/technology",
    doom_score: 82,
    risk_level: "critical",
    text: "The lies keep piling up. When will there be accountability?",
  },
  {
    id: "seed-2",
    author: "dev_alex",
    source: "synthetic_generator",
    doom_score: 6,
    risk_level: "low",
    text: "Excited to announce our partnership — big things coming!",
  },
  {
    id: "seed-3",
    author: "signal_99",
    source: "reddit.com/r/news",
    doom_score: 94,
    risk_level: "critical",
    text: "Absolutely disgusting behavior from someone who claims to be a leader.",
  },
  {
    id: "seed-4",
    author: "policy_desk",
    source: "reddit.com/r/policy",
    doom_score: 12,
    risk_level: "low",
    text: "Some interesting thoughts on the regulatory changes proposed this quarter.",
  },
  {
    id: "seed-5",
    author: "boycott_tracker",
    source: "synthetic_generator",
    doom_score: 68,
    risk_level: "high",
    text: "WAKE UP PEOPLE!!! The system is rigged and nobody cares!!!",
  },
  {
    id: "seed-6",
    author: "brand_pulse",
    source: "synthetic_generator",
    doom_score: 48,
    risk_level: "medium",
    text: "Mixed reaction to the overnight pricing update across forums.",
  },
];

function buildGraphData(events: TopologyEventInput[]): {
  nodes: GraphNode3D[];
  edges: GraphEdge3D[];
} {
  const hubs: GraphNode3D[] = [
    {
      id: "hub:core",
      label: "PRSI-CORE",
      kind: "hub",
      x: 0,
      y: 0,
      z: 0,
      score: 52,
      risk: "MEDIUM",
      detail: "Central GNN + Conformal Aggregation Hub",
    },
    {
      id: "hub:cascade",
      label: "Outrage Cascade",
      kind: "hub",
      x: 95,
      y: -45,
      z: 55,
      score: 86,
      risk: "CRITICAL",
      detail: "High-virality outrage & boycott amplification cluster",
    },
    {
      id: "hub:reddit",
      label: "Reddit Discourse",
      kind: "hub",
      x: -95,
      y: -35,
      z: -45,
      score: 46,
      risk: "MEDIUM",
      detail: "Live Reddit thread ingestion subgraph",
    },
    {
      id: "hub:positive",
      label: "Benign / Positive",
      kind: "hub",
      x: -20,
      y: 85,
      z: 65,
      score: 14,
      risk: "LOW",
      detail: "Low-risk neutral & positive community discourse",
    },
  ];

  const edges: GraphEdge3D[] = [
    { source: "hub:core", target: "hub:cascade", relation: "monitors", weight: 2 },
    { source: "hub:core", target: "hub:reddit", relation: "ingests", weight: 2 },
    { source: "hub:core", target: "hub:positive", relation: "baselines", weight: 1.5 },
  ];

  const items = events.length > 0 ? events.slice(0, 10) : SEED_POSTS;
  const userNodes = new Map<string, GraphNode3D>();
  const postNodes: GraphNode3D[] = [];

  items.forEach((ev, idx) => {
    const score = typeof ev.doom_score === "number" ? ev.doom_score : 50;
    const risk = (ev.risk_level || getRiskLabel(score)).toUpperCase();
    const author = (ev.author || `user_${1000 + idx}`).trim();
    const userId = `user:${author}`;
    const postId = `post:${ev.id ?? idx}-${idx}`;

    const theta = (idx / Math.max(1, items.length)) * Math.PI * 2;
    const phi = ((idx % 3) - 1) * 0.55;
    const uRadius = 125;

    if (!userNodes.has(userId)) {
      userNodes.set(userId, {
        id: userId,
        label: `@${author.slice(0, 14)}`,
        kind: "user",
        x: Math.cos(theta) * Math.cos(phi) * uRadius,
        y: Math.sin(phi) * uRadius * 0.8,
        z: Math.sin(theta) * Math.cos(phi) * uRadius,
        score,
        risk,
        detail: `Author node from ${ev.source || "stream"}`,
        source: ev.source,
      });
    } else {
      const existing = userNodes.get(userId)!;
      existing.score = Math.max(existing.score, score);
      existing.risk = getRiskLabel(existing.score);
    }

    const pRadius = 175;
    const pTheta = theta + 0.28;
    const pPhi = phi + (idx % 2 === 0 ? 0.25 : -0.25);
    postNodes.push({
      id: postId,
      label: (ev.text || "Post").slice(0, 22) + ((ev.text || "").length > 22 ? "..." : ""),
      kind: "post",
      x: Math.cos(pTheta) * Math.cos(pPhi) * pRadius,
      y: Math.sin(pPhi) * pRadius * 0.75,
      z: Math.sin(pTheta) * Math.cos(pPhi) * pRadius,
      score,
      risk,
      detail: ev.text || "No post content",
      source: ev.source,
    });

    edges.push({
      source: userId,
      target: postId,
      relation: "authored",
      weight: 1.5,
    });

    const targetHub =
      score >= 60
        ? "hub:cascade"
        : (ev.source || "").includes("reddit")
        ? "hub:reddit"
        : "hub:positive";

    edges.push({
      source: postId,
      target: targetHub,
      relation: score >= 60 ? "amplifies" : "classified_in",
      weight: score >= 60 ? 1.8 : 1.0,
    });
  });

  // Connect co-occurring users in similar risk tiers to show user-to-user interaction edges
  const userArr = Array.from(userNodes.values());
  for (let i = 0; i < userArr.length; i++) {
    const next = userArr[(i + 1) % userArr.length];
    if (userArr.length > 1 && Math.abs(userArr[i].score - next.score) < 35) {
      edges.push({
        source: userArr[i].id,
        target: next.id,
        relation: "co-engages",
        weight: 0.9,
      });
    }
  }

  return {
    nodes: [...hubs, ...userArr, ...postNodes],
    edges,
  };
}

export function EntityTopology3D({
  events,
  focusAuthor,
}: {
  events: TopologyEventInput[];
  focusAuthor?: string | null;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [mounted, setMounted] = useState(false);
  const [autoRotate, setAutoRotate] = useState(true);
  const [zoom, setZoom] = useState(1.0);
  const [selectedId, setSelectedId] = useState<string | null>("hub:core");
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const rotationRef = useRef({ yaw: 0.45, pitch: 0.28 });
  const dragRef = useRef<{ active: boolean; x: number; y: number; moved: boolean }>({
    active: false,
    x: 0,
    y: 0,
    moved: false,
  });
  const projectedRef = useRef<ProjectedNode[]>([]);

  useEffect(() => {
    setMounted(true);
  }, []);

  const graph = useMemo(() => buildGraphData(events), [events]);

  useEffect(() => {
    if (!focusAuthor) return;
    const match = graph.nodes.find(
      (n) => n.id === `user:${focusAuthor}` || n.label.toLowerCase().includes(focusAuthor.toLowerCase())
    );
    if (match) {
      setSelectedId(match.id);
    }
  }, [focusAuthor, graph.nodes]);

  const selectedNode = useMemo(
    () => graph.nodes.find((n) => n.id === selectedId) || null,
    [graph.nodes, selectedId]
  );

  const connectedItems = useMemo(() => {
    if (!selectedNode) return [];
    const out: Array<{ node: GraphNode3D; relation: string }> = [];
    for (const edge of graph.edges) {
      if (edge.source === selectedNode.id) {
        const target = graph.nodes.find((n) => n.id === edge.target);
        if (target) out.push({ node: target, relation: edge.relation });
      } else if (edge.target === selectedNode.id) {
        const src = graph.nodes.find((n) => n.id === edge.source);
        if (src) out.push({ node: src, relation: edge.relation });
      }
    }
    return out;
  }, [graph.edges, graph.nodes, selectedNode]);

  useEffect(() => {
    if (!mounted) return;
    let rafId = 0;

    const render = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const targetW = Math.round(rect.width * dpr);
        const targetH = Math.round(rect.height * dpr);
        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW;
          canvas.height = targetH;
        }
      }

      const width = rect.width || 600;
      const height = rect.height || 300;
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      if (autoRotate && !dragRef.current.active) {
        rotationRef.current.yaw += 0.004;
      }

      const { yaw, pitch } = rotationRef.current;
      const cosY = Math.cos(yaw);
      const sinY = Math.sin(yaw);
      const cosP = Math.cos(pitch);
      const sinP = Math.sin(pitch);
      const fov = 460 * zoom;
      const camDist = 420;

      const projMap = new Map<string, ProjectedNode>();
      const projectedList: ProjectedNode[] = graph.nodes.map((node) => {
        // Rotate around Y (yaw) then X (pitch)
        const x1 = node.x * cosY - node.z * sinY;
        const z1 = node.x * sinY + node.z * cosY;
        const y2 = node.y * cosP - z1 * sinP;
        const z2 = node.y * sinP + z1 * cosP;

        const denom = Math.max(80, camDist + z2);
        const scale = fov / denom;
        const sx = width / 2 + x1 * scale;
        const sy = height / 2 + y2 * scale;
        const baseR = node.kind === "hub" ? 11 : node.kind === "user" ? 7.5 : 5.5;
        const item: ProjectedNode = {
          node,
          sx,
          sy,
          scale,
          depth: z2,
          radius: Math.max(3.5, baseR * scale),
        };
        projMap.set(node.id, item);
        return item;
      });

      // Painter's algorithm: draw back-to-front
      projectedList.sort((a, b) => b.depth - a.depth);
      projectedRef.current = projectedList;

      // Draw edges
      for (const edge of graph.edges) {
        const a = projMap.get(edge.source);
        const b = projMap.get(edge.target);
        if (!a || !b) continue;
        const isHighlighted =
          selectedId === edge.source ||
          selectedId === edge.target ||
          hoveredId === edge.source ||
          hoveredId === edge.target;
        const color = getRiskColor(Math.max(a.node.score, b.node.score));

        ctx.beginPath();
        ctx.moveTo(a.sx, a.sy);
        ctx.lineTo(b.sx, b.sy);
        ctx.strokeStyle = color;
        ctx.globalAlpha = isHighlighted ? 0.85 : 0.22;
        ctx.lineWidth = isHighlighted ? 1.8 : 0.9;
        ctx.stroke();
      }
      ctx.globalAlpha = 1;

      // Draw nodes
      for (const p of projectedList) {
        const { node, sx, sy, radius } = p;
        const color = getRiskColor(node.score);
        const isSelected = node.id === selectedId;
        const isHovered = node.id === hoveredId;

        // Glow halo
        ctx.beginPath();
        ctx.arc(sx, sy, radius + (isSelected || isHovered ? 6 : 3), 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.globalAlpha = isSelected || isHovered ? 0.28 : 0.12;
        ctx.fill();
        ctx.globalAlpha = 1;

        // Node body (Hub=hex-ring, User=circle, Post=diamond)
        ctx.beginPath();
        if (node.kind === "post") {
          ctx.moveTo(sx, sy - radius);
          ctx.lineTo(sx + radius, sy);
          ctx.lineTo(sx, sy + radius);
          ctx.lineTo(sx - radius, sy);
          ctx.closePath();
        } else {
          ctx.arc(sx, sy, radius, 0, Math.PI * 2);
        }
        ctx.fillStyle = node.kind === "hub" ? "#18181b" : color;
        ctx.fill();
        ctx.lineWidth = isSelected ? 2.4 : node.kind === "hub" ? 2 : 1.1;
        ctx.strokeStyle = isSelected ? "#ffffff" : color;
        ctx.stroke();

        // Labels for hubs, selected/hovered, or foreground users
        if (node.kind === "hub" || isSelected || isHovered || (node.kind === "user" && p.depth < 40)) {
          ctx.font = `${node.kind === "hub" ? "bold 10px" : "9px"} monospace`;
          ctx.textAlign = "center";
          ctx.fillStyle = isSelected || isHovered ? "#fafafa" : "#a1a1aa";
          ctx.fillText(node.label, sx, sy + radius + 12);
        }
      }

      ctx.restore();
      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, [mounted, graph, autoRotate, zoom, selectedId, hoveredId]);

  const findNodeAt = (clientX: number, clientY: number): ProjectedNode | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    // Search front-to-back (reverse of sorted projectedRef)
    const list = projectedRef.current;
    for (let i = list.length - 1; i >= 0; i--) {
      const p = list[i];
      const dx = p.sx - x;
      const dy = p.sy - y;
      if (dx * dx + dy * dy <= (p.radius + 7) * (p.radius + 7)) {
        return p;
      }
    }
    return null;
  };

  if (!mounted) {
    return <div className="w-full h-[300px] bg-zinc-950/50 rounded-md animate-pulse" />;
  }

  return (
    <div className="relative w-full h-[300px] rounded-md bg-zinc-950/60 border border-zinc-800/80 overflow-hidden">
      <canvas
        ref={canvasRef}
        className="w-full h-full cursor-grab active:cursor-grabbing block"
        onMouseDown={(e) => {
          dragRef.current = { active: true, x: e.clientX, y: e.clientY, moved: false };
        }}
        onMouseMove={(e) => {
          if (dragRef.current.active) {
            const dx = e.clientX - dragRef.current.x;
            const dy = e.clientY - dragRef.current.y;
            if (Math.abs(dx) > 2 || Math.abs(dy) > 2) dragRef.current.moved = true;
            rotationRef.current.yaw += dx * 0.008;
            rotationRef.current.pitch = Math.max(
              -1.2,
              Math.min(1.2, rotationRef.current.pitch + dy * 0.008)
            );
            dragRef.current.x = e.clientX;
            dragRef.current.y = e.clientY;
          } else {
            const hit = findNodeAt(e.clientX, e.clientY);
            setHoveredId(hit ? hit.node.id : null);
          }
        }}
        onMouseUp={(e) => {
          const wasClick = !dragRef.current.moved;
          dragRef.current.active = false;
          if (wasClick) {
            const hit = findNodeAt(e.clientX, e.clientY);
            if (hit) setSelectedId(hit.node.id);
          }
        }}
        onMouseLeave={() => {
          dragRef.current.active = false;
          setHoveredId(null);
        }}
        onWheel={(e) => {
          e.preventDefault();
          setZoom((z) => Math.max(0.6, Math.min(2.0, z - e.deltaY * 0.001)));
        }}
      />

      {/* Controls */}
      <div className="absolute top-2 right-2 flex items-center gap-1 bg-zinc-900/90 border border-zinc-800 rounded px-1.5 py-1">
        <button
          type="button"
          onClick={() => setAutoRotate((v) => !v)}
          className="p-1 text-zinc-400 hover:text-zinc-100"
          title={autoRotate ? "Pause rotation" : "Resume rotation"}
        >
          {autoRotate ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
        </button>
        <button
          type="button"
          onClick={() => setZoom((z) => Math.min(2.0, z + 0.15))}
          className="p-1 text-zinc-400 hover:text-zinc-100"
          title="Zoom in"
        >
          <ZoomIn className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          onClick={() => setZoom((z) => Math.max(0.6, z - 0.15))}
          className="p-1 text-zinc-400 hover:text-zinc-100"
          title="Zoom out"
        >
          <ZoomOut className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          onClick={() => {
            rotationRef.current = { yaw: 0.45, pitch: 0.28 };
            setZoom(1.0);
          }}
          className="p-1 text-zinc-400 hover:text-zinc-100"
          title="Reset camera"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Hint bar */}
      <div className="absolute bottom-2 left-2 text-[10px] text-zinc-500 bg-zinc-950/80 px-2 py-0.5 rounded border border-zinc-800/70">
        Drag to rotate 3D • Scroll to zoom • Click node to inspect connections
      </div>

      {/* Selected Node Inspector */}
      {selectedNode && (
        <div className="absolute bottom-2 right-2 w-64 max-h-44 overflow-y-auto bg-zinc-950/95 border border-zinc-800 rounded p-2.5 text-xs shadow-xl">
          <div className="flex items-start justify-between gap-2 mb-1">
            <div>
              <span className="text-[10px] uppercase tracking-wider text-zinc-500">
                {selectedNode.kind}
              </span>
              <div className="font-semibold text-zinc-100 truncate">{selectedNode.label}</div>
            </div>
            <div className="flex items-center gap-1.5">
              <span
                className="px-1.5 py-0.5 rounded text-[10px] font-bold"
                style={{
                  backgroundColor: `${getRiskColor(selectedNode.score)}22`,
                  color: getRiskColor(selectedNode.score),
                }}
              >
                {Math.round(selectedNode.score)} {selectedNode.risk}
              </span>
              <button
                type="button"
                onClick={() => setSelectedId(null)}
                className="text-zinc-500 hover:text-zinc-200"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
          <p className="text-[11px] text-zinc-400 mb-2 line-clamp-2">{selectedNode.detail}</p>
          {connectedItems.length > 0 && (
            <div className="border-t border-zinc-800 pt-1.5">
              <div className="text-[10px] text-zinc-500 mb-1">
                Connections ({connectedItems.length}):
              </div>
              <div className="flex flex-wrap gap-1">
                {connectedItems.slice(0, 6).map(({ node, relation }, idx) => (
                  <button
                    key={`${node.id}-${idx}`}
                    type="button"
                    onClick={() => setSelectedId(node.id)}
                    className="text-[10px] px-1.5 py-0.5 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-700 text-zinc-300 truncate max-w-[115px]"
                    title={`${relation} → ${node.label}`}
                  >
                    {relation}: {node.label}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
