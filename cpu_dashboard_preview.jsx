import { useState, useEffect, useRef } from "react";
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, ReferenceLine, AreaChart, Area } from "recharts";

// ─── Simulate streaming telemetry ───────────────────────────────────────────
function generatePoint(i, prev) {
  const base = prev?.cpu ?? 35;
  const spike = (i > 20 && i < 28) || (i > 50 && i < 55);
  const cpu = spike
    ? Math.min(98, base + Math.random() * 18)
    : Math.max(5, base + (Math.random() - 0.5) * 12);
  const mem = Math.max(20, Math.min(95, (prev?.mem ?? 55) + (Math.random() - 0.5) * 5));
  const risk = spike ? 0.75 + Math.random() * 0.2 : Math.max(0, cpu / 200 + Math.random() * 0.1);
  return {
    t: `${String(Math.floor(i / 60)).padStart(2, "0")}:${String(i % 60).padStart(2, "0")}`,
    cpu: +cpu.toFixed(1),
    mem: +mem.toFixed(1),
    risk: +Math.min(1, risk).toFixed(3),
    freq: +(3200 + (Math.random() - 0.5) * 400).toFixed(0),
    procs: Math.floor(180 + Math.random() * 120),
  };
}

function getRiskLevel(r) {
  if (r >= 0.6) return { label: "HIGH", color: "#ef4444", bg: "rgba(239,68,68,0.12)", pulse: true };
  if (r >= 0.3) return { label: "MEDIUM", color: "#f59e0b", bg: "rgba(245,158,11,0.10)", pulse: false };
  return { label: "LOW", color: "#22c55e", bg: "rgba(34,197,94,0.10)", pulse: false };
}

// ─── Components ──────────────────────────────────────────────────────────────

function StatCard({ label, value, unit, color, sub }) {
  return (
    <div style={{
      background: "rgba(255,255,255,0.03)",
      border: "1px solid rgba(255,255,255,0.07)",
      borderRadius: 12,
      padding: "18px 20px",
      display: "flex",
      flexDirection: "column",
      gap: 4,
    }}>
      <span style={{ fontSize: 11, color: "#64748b", letterSpacing: "0.08em", textTransform: "uppercase", fontFamily: "monospace" }}>{label}</span>
      <span style={{ fontSize: 28, fontWeight: 700, color, fontVariantNumeric: "tabular-nums", fontFamily: "'DM Mono', monospace" }}>
        {value}<span style={{ fontSize: 14, fontWeight: 400, color: "#475569", marginLeft: 3 }}>{unit}</span>
      </span>
      {sub && <span style={{ fontSize: 11, color: "#475569" }}>{sub}</span>}
    </div>
  );
}

function RiskBadge({ risk }) {
  const { label, color, bg, pulse } = getRiskLevel(risk);
  return (
    <div style={{
      display: "inline-flex",
      alignItems: "center",
      gap: 8,
      background: bg,
      border: `1px solid ${color}44`,
      borderRadius: 999,
      padding: "6px 16px",
    }}>
      <span style={{
        width: 8, height: 8,
        borderRadius: "50%",
        background: color,
        boxShadow: pulse ? `0 0 0 4px ${color}33` : "none",
        animation: pulse ? "ping 1.2s infinite" : "none",
        display: "inline-block",
      }} />
      <span style={{ fontSize: 12, fontWeight: 700, color, letterSpacing: "0.1em", fontFamily: "monospace" }}>
        MAINTENANCE RISK: {label}
      </span>
    </div>
  );
}

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null;
  return (
    <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8, padding: "10px 14px" }}>
      <p style={{ color: "#94a3b8", fontSize: 11, marginBottom: 4 }}>{label}</p>
      {payload.map(p => (
        <p key={p.name} style={{ color: p.color, fontSize: 13, margin: "2px 0", fontFamily: "monospace" }}>
          {p.name}: {p.value}
        </p>
      ))}
    </div>
  );
};

// ─── Main Dashboard ──────────────────────────────────────────────────────────

export default function App() {
  const [data, setData] = useState(() => {
    const init = [];
    let prev = null;
    for (let i = 0; i < 30; i++) { const p = generatePoint(i, prev); init.push(p); prev = p; }
    return init;
  });
  const [tick, setTick] = useState(30);
  const [alerts, setAlerts] = useState([]);
  const alertRef = useRef([]);

  useEffect(() => {
    const id = setInterval(() => {
      setData(prev => {
        const next = generatePoint(tick, prev[prev.length - 1]);
        const updated = [...prev.slice(-59), next];
        if (next.risk >= 0.6) {
          const msg = `⚠ HIGH RISK at ${next.t} — CPU ${next.cpu}% | Risk score ${next.risk}`;
          alertRef.current = [{ id: Date.now(), msg }, ...alertRef.current.slice(0, 4)];
          setAlerts([...alertRef.current]);
        }
        return updated;
      });
      setTick(t => t + 1);
    }, 1200);
    return () => clearInterval(id);
  }, [tick]);

  const latest = data[data.length - 1];
  const { color: riskColor } = getRiskLevel(latest.risk);

  return (
    <div style={{
      minHeight: "100vh",
      background: "#070b14",
      color: "#e2e8f0",
      fontFamily: "'Inter', sans-serif",
      padding: "28px 32px",
    }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@400;500;600;700&display=swap');
        @keyframes ping { 0%,100%{box-shadow:0 0 0 0 rgba(239,68,68,0.4)} 50%{box-shadow:0 0 0 8px rgba(239,68,68,0)} }
        ::-webkit-scrollbar { width: 4px; } ::-webkit-scrollbar-track { background: #0f172a; } ::-webkit-scrollbar-thumb { background: #1e293b; border-radius: 4px; }
      `}</style>

      {/* Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 28 }}>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 6 }}>
            <span style={{ fontSize: 10, fontFamily: "monospace", color: "#3b82f6", letterSpacing: "0.15em", background: "rgba(59,130,246,0.1)", border: "1px solid rgba(59,130,246,0.2)", borderRadius: 4, padding: "2px 8px" }}>PREDICTIVE MAINTENANCE</span>
            <span style={{ fontSize: 10, fontFamily: "monospace", color: "#22c55e" }}>● LIVE</span>
          </div>
          <h1 style={{ fontSize: 22, fontWeight: 700, color: "#f1f5f9", margin: 0 }}>CPU Health Monitor</h1>
          <p style={{ fontSize: 13, color: "#475569", margin: "4px 0 0" }}>AI-powered anomaly detection · hotswap readiness tracker</p>
        </div>
        <RiskBadge risk={latest.risk} />
      </div>

      {/* Stat Cards */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 14, marginBottom: 24 }}>
        <StatCard label="CPU Usage" value={latest.cpu} unit="%" color={latest.cpu > 80 ? "#ef4444" : latest.cpu > 60 ? "#f59e0b" : "#22c55e"} sub={`Freq: ${latest.freq} MHz`} />
        <StatCard label="Memory" value={latest.mem} unit="%" color={latest.mem > 85 ? "#ef4444" : "#60a5fa"} sub="Virtual memory" />
        <StatCard label="Risk Score" value={(latest.risk * 100).toFixed(1)} unit="%" color={riskColor} sub="Isolation Forest" />
        <StatCard label="Processes" value={latest.procs} unit="" color="#a78bfa" sub="Active PIDs" />
      </div>

      {/* Charts */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginBottom: 20 }}>
        {/* CPU Chart */}
        <div style={{ background: "rgba(255,255,255,0.02)", border: "1px solid rgba(255,255,255,0.06)", borderRadius: 12, padding: "18px 20px" }}>
          <p style={{ fontSize: 12, color: "#64748b", fontFamily: "monospace", marginBottom: 14, letterSpacing: "0.06em" }}>CPU % OVER TIME</p>
          <ResponsiveContainer width="100%" height={180}>
            <AreaChart data={data}>
              <defs>
                <linearGradient id="cpuGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#3b82f6" stopOpacity={0.3} />
                  <stop offset="100%" stopColor="#3b82f6" stopOpacity={0} />
                </linearGradient>
              </defs>
              <XAxis dataKey="t" tick={{ fill: "#334155", fontSize: 10 }} tickLine={false} interval={9} />
              <YAxis domain={[0, 100]} tick={{ fill: "#334155", fontSize: 10 }} tickLine={false} axisLine={false} />
              <Tooltip content={<CustomTooltip />} />
              <ReferenceLine y={80} stroke="#ef444444" strokeDasharray="4 3" />
              <Area dataKey="cpu" stroke="#3b82f6" strokeWidth={2} fill="url(#cpuGrad)" dot={false} name="CPU %" />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        {/* Risk Score Chart */}
        <div style={{ background: "rgba(255,255,255,0.02)", border: "1px solid rgba(255,255,255,0.06)", borderRadius: 12, padding: "18px 20px" }}>
          <p style={{ fontSize: 12, color: "#64748b", fontFamily: "monospace", marginBottom: 14, letterSpacing: "0.06em" }}>ANOMALY RISK SCORE</p>
          <ResponsiveContainer width="100%" height={180}>
            <AreaChart data={data}>
              <defs>
                <linearGradient id="riskGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#f59e0b" stopOpacity={0.35} />
                  <stop offset="100%" stopColor="#f59e0b" stopOpacity={0} />
                </linearGradient>
              </defs>
              <XAxis dataKey="t" tick={{ fill: "#334155", fontSize: 10 }} tickLine={false} interval={9} />
              <YAxis domain={[0, 1]} tick={{ fill: "#334155", fontSize: 10 }} tickLine={false} axisLine={false} />
              <Tooltip content={<CustomTooltip />} />
              <ReferenceLine y={0.6} stroke="#ef444455" strokeDasharray="4 3" label={{ value: "High", fill: "#ef4444", fontSize: 10 }} />
              <ReferenceLine y={0.3} stroke="#f59e0b44" strokeDasharray="4 3" />
              <Area dataKey="risk" stroke="#f59e0b" strokeWidth={2} fill="url(#riskGrad)" dot={false} name="Risk" />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Alert Feed */}
      <div style={{ background: "rgba(255,255,255,0.02)", border: "1px solid rgba(255,255,255,0.06)", borderRadius: 12, padding: "18px 20px" }}>
        <p style={{ fontSize: 12, color: "#64748b", fontFamily: "monospace", marginBottom: 12, letterSpacing: "0.06em" }}>ALERT FEED</p>
        {alerts.length === 0 ? (
          <p style={{ fontSize: 13, color: "#334155", fontFamily: "monospace" }}>No high-risk events detected yet.</p>
        ) : alerts.map(a => (
          <div key={a.id} style={{
            fontSize: 12, fontFamily: "monospace", color: "#fca5a5",
            background: "rgba(239,68,68,0.05)", border: "1px solid rgba(239,68,68,0.15)",
            borderRadius: 6, padding: "8px 12px", marginBottom: 6,
          }}>{a.msg}</div>
        ))}
      </div>

      <p style={{ fontSize: 11, color: "#1e293b", textAlign: "center", marginTop: 20, fontFamily: "monospace" }}>
        CPU Predictive Maintenance · Industrial AI Portfolio Project · Raymond
      </p>
    </div>
  );
}
