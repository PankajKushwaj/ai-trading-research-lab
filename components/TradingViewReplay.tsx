"use client";

import React, { useEffect, useRef, useState } from "react";

export interface ReplayCandle {
  t: string;
  o: number;
  h: number;
  l: number;
  c: number;
  v: number;
  sess: string;
  pdh: number | null;
  pdl: number | null;
  sma20: number | null;
  sma80: number | null;
  sup: number | null;
  res: number | null;
  bos_b: boolean;
  bos_s: boolean;
  choch_b: boolean;
  choch_s: boolean;
  sw_b: boolean;
  sw_s: boolean;
  bob_l: number | null;
  bob_h: number | null;
  sob_l: number | null;
  sob_h: number | null;
  bfvg_l: number | null;
  bfvg_h: number | null;
}

export interface ReplayTrade {
  direction: string;
  entry_idx: number;
  exit_idx: number;
  entry_price: number;
  exit_price: number;
  stop_loss: number | null;
  take_profit: number | null;
  net_pnl_usd: number;
  r_multiple: number | null;
  lots: number;
}

interface TradingViewReplayProps {
  candles: ReplayCandle[];
  trade: ReplayTrade | null;
  symbol: string;
  timeframe: string;
  decimals: number;
  showSma?: boolean;
  showSmc?: boolean;
  showSessions?: boolean;
  showPdhPdl?: boolean;
  startPreEntry?: boolean;
}

export default function TradingViewReplay({
  candles,
  trade,
  symbol,
  timeframe,
  decimals,
  showSma = true,
  showSmc = true,
  showSessions = true,
  showPdhPdl = true,
  startPreEntry = true,
}: TradingViewReplayProps) {
  const n = candles.length;
  const initialCursor =
    trade && startPreEntry ? Math.max(5, Math.min(n, trade.entry_idx - 4)) : n;

  const [cursor, setCursor] = useState<number>(initialCursor);
  const [playing, setPlaying] = useState(false);
  const [speedMs, setSpeedMs] = useState(750);
  const [cutMode, setCutMode] = useState(false);
  const [hudText, setHudText] = useState("Hover chart for OHLCV & SMA");

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const barWidthRef = useRef<number>(10);
  const viewRightRef = useRef<number>(Math.max(initialCursor + 6, 30));
  const hoverRef = useRef<{ x: number | null; y: number | null }>({ x: null, y: null });
  const dragRef = useRef<{ active: boolean; startX: number; startRight: number }>({
    active: false,
    startX: 0,
    startRight: 0,
  });

  useEffect(() => {
    const nextCur = trade && startPreEntry ? Math.max(5, Math.min(n, trade.entry_idx - 4)) : n;
    setCursor(nextCur);
    setPlaying(false);
    viewRightRef.current = nextCur + 6;
  }, [candles, trade, startPreEntry, n]);

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => {
      setCursor((prev) => {
        if (prev >= n) {
          setPlaying(false);
          return prev;
        }
        const next = prev + 1;
        if (next > viewRightRef.current - 3) {
          viewRightRef.current = next + 6;
        }
        return next;
      });
    }, speedMs);
    return () => clearInterval(id);
  }, [playing, speedMs, n]);

  function fitView() {
    const wrap = wrapRef.current;
    if (!wrap) return;
    const rect = wrap.getBoundingClientRect();
    const plotW = Math.max(200, rect.width - 78);
    const vis = Math.min(Math.max(cursor + 10, 28), 110);
    barWidthRef.current = Math.max(4, Math.min(28, plotW / vis));
    viewRightRef.current = cursor + 6;
    drawChart();
  }

  function drawChart() {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap || n === 0) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const rect = wrap.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(rect.width * dpr);
    canvas.height = Math.floor(rect.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const W = rect.width;
    const H = rect.height;
    const rightAxisW = 78;
    const bottomAxisH = 26;
    const plotW = W - rightAxisW;
    const plotH = H - bottomAxisH;

    ctx.fillStyle = "#1E2028";
    ctx.fillRect(0, 0, W, H);

    const bw = barWidthRef.current;
    const vr = viewRightRef.current;
    const visibleCount = plotW / bw;
    const startIdx = Math.max(0, Math.floor(vr - visibleCount));
    const endIdx = Math.min(cursor - 1, Math.ceil(vr));
    const idxToX = (i: number) => plotW - (vr - i) * bw + bw * 0.5;

    let minP = Infinity;
    let maxP = -Infinity;
    let maxV = 0;
    for (let i = startIdx; i <= endIdx; i++) {
      const c = candles[i];
      if (c.l < minP) minP = c.l;
      if (c.h > maxP) maxP = c.h;
      if (c.v > maxV) maxV = c.v;
    }
    if (trade && cursor - 1 >= trade.entry_idx && trade.entry_idx <= endIdx && trade.exit_idx >= startIdx) {
      if (trade.stop_loss !== null) {
        minP = Math.min(minP, trade.stop_loss);
        maxP = Math.max(maxP, trade.stop_loss);
      }
      if (trade.take_profit !== null) {
        minP = Math.min(minP, trade.take_profit);
        maxP = Math.max(maxP, trade.take_profit);
      }
    }
    if (!isFinite(minP) || !isFinite(maxP)) {
      minP = 0;
      maxP = 1;
    }
    const pad = Math.max((maxP - minP) * 0.12, 1e-5);
    minP -= pad;
    maxP += pad;
    const priceToY = (p: number) => plotH * (1 - (p - minP) / (maxP - minP));
    const yToPrice = (y: number) => minP + (1 - y / plotH) * (maxP - minP);

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, plotW, plotH);
    ctx.clip();

    ctx.strokeStyle = "#2A2C37";
    ctx.lineWidth = 1;
    for (let g = 1; g <= 5; g++) {
      const gy = (plotH / 6) * g;
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(plotW, gy);
      ctx.stroke();
    }

    if (showSessions) {
      for (let i = startIdx; i <= endIdx; i++) {
        const s = candles[i].sess;
        let fill: string | null = null;
        if (s === "London") fill = "rgba(216,18,91,0.06)";
        else if (s === "New York") fill = "rgba(22,163,74,0.06)";
        else if (s === "London-NY Overlap") fill = "rgba(255,255,255,0.05)";
        if (fill) {
          ctx.fillStyle = fill;
          ctx.fillRect(idxToX(i) - bw * 0.5, 0, bw + 0.5, plotH);
        }
      }
    }

    const drawSeries = (field: "pdh" | "pdl" | "sup" | "res" | "sma20" | "sma80", color: string, dash: number[], lw = 1) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.setLineDash(dash);
      ctx.beginPath();
      let started = false;
      for (let i = startIdx; i <= endIdx; i++) {
        const v = candles[i][field];
        if (v === null) {
          started = false;
          continue;
        }
        const x = idxToX(i);
        const y = priceToY(v);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
      ctx.setLineDash([]);
    };

    if (showPdhPdl) {
      drawSeries("pdh", "rgba(184,186,198,0.55)", [3, 3]);
      drawSeries("pdl", "rgba(184,186,198,0.55)", [3, 3]);
    }
    if (showSma) {
      drawSeries("sma20", "#38BDF8", [], 1.7);
      drawSeries("sma80", "#F59E0B", [], 1.9);
    }
    if (showSmc) {
      drawSeries("sup", "rgba(22,163,74,0.55)", [5, 4]);
      drawSeries("res", "rgba(239,68,68,0.55)", [5, 4]);
    }

    if (trade && cursor - 1 >= trade.entry_idx) {
      const x0 = idxToX(trade.entry_idx);
      const x1 = Math.max(x0 + bw, idxToX(Math.min(cursor - 1, trade.exit_idx)) + bw * 0.5);
      const yEnt = priceToY(trade.entry_price);
      if (trade.take_profit !== null) {
        const yTp = priceToY(trade.take_profit);
        ctx.fillStyle = "rgba(22, 163, 74, 0.14)";
        ctx.fillRect(x0, Math.min(yEnt, yTp), x1 - x0, Math.abs(yTp - yEnt));
        ctx.strokeStyle = "#16A34A";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 3]);
        ctx.beginPath();
        ctx.moveTo(x0, yTp);
        ctx.lineTo(x1, yTp);
        ctx.stroke();
      }
      if (trade.stop_loss !== null) {
        const ySl = priceToY(trade.stop_loss);
        ctx.fillStyle = "rgba(239, 68, 68, 0.14)";
        ctx.fillRect(x0, Math.min(yEnt, ySl), x1 - x0, Math.abs(ySl - yEnt));
        ctx.strokeStyle = "#EF4444";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 3]);
        ctx.beginPath();
        ctx.moveTo(x0, ySl);
        ctx.lineTo(x1, ySl);
        ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.strokeStyle = "#D8125B";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(x0, yEnt);
      ctx.lineTo(x1, yEnt);
      ctx.stroke();
    }

    if (maxV > 0) {
      const volH = plotH * 0.14;
      for (let i = startIdx; i <= endIdx; i++) {
        const c = candles[i];
        const vh = (c.v / maxV) * volH;
        const x = idxToX(i);
        ctx.fillStyle = c.c >= c.o ? "rgba(22,163,74,0.28)" : "rgba(239,68,68,0.28)";
        ctx.fillRect(x - bw * 0.35, plotH - vh, Math.max(1, bw * 0.7), vh);
      }
    }

    const bodyW = Math.max(1.5, bw * 0.66);
    for (let i = startIdx; i <= endIdx; i++) {
      const c = candles[i];
      const x = idxToX(i);
      const clr = c.c >= c.o ? "#16A34A" : "#EF4444";
      const yH = priceToY(c.h);
      const yL = priceToY(c.l);
      const yO = priceToY(c.o);
      const yC = priceToY(c.c);
      ctx.strokeStyle = clr;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(x, yH);
      ctx.lineTo(x, yL);
      ctx.stroke();
      ctx.fillStyle = clr;
      ctx.fillRect(x - bodyW * 0.5, Math.min(yO, yC), bodyW, Math.max(1.5, Math.abs(yC - yO)));

      if (showSmc) {
        ctx.font = "bold 10px sans-serif";
        ctx.textAlign = "center";
        if (c.bos_b) {
          ctx.fillStyle = "#16A34A";
          ctx.fillText("BOS", x, yH - 6);
        }
        if (c.choch_b) {
          ctx.fillStyle = "#16A34A";
          ctx.fillText("CHoCH", x, yH - 16);
        }
        if (c.bos_s) {
          ctx.fillStyle = "#EF4444";
          ctx.fillText("BOS", x, yL + 13);
        }
        if (c.choch_s) {
          ctx.fillStyle = "#EF4444";
          ctx.fillText("CHoCH", x, yL + 23);
        }
      }
    }

    if (showSma && cursor > 0) {
      const curBar = candles[cursor - 1];
      const s20 = curBar.sma20 !== null ? curBar.sma20.toFixed(decimals) : "--";
      const s80 = curBar.sma80 !== null ? curBar.sma80.toFixed(decimals) : "--";
      ctx.font = "600 11px ui-monospace, monospace";
      const boxW = 248;
      const boxX = Math.max(12, plotW - boxW - 10);
      ctx.fillStyle = "rgba(44, 46, 57, 0.85)";
      ctx.fillRect(boxX, 10, boxW, 22);
      ctx.strokeStyle = "#454753";
      ctx.strokeRect(boxX, 10, boxW, 22);
      ctx.textAlign = "left";
      ctx.fillStyle = "#38BDF8";
      ctx.fillText(`SMA20: ${s20}`, boxX + 8, 25);
      ctx.fillStyle = "#F59E0B";
      ctx.fillText(`SMA80: ${s80}`, boxX + 128, 25);
    }

    if (cursor < n) {
      const xf = idxToX(cursor - 1) + bw * 0.5;
      ctx.strokeStyle = "#D8125B";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(xf, 0);
      ctx.lineTo(xf, plotH);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.restore();

    ctx.fillStyle = "#23252E";
    ctx.fillRect(plotW, 0, rightAxisW, plotH);
    ctx.strokeStyle = "#454753";
    ctx.beginPath();
    ctx.moveTo(plotW, 0);
    ctx.lineTo(plotW, plotH);
    ctx.stroke();
    ctx.fillStyle = "#B8BAC6";
    ctx.font = "11px monospace";
    ctx.textAlign = "left";
    for (let g = 1; g <= 5; g++) {
      const gy = (plotH / 6) * g;
      ctx.fillText(yToPrice(gy).toFixed(decimals), plotW + 6, gy + 4);
    }

    const lastClose = candles[cursor - 1].c;
    const yLast = priceToY(lastClose);
    ctx.fillStyle = "#D8125B";
    ctx.fillRect(plotW + 1, yLast - 9, rightAxisW - 3, 18);
    ctx.fillStyle = "#FFFFFF";
    ctx.font = "bold 11px monospace";
    ctx.fillText(lastClose.toFixed(decimals), plotW + 6, yLast + 4);

    ctx.fillStyle = "#23252E";
    ctx.fillRect(0, plotH, W, bottomAxisH);
    ctx.strokeStyle = "#454753";
    ctx.beginPath();
    ctx.moveTo(0, plotH);
    ctx.lineTo(W, plotH);
    ctx.stroke();
    ctx.fillStyle = "#B8BAC6";
    ctx.font = "11px monospace";
    ctx.textAlign = "center";
    const step = Math.max(1, Math.ceil(115 / bw));
    for (let i = startIdx; i <= endIdx; i += step) {
      const x = idxToX(i);
      if (x > 35 && x < plotW - 35) ctx.fillText(candles[i].t.slice(5), x, plotH + 17);
    }

    const hx = hoverRef.current.x;
    const hy = hoverRef.current.y;
    if (hx !== null && hy !== null && hx <= plotW && hy <= plotH) {
      ctx.strokeStyle = "rgba(255,255,255,0.28)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, 0);
      ctx.lineTo(hx, plotH);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, hy);
      ctx.lineTo(plotW, hy);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#454753";
      ctx.fillRect(plotW + 1, hy - 9, rightAxisW - 3, 18);
      ctx.fillStyle = "#FFFFFF";
      ctx.fillText(yToPrice(hy).toFixed(decimals), plotW + 6, hy + 4);
    }
  }

  useEffect(() => {
    drawChart();
    const onResize = () => drawChart();
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  });

  const curBar = candles[Math.max(0, cursor - 1)];

  return (
    <div className="rounded-lg border border-[#454753] bg-[#1E2028] overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 bg-[#2C2E39] border-b border-[#454753]">
        <div className="flex items-center gap-2.5 flex-wrap">
          <span className="rounded bg-[#D8125B] px-2 py-0.5 text-xs font-bold text-white">
            {symbol} · {timeframe}
          </span>
          <span className="font-mono text-xs text-[#B8BAC6]">{hudText}</span>
        </div>
        <div className="flex items-center gap-1.5 flex-wrap">
          <button
            type="button"
            onClick={() => setCutMode((v) => !v)}
            className={`px-2.5 py-1 rounded text-xs font-semibold border cursor-pointer ${
              cutMode ? "bg-[#D8125B] border-white text-white" : "bg-[#454753] border-[#565866] text-white"
            }`}
          >
            ✂ Cut Bar
          </button>
          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              setCursor(trade ? Math.max(5, trade.entry_idx - 5) : 10);
            }}
            className="px-2.5 py-1 rounded text-xs font-semibold bg-[#454753] border border-[#565866] text-white cursor-pointer"
          >
            ⏮ Pre-Entry
          </button>
          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              setCursor((c) => Math.max(1, c - 1));
            }}
            className="px-2.5 py-1 rounded text-xs font-semibold bg-[#454753] border border-[#565866] text-white cursor-pointer"
          >
            ◀
          </button>
          <button
            type="button"
            onClick={() => setPlaying((p) => !p)}
            className="px-3 py-1 rounded text-xs font-semibold bg-[#D8125B] text-white cursor-pointer"
          >
            {playing ? "⏸ Pause" : "▶ Play"}
          </button>
          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              setCursor((c) => Math.min(n, c + 1));
            }}
            className="px-2.5 py-1 rounded text-xs font-semibold bg-[#454753] border border-[#565866] text-white cursor-pointer"
          >
            ▶
          </button>
          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              setCursor(n);
            }}
            className="px-2.5 py-1 rounded text-xs font-semibold bg-[#454753] border border-[#565866] text-white cursor-pointer"
          >
            ⏭ End
          </button>
          <select
            value={speedMs}
            onChange={(e) => setSpeedMs(Number(e.target.value))}
            className="rounded bg-[#454753] border border-[#565866] px-2 py-1 text-xs text-white"
          >
            <option value={1400}>0.5x</option>
            <option value={750}>1x</option>
            <option value={380}>2x</option>
            <option value={160}>5x</option>
            <option value={75}>10x</option>
          </select>
          <button
            type="button"
            onClick={fitView}
            className="px-2.5 py-1 rounded text-xs font-semibold bg-[#454753] border border-[#565866] text-white cursor-pointer"
          >
            Fit
          </button>
        </div>
      </div>

      <div className="flex items-center gap-3 px-3 py-1.5 bg-[#262832] border-b border-[#3A3C47] text-xs text-[#B8BAC6]">
        <span>
          Bar {cursor} / {n}
        </span>
        <input
          type="range"
          min={1}
          max={Math.max(1, n)}
          value={cursor}
          onChange={(e) => {
            setPlaying(false);
            setCursor(Number(e.target.value));
          }}
          className="flex-1 accent-[#D8125B]"
        />
        <span>{curBar ? `${curBar.t} UTC` : "--"}</span>
      </div>

      <div ref={wrapRef} className="relative w-full h-[500px]">
        <canvas
          ref={canvasRef}
          className={`w-full h-full block ${cutMode ? "cursor-col-resize" : "cursor-crosshair"}`}
          onWheel={(e) => {
            e.preventDefault();
            const rect = e.currentTarget.getBoundingClientRect();
            const plotW = rect.width - 78;
            const mouseX = Math.min(plotW, Math.max(0, e.clientX - rect.left));
            const anchorIdx = viewRightRef.current - (plotW - mouseX) / barWidthRef.current;
            const factor = e.deltaY < 0 ? 1.15 : 0.87;
            barWidthRef.current = Math.max(3, Math.min(40, barWidthRef.current * factor));
            viewRightRef.current = anchorIdx + (plotW - mouseX) / barWidthRef.current;
            drawChart();
          }}
          onMouseDown={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const plotW = rect.width - 78;
            if (cutMode && x <= plotW) {
              const idx = Math.floor(viewRightRef.current - (plotW - x) / barWidthRef.current);
              setPlaying(false);
              setCursor(Math.max(1, Math.min(n, idx + 1)));
              setCutMode(false);
              return;
            }
            dragRef.current = { active: true, startX: e.clientX, startRight: viewRightRef.current };
          }}
          onMouseUp={() => {
            dragRef.current.active = false;
          }}
          onMouseLeave={() => {
            dragRef.current.active = false;
            hoverRef.current = { x: null, y: null };
            drawChart();
          }}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            if (dragRef.current.active) {
              const dx = e.clientX - dragRef.current.startX;
              viewRightRef.current = dragRef.current.startRight - dx / barWidthRef.current;
              drawChart();
              return;
            }
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            hoverRef.current = { x, y };
            const plotW = rect.width - 78;
            const hIdx = Math.floor(viewRightRef.current - (plotW - x) / barWidthRef.current);
            if (hIdx >= 0 && hIdx < cursor) {
              const hc = candles[hIdx];
              const s20 = hc.sma20 !== null ? hc.sma20.toFixed(decimals) : "--";
              const s80 = hc.sma80 !== null ? hc.sma80.toFixed(decimals) : "--";
              setHudText(
                `${hc.t} · O:${hc.o.toFixed(decimals)} H:${hc.h.toFixed(decimals)} L:${hc.l.toFixed(decimals)} C:${hc.c.toFixed(decimals)} · SMA20:${s20} SMA80:${s80}`
              );
            }
            drawChart();
          }}
        />
      </div>
    </div>
  );
}
