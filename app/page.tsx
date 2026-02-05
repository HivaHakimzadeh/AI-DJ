"use client";
import React, { useEffect, useMemo, useRef, useState, useCallback } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { Switch } from "@/components/ui/switch";
import { Label } from "@/components/ui/label";
import { Play, Pause, Wand2, Music2, RotateCcw, SkipBack, SkipForward } from "lucide-react";
import { PlaylistQueue, PlaylistQueueRef } from "@/components/playlist-queue";
import { QueuedTrack, generateEmbedding, isModelLoaded, findBestNextTrack } from "@/lib/audio-embeddings";

type DeckId = "A" | "B";

type TrackInfo = {
  name: string;
  duration: number;
  rms: number; // energy estimate
  bpm: number | null;
};

type DeckState = {
  id: DeckId;
  file?: File;
  buffer?: AudioBuffer;
  track?: TrackInfo;
  isPlaying: boolean;
  playbackRate: number;
  volume: number; // 0..1
  eqLow: number; // -12..+12 dB
  eqMid: number;
  eqHigh: number;
  filterOn: boolean;
  filterFreq: number; // 60..12000
  delayOn: boolean;
  delayMix: number; // 0..1
  positionSec: number;
};

const clamp = (n: number, a: number, b: number) => Math.max(a, Math.min(b, n));

// Smoothstep easing: slow start and end, smooth middle — feels more natural than linear.
function easeInOutSmooth(t: number) {
  const k = clamp(t, 0, 1);
  return k * k * (3 - 2 * k);
}

function formatTime(sec: number) {
  if (!isFinite(sec) || sec < 0) sec = 0;
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function rmsOfBuffer(buf: AudioBuffer) {
  // Compute RMS over a subset to keep it fast
  const ch0 = buf.getChannelData(0);
  const step = Math.max(1, Math.floor(ch0.length / 200000));
  let sumSq = 0;
  let count = 0;
  for (let i = 0; i < ch0.length; i += step) {
    const x = ch0[i];
    sumSq += x * x;
    count++;
  }
  return Math.sqrt(sumSq / Math.max(1, count));
}

function downsampleEnvelope(buf: AudioBuffer, targetHz = 200) {
  // Envelope = abs(sample) then average into windows
  const sr = buf.sampleRate;
  const hop = Math.max(1, Math.floor(sr / targetHz));
  const ch0 = buf.getChannelData(0);
  const env: number[] = [];
  for (let i = 0; i < ch0.length; i += hop) {
    let sum = 0;
    let n = 0;
    for (let j = 0; j < hop && i + j < ch0.length; j++) {
      sum += Math.abs(ch0[i + j]);
      n++;
    }
    env.push(sum / Math.max(1, n));
  }
  // Remove DC
  const mean = env.reduce((a, b) => a + b, 0) / Math.max(1, env.length);
  for (let i = 0; i < env.length; i++) env[i] -= mean;
  return { env, envRate: sr / hop };
}

function estimateBpmAutocorr(buf: AudioBuffer): number | null {
  // Rough BPM using autocorrelation on a downsampled envelope.
  // Good enough for many EDM-ish tracks; will fail on complex material.
  const { env, envRate } = downsampleEnvelope(buf, 200);
  const minBpm = 70;
  const maxBpm = 190;
  const minLag = Math.floor((60 * envRate) / maxBpm);
  const maxLag = Math.floor((60 * envRate) / minBpm);

  if (env.length < maxLag + 1) return null;

  let bestLag = -1;
  let bestScore = -Infinity;

  // Normalize
  let energy = 0;
  for (let i = 0; i < env.length; i++) energy += env[i] * env[i];
  if (energy <= 1e-9) return null;

  for (let lag = minLag; lag <= maxLag; lag++) {
    let score = 0;
    // Limit to first ~45 seconds for speed
    const limit = Math.min(env.length - lag, Math.floor(envRate * 45));
    for (let i = 0; i < limit; i++) score += env[i] * env[i + lag];
    if (score > bestScore) {
      bestScore = score;
      bestLag = lag;
    }
  }

  if (bestLag <= 0) return null;
  const bpm = (60 * envRate) / bestLag;
  // Snap to typical doubling/halving (e.g., 85 -> 170)
  let snapped = bpm;
  while (snapped < 80) snapped *= 2;
  while (snapped > 180) snapped /= 2;
  return Math.round(snapped);
}

function analyzeTrack(buffer: AudioBuffer, name: string): TrackInfo {
  const rms = rmsOfBuffer(buffer);
  const bpm = estimateBpmAutocorr(buffer);
  return {
    name,
    duration: buffer.duration,
    rms,
    bpm,
  };
}

function createDeckState(id: DeckId): DeckState {
  return {
    id,
    isPlaying: false,
    playbackRate: 1,
    volume: 0.9,
    eqLow: 0,
    eqMid: 0,
    eqHigh: 0,
    filterOn: false,
    filterFreq: 12000,
    delayOn: false,
    delayMix: 0,
    positionSec: 0,
  };
}

type DeckNodes = {
  source: AudioBufferSourceNode | null;
  gain: GainNode;
  low: BiquadFilterNode;
  mid: BiquadFilterNode;
  high: BiquadFilterNode;
  filter: BiquadFilterNode;
  delay: DelayNode;
  delayFeedback: GainNode;
  delayMix: GainNode;
  analyser: AnalyserNode;
};

function makeDeckGraph(ctx: AudioContext) {
  // EQ: low shelf -> peaking -> high shelf
  const low = ctx.createBiquadFilter();
  low.type = "lowshelf";
  low.frequency.value = 120;

  const mid = ctx.createBiquadFilter();
  mid.type = "peaking";
  mid.frequency.value = 1000;
  mid.Q.value = 0.7;

  const high = ctx.createBiquadFilter();
  high.type = "highshelf";
  high.frequency.value = 6000;

  // Filter
  const filter = ctx.createBiquadFilter();
  filter.type = "lowpass";
  filter.frequency.value = 12000;
  filter.Q.value = 0.8;

  // Delay (simple echo)
  const delay = ctx.createDelay(1.0);
  delay.delayTime.value = 0.25;
  const delayFeedback = ctx.createGain();
  delayFeedback.gain.value = 0.35;
  const delayMix = ctx.createGain();
  delayMix.gain.value = 0;

  // Volume
  const gain = ctx.createGain();
  gain.gain.value = 0.9;

  // Analyser
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 1024;

  // Routing: (dry) low->mid->high->filter->gain -> analyser
  low.connect(mid);
  mid.connect(high);
  high.connect(filter);

  // Delay loop: filter -> delay -> delayMix -> gain
  filter.connect(delay);
  delay.connect(delayMix);
  delay.connect(delayFeedback);
  delayFeedback.connect(delay);

  // Dry path: filter -> gain
  filter.connect(gain);
  // Wet mix: delayMix -> gain
  delayMix.connect(gain);

  // Output: gain -> analyser -> destination (destination connected later)
  gain.connect(analyser);

  const nodes: DeckNodes = {
    source: null,
    gain,
    low,
    mid,
    high,
    filter,
    delay,
    delayFeedback,
    delayMix,
    analyser,
  };

  return nodes;
}

function useRafInterval(fn: () => void, active: boolean) {
  const raf = useRef<number | null>(null);
  const loop = () => {
    fn();
    raf.current = requestAnimationFrame(loop);
  };
  useEffect(() => {
    if (!active) return;
    raf.current = requestAnimationFrame(loop);
    return () => {
      if (raf.current) cancelAnimationFrame(raf.current);
      raf.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active]);
}

function Meter({ nodes }: { nodes: DeckNodes | null }) {
  const [level, setLevel] = useState(0);
  const data = useMemo(() => new Uint8Array(512), []);

  useRafInterval(
    () => {
      if (!nodes) return;
      nodes.analyser.getByteTimeDomainData(data);
      // RMS on time-domain bytes
      let sumSq = 0;
      for (let i = 0; i < data.length; i++) {
        const v = (data[i] - 128) / 128;
        sumSq += v * v;
      }
      const rms = Math.sqrt(sumSq / data.length);
      setLevel(rms);
    },
    Boolean(nodes)
  );

  return (
    <div className="w-full">
      <div className="h-2 w-full rounded-full bg-black/50 overflow-hidden border border-white/10">
        <div
          className="h-full bg-gradient-to-r from-green-500 via-yellow-500 to-red-500 transition-all duration-75"
          style={{ width: `${clamp(level * 220, 0, 100)}%` }}
        />
      </div>
    </div>
  );
}

function Waveform({ nodes }: { nodes: DeckNodes | null }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const data = useMemo(() => new Uint8Array(512), []);

  useRafInterval(
    () => {
      if (!nodes || !canvasRef.current) return;
      nodes.analyser.getByteTimeDomainData(data);
      const canvas = canvasRef.current;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const width = canvas.width;
      const height = canvas.height;
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, width, height);

      ctx.strokeStyle = "#00ff00";
      ctx.lineWidth = 2;
      ctx.beginPath();

      const sliceWidth = width / data.length;
      let x = 0;

      for (let i = 0; i < data.length; i++) {
        const v = (data[i] - 128) / 128;
        const y = (v * height) / 2 + height / 2;
        if (i === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
        x += sliceWidth;
      }

      ctx.stroke();
    },
    Boolean(nodes)
  );

  return (
    <canvas
      ref={canvasRef}
      width={300}
      height={60}
      className="w-full h-[60px] rounded border border-white/20 bg-black"
    />
  );
}

function VolumeFader({
  value,
  min,
  max,
  step,
  onChange,
  label,
  valueLabel,
  className = "",
}: {
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  label?: string;
  valueLabel?: string;
  className?: string;
}) {
  const clampedValue = clamp(value, min, max);
  const percentage = ((clampedValue - min) / (max - min)) * 100;
  const faderRef = useRef<HTMLDivElement>(null);
  const handleHeight = 28;

  const calculateValue = (clientY: number) => {
    if (!faderRef.current) return clampedValue;
    const rect = faderRef.current.getBoundingClientRect();
    const y = clientY - rect.top;
    const newPercentage = Math.max(0, Math.min(100, 100 - (y / rect.height) * 100));
    const newValue = min + (newPercentage / 100) * (max - min);
    const steppedValue = Math.round(newValue / step) * step;
    return clamp(steppedValue, min, max);
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    e.preventDefault();
    if (!faderRef.current) return;
    const newValue = calculateValue(e.clientY);
    onChange(newValue);

    const handleMove = (moveEvent: MouseEvent) => {
      moveEvent.preventDefault();
      const newValue = calculateValue(moveEvent.clientY);
      onChange(newValue);
    };
    const handleUp = () => {
      document.removeEventListener("mousemove", handleMove);
      document.removeEventListener("mouseup", handleUp);
    };
    document.addEventListener("mousemove", handleMove);
    document.addEventListener("mouseup", handleUp);
  };

  const handleTouchStart = (e: React.TouchEvent) => {
    e.preventDefault();
    if (!faderRef.current) return;
    const touch = e.touches[0];
    const newValue = calculateValue(touch.clientY);
    onChange(newValue);

    const handleMove = (moveEvent: TouchEvent) => {
      moveEvent.preventDefault();
      const touch = moveEvent.touches[0];
      const newValue = calculateValue(touch.clientY);
      onChange(newValue);
    };
    const handleEnd = () => {
      document.removeEventListener("touchmove", handleMove);
      document.removeEventListener("touchend", handleEnd);
    };
    document.addEventListener("touchmove", handleMove);
    document.addEventListener("touchend", handleEnd);
  };

  // Generate tick marks (0%, 25%, 50%, 75%, 100%)
  const tickMarks = [0, 25, 50, 75, 100];

  return (
    <div className={`flex flex-col items-center w-full ${className}`}>
      {label && <div className="text-white text-xs mb-2 font-bold tracking-wider">{label}</div>}
      <div className="relative w-full h-full flex items-center justify-center" style={{ paddingTop: '14px', paddingBottom: '14px' }}>
        <div
          ref={faderRef}
          className="relative w-14 h-full bg-gradient-to-b from-gray-950 via-gray-900 to-gray-950 rounded-lg border-2 border-gray-800 cursor-pointer select-none shadow-inner"
          onMouseDown={handleMouseDown}
          onTouchStart={handleTouchStart}
        >
          {/* Track background with texture */}
          <div className="absolute inset-0 bg-gradient-to-b from-gray-900 via-gray-950 to-gray-900 rounded-lg" />
          
          {/* Tick marks */}
          {tickMarks.map((tick) => (
            <div
              key={tick}
              className="absolute left-0 right-0 h-px bg-white/20"
              style={{ bottom: `${tick}%` }}
            />
          ))}
          
          {/* Active fill with gradient */}
          <div
            className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-red-600 via-orange-500 to-yellow-400 transition-all duration-75 rounded-b-lg"
            style={{ height: `${percentage}%` }}
          />
          
          {/* Center line marker (0dB) */}
          <div className="absolute left-0 right-0 top-1/2 -translate-y-1/2 h-0.5 bg-white/50 z-0" />
          <div className="absolute left-0 right-0 top-1/2 -translate-y-1/2 h-px bg-yellow-400/60 z-0" />
          
          {/* Fader handle - realistic DJ style */}
          <div
            className="absolute left-1/2 -translate-x-1/2 w-12 h-7 bg-gradient-to-b from-gray-200 via-gray-400 to-gray-600 border-2 border-gray-700 rounded-md shadow-2xl transition-all duration-75 cursor-grab active:cursor-grabbing z-20"
            style={{ 
              bottom: `calc(${percentage}% - 14px)`,
              boxShadow: '0 4px 8px rgba(0,0,0,0.6), inset 0 1px 0 rgba(255,255,255,0.3)'
            }}
          >
            {/* Handle grip lines */}
            <div className="absolute inset-0 flex flex-col justify-center gap-0.5 px-2">
              <div className="w-full h-0.5 bg-gray-700 rounded" />
              <div className="w-full h-0.5 bg-gray-700 rounded" />
              <div className="w-full h-0.5 bg-gray-700 rounded" />
            </div>
            {/* Chrome highlight */}
            <div className="absolute top-0 left-0 right-0 h-1/2 bg-gradient-to-b from-white/40 to-transparent rounded-t-md" />
          </div>
        </div>
      </div>
      {valueLabel && (
        <div className="text-yellow-400 text-xs mt-2 font-mono font-bold">{valueLabel}</div>
      )}
    </div>
  );
}

function VerticalFader({
  value,
  min,
  max,
  step,
  onChange,
  label,
  valueLabel,
  className = "",
}: {
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  label?: string;
  valueLabel?: string;
  className?: string;
}) {
  const clampedValue = clamp(value, min, max);
  const percentage = ((clampedValue - min) / (max - min)) * 100;
  const faderRef = useRef<HTMLDivElement>(null);
  const handleHeight = 24; // Height of the handle in pixels

  const calculateValue = (clientY: number) => {
    if (!faderRef.current) return clampedValue;
    const rect = faderRef.current.getBoundingClientRect();
    const y = clientY - rect.top;
    const newPercentage = Math.max(0, Math.min(100, 100 - (y / rect.height) * 100));
    const newValue = min + (newPercentage / 100) * (max - min);
    const steppedValue = Math.round(newValue / step) * step;
    return clamp(steppedValue, min, max);
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    e.preventDefault();
    if (!faderRef.current) return;
    const newValue = calculateValue(e.clientY);
    onChange(newValue);

    const handleMove = (moveEvent: MouseEvent) => {
      moveEvent.preventDefault();
      const newValue = calculateValue(moveEvent.clientY);
      onChange(newValue);
    };
    const handleUp = () => {
      document.removeEventListener("mousemove", handleMove);
      document.removeEventListener("mouseup", handleUp);
    };
    document.addEventListener("mousemove", handleMove);
    document.addEventListener("mouseup", handleUp);
  };

  const handleTouchStart = (e: React.TouchEvent) => {
    e.preventDefault();
    if (!faderRef.current) return;
    const touch = e.touches[0];
    const newValue = calculateValue(touch.clientY);
    onChange(newValue);

    const handleMove = (moveEvent: TouchEvent) => {
      moveEvent.preventDefault();
      const touch = moveEvent.touches[0];
      const newValue = calculateValue(touch.clientY);
      onChange(newValue);
    };
    const handleEnd = () => {
      document.removeEventListener("touchmove", handleMove);
      document.removeEventListener("touchend", handleEnd);
    };
    document.addEventListener("touchmove", handleMove);
    document.addEventListener("touchend", handleEnd);
  };

  return (
    <div className={`flex flex-col items-center w-full ${className}`}>
      {label && <div className="text-white text-xs mb-1 font-medium">{label}</div>}
      <div className="relative w-full h-full flex items-center justify-center" style={{ paddingTop: '12px', paddingBottom: '12px' }}>
        <div
          ref={faderRef}
          className="relative w-12 h-full bg-gray-900 rounded border-2 border-gray-700 cursor-pointer select-none"
          onMouseDown={handleMouseDown}
          onTouchStart={handleTouchStart}
        >
          {/* Track */}
          <div className="absolute inset-0 bg-gradient-to-b from-gray-800 via-gray-900 to-gray-800 rounded" />
          
          {/* Active fill */}
          <div
            className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-blue-600 via-blue-500 to-blue-400 transition-all duration-75 rounded-b"
            style={{ height: `${percentage}%` }}
          />
          
          {/* Center line marker */}
          <div className="absolute left-0 right-0 top-1/2 -translate-y-1/2 h-px bg-white/30" />
          
          {/* Fader handle */}
          <div
            className="absolute left-1/2 -translate-x-1/2 w-10 h-6 bg-gradient-to-b from-gray-300 to-gray-600 border-2 border-gray-500 rounded shadow-lg transition-all duration-75 cursor-grab active:cursor-grabbing z-10"
            style={{ bottom: `calc(${percentage}% - 12px)` }}
          >
            <div className="absolute inset-0 flex items-center justify-center">
              <div className="w-6 h-1 bg-gray-700 rounded" />
            </div>
          </div>
        </div>
      </div>
      {valueLabel && (
        <div className="text-gray-400 text-xs mt-1 font-mono">{valueLabel}</div>
      )}
    </div>
  );
}

export default function AIDJApp() {
  const ctxRef = useRef<AudioContext | null>(null);
  const masterRef = useRef<GainNode | null>(null);

  const deckARef = useRef<DeckNodes | null>(null);
  const deckBRef = useRef<DeckNodes | null>(null);

  const [ready, setReady] = useState(false);
  const [deckA, setDeckA] = useState<DeckState>(() => createDeckState("A"));
  const [deckB, setDeckB] = useState<DeckState>(() => createDeckState("B"));

  const [crossfader, setCrossfader] = useState(0.5); // 0=A, 1=B
  const [master, setMaster] = useState(0.9);

  const [aiNote, setAiNote] = useState<string>(
    "Load 2 tracks and press AI DJ — it will start, sync, and transition automatically."
  );
  // Auto-fade keeps crossfader moving during transitions.
  const [autoFade, setAutoFade] = useState(true);

  // "Full Auto" means: AI DJ will start both decks (if loaded), sync, then execute a DJ-style transition
  // with beat-quantized start + filter sweeps — you don't need to press Play.
  const [fullAuto, setFullAuto] = useState(true);

  const startTimeRefA = useRef<number>(0);
  const startTimeRefB = useRef<number>(0);
  const offsetRefA = useRef<number>(0);
  const offsetRefB = useRef<number>(0);

  // Track embeddings for AI song selection
  const [deckAEmbedding, setDeckAEmbedding] = useState<Float32Array | undefined>();
  const [deckBEmbedding, setDeckBEmbedding] = useState<Float32Array | undefined>();
  const [aiRecommendedTrack, setAiRecommendedTrack] = useState<QueuedTrack | null>(null);

  // Queue ref and state for auto-advancement
  const playlistRef = useRef<PlaylistQueueRef>(null);
  const [queue, setQueue] = useState<QueuedTrack[]>([]);
  const [continuousMode, setContinuousMode] = useState(false);
  const isTransitioningRef = useRef(false);
  const lastLoadedTrackIdRef = useRef<string | null>(null);

  const initAudio = async () => {
    if (ready) return;
    const ctx = new (window.AudioContext || (window as any).webkitAudioContext)();
    const masterGain = ctx.createGain();
    masterGain.gain.value = master;
    masterGain.connect(ctx.destination);

    const a = makeDeckGraph(ctx);
    const b = makeDeckGraph(ctx);
    a.analyser.connect(masterGain);
    b.analyser.connect(masterGain);

    ctxRef.current = ctx;
    masterRef.current = masterGain;
    deckARef.current = a;
    deckBRef.current = b;

    setReady(true);
  };

  const stopSource = (nodes: DeckNodes) => {
    try {
      nodes.source?.stop();
    } catch {}
    try {
      nodes.source?.disconnect();
    } catch {}
    nodes.source = null;
  };

  const makeSource = (ctx: AudioContext, nodes: DeckNodes, buffer: AudioBuffer) => {
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.loop = true;
    src.playbackRate.value = 1;
    src.connect(nodes.low);
    return src;
  };

  const applyDeckParams = (d: DeckState, nodes: DeckNodes) => {
    nodes.gain.gain.value = d.volume;
    nodes.low.gain.value = d.eqLow;
    nodes.mid.gain.value = d.eqMid;
    nodes.high.gain.value = d.eqHigh;
    nodes.filter.frequency.value = d.filterOn ? d.filterFreq : 22050;
    nodes.delayMix.gain.value = d.delayOn ? d.delayMix : 0;
  };

  const updateCrossfadeGains = () => {
    // Equal-power crossfade
    const a = Math.cos(crossfader * Math.PI * 0.5);
    const b = Math.cos((1 - crossfader) * Math.PI * 0.5);
    if (deckARef.current) deckARef.current.gain.gain.value = deckA.volume * a;
    if (deckBRef.current) deckBRef.current.gain.gain.value = deckB.volume * b;
  };

  useEffect(() => {
    if (!masterRef.current) return;
    masterRef.current.gain.value = master;
  }, [master]);

  useEffect(() => {
    if (!ready) return;
    updateCrossfadeGains();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [crossfader, deckA.volume, deckB.volume, ready]);

  // Position tracking (rough): use AudioContext time - startTime + offset
  useRafInterval(
    () => {
      const ctx = ctxRef.current;
      if (!ctx) return;
      setDeckA((s) => {
        if (!s.isPlaying) return s;
        const pos = (ctx.currentTime - startTimeRefA.current) * s.playbackRate + offsetRefA.current;
        return { ...s, positionSec: pos % (s.buffer?.duration || 1) };
      });
      setDeckB((s) => {
        if (!s.isPlaying) return s;
        const pos = (ctx.currentTime - startTimeRefB.current) * s.playbackRate + offsetRefB.current;
        return { ...s, positionSec: pos % (s.buffer?.duration || 1) };
      });
    },
    ready
  );

  // Auto-advancement: when track nears end, load and transition to next
  const autoAdvanceTimeoutRef = useRef<NodeJS.Timeout | null>(null);
  const hasAutoStartedRef = useRef(false);

  // Effect 1: Auto-start when continuous mode is enabled and we have tracks
  useEffect(() => {
    if (!continuousMode || !ready) {
      hasAutoStartedRef.current = false;
      return;
    }

    const currentA = deckAStateRef.current;
    const currentB = deckBStateRef.current;

    // If nothing is playing and we have tracks in queue, auto-start
    if (!currentA.isPlaying && !currentB.isPlaying && !hasAutoStartedRef.current) {
      const analyzedTracks = queue.filter(t => t.embedding);

      if (analyzedTracks.length > 0) {
        hasAutoStartedRef.current = true;
        autoStartFirstTrack();
      }
    }
  }, [continuousMode, ready, queue, deckA.isPlaying, deckB.isPlaying]);

  // Auto-start first track from queue
  const autoStartFirstTrack = async () => {
    if (isTransitioningRef.current) return;

    const analyzedTracks = queue.filter(t => t.embedding);
    if (analyzedTracks.length === 0) {
      setAiNote("Continuous mode: Add tracks to queue first (wait for 'Ready' badge).");
      return;
    }

    isTransitioningRef.current = true;
    const firstTrack = analyzedTracks[0];

    setAiNote(`Continuous mode: Starting with "${firstTrack.name}"...`);

    // Load to Deck A
    await loadFileToDeck("A", firstTrack.file, firstTrack.embedding);
    lastLoadedTrackIdRef.current = firstTrack.id;

    // Remove from queue
    if (playlistRef.current) {
      playlistRef.current.removeTrack(firstTrack.id);
    }

    // Start playback
    await new Promise(resolve => setTimeout(resolve, 300));
    const ctx = await ensureContextRunning();
    await startDeckAt("A", ctx.currentTime, 0);
    setCrossfader(0);

    setAiNote(`Now playing: "${firstTrack.name}". Next track will auto-queue.`);
    isTransitioningRef.current = false;
  };

  // Effect 2: Monitor position and trigger auto-advance near end
  useEffect(() => {
    if (!continuousMode || !ready || isTransitioningRef.current) return;

    const currentA = deckAStateRef.current;
    const currentB = deckBStateRef.current;

    // Find which deck is playing
    let playingDeck: DeckId | null = null;
    let playingState: DeckState | null = null;

    if (currentA.isPlaying && currentA.track?.duration) {
      playingDeck = "A";
      playingState = currentA;
    } else if (currentB.isPlaying && currentB.track?.duration) {
      playingDeck = "B";
      playingState = currentB;
    }

    if (!playingDeck || !playingState || !playingState.track?.duration) return;

    // Trigger transition when 30 seconds from end (or 20% remaining for short tracks)
    const duration = playingState.track.duration;
    const position = playingState.positionSec;
    const timeRemaining = duration - position;
    const triggerPoint = Math.min(30, duration * 0.2);

    // Check if we're in the trigger window (within 1 second of trigger point)
    if (timeRemaining <= triggerPoint && timeRemaining > 2) {
      // Clear any existing timeout
      if (autoAdvanceTimeoutRef.current) {
        clearTimeout(autoAdvanceTimeoutRef.current);
      }

      // Debounce to prevent multiple triggers
      autoAdvanceTimeoutRef.current = setTimeout(() => {
        triggerAutoAdvance(playingDeck!);
      }, 1000);
    }

    return () => {
      if (autoAdvanceTimeoutRef.current) {
        clearTimeout(autoAdvanceTimeoutRef.current);
      }
    };
  }, [continuousMode, ready, deckA.positionSec, deckB.positionSec, deckA.isPlaying, deckB.isPlaying]);

  // Auto-advance function - load next track and transition
  const triggerAutoAdvance = async (fromDeck: DeckId) => {
    if (isTransitioningRef.current) return;

    const availableTracks = queue.filter(t => t.embedding);

    if (availableTracks.length === 0) {
      setAiNote("Continuous mode: Queue empty. Add more tracks to continue.");
      return;
    }

    isTransitioningRef.current = true;
    const toDeck = fromDeck === "A" ? "B" : "A";

    // Get the current playing track info for comparison
    const currentDeckState = fromDeck === "A" ? deckAStateRef.current : deckBStateRef.current;
    const currentEmbedding = fromDeck === "A" ? deckAEmbedding : deckBEmbedding;

    // Find best next track from queue
    const currentTrackForComparison: QueuedTrack = {
      id: "current-playing",
      file: currentDeckState.file || new File([], ""),
      name: currentDeckState.track?.name || "",
      bpm: currentDeckState.track?.bpm,
      energy: currentDeckState.track?.rms,
      embedding: currentEmbedding,
    };

    const scores = findBestNextTrack(currentTrackForComparison, availableTracks);
    const nextTrack = scores.length > 0 ? scores[0].track : availableTracks[0];
    const matchReason = scores.length > 0 ? scores[0].reason : "First available";

    setAiNote(`Auto-queuing: "${nextTrack.name}" (${matchReason})`);

    // Load the next track to the opposite deck
    await loadFileToDeck(toDeck, nextTrack.file, nextTrack.embedding);
    lastLoadedTrackIdRef.current = nextTrack.id;

    // Remove from queue
    if (playlistRef.current) {
      playlistRef.current.removeTrack(nextTrack.id);
    }

    // Small delay to ensure track is loaded
    await new Promise(resolve => setTimeout(resolve, 300));

    // Trigger AI DJ transition
    setAiNote(`Transitioning to: "${nextTrack.name}"...`);
    await performAIDJ();

    isTransitioningRef.current = false;
    setAiNote(`Now playing: "${nextTrack.name}". ${queue.length - 1} tracks remaining.`);
  };

  const loadFileToDeck = async (id: DeckId, file: File, precomputedEmbedding?: Float32Array) => {
    await initAudio();
    const ctx = ctxRef.current!;
    const arr = await file.arrayBuffer();
    const buf = await ctx.decodeAudioData(arr.slice(0));
    const info = analyzeTrack(buf, file.name);

    // Generate embedding if model is loaded and not precomputed
    let embedding = precomputedEmbedding;
    if (!embedding && isModelLoaded()) {
      try {
        embedding = await generateEmbedding(buf);
      } catch (e) {
        console.warn("Could not generate embedding:", e);
      }
    }

    if (id === "A") {
      // Stop existing
      if (deckARef.current) stopSource(deckARef.current);
      offsetRefA.current = 0;
      startTimeRefA.current = ctx.currentTime;
      setDeckA((s) => ({ ...s, file, buffer: buf, track: info, isPlaying: false, positionSec: 0 }));
      setDeckAEmbedding(embedding);
      setAiNote("Deck A loaded. Load Deck B or press Play.");
    } else {
      if (deckBRef.current) stopSource(deckBRef.current);
      offsetRefB.current = 0;
      startTimeRefB.current = ctx.currentTime;
      setDeckB((s) => ({ ...s, file, buffer: buf, track: info, isPlaying: false, positionSec: 0 }));
      setDeckBEmbedding(embedding);
      setAiNote("Deck B loaded. Load Deck A or press Play.");
    }
  };

  // Handle track selection from playlist queue
  const handleQueueTrackSelect = useCallback(async (track: QueuedTrack, deckId: DeckId) => {
    await loadFileToDeck(deckId, track.file, track.embedding);
  }, []);

  // Handle AI recommendation
  const handleAiRecommendation = useCallback((track: QueuedTrack) => {
    setAiRecommendedTrack(track);
    setAiNote(`AI recommends: "${track.name}" - ${track.bpm ? track.bpm + " BPM" : "analyzing..."}`);
  }, []);

  const ensureContextRunning = async () => {
    await initAudio();
    const ctx = ctxRef.current!;
    if (ctx.state === "suspended") {
      await ctx.resume();
      // Wait a bit for the context to fully resume
      if (ctx.state === "suspended") {
        // Retry once
        await new Promise(resolve => setTimeout(resolve, 50));
        await ctx.resume();
      }
    }
    return ctx;
  };

  // Use refs to always have current deck state (avoids stale closures)
  const deckAStateRef = useRef(deckA);
  const deckBStateRef = useRef(deckB);
  deckAStateRef.current = deckA;
  deckBStateRef.current = deckB;

  const startDeckAt = async (id: DeckId, when: number, offsetSec: number) => {
    const ctx = await ensureContextRunning();

    if (id === "A") {
      const nodes = deckARef.current;
      const currentDeckA = deckAStateRef.current;
      if (!nodes || !currentDeckA.buffer) {
        console.warn("startDeckAt A: No nodes or buffer");
        return;
      }
      stopSource(nodes);
      offsetRefA.current = clamp(offsetSec, 0, currentDeckA.buffer.duration);
      const src = makeSource(ctx, nodes, currentDeckA.buffer);
      src.playbackRate.value = currentDeckA.playbackRate;
      nodes.source = src;
      applyDeckParams(currentDeckA, nodes);
      startTimeRefA.current = when;
      try {
        src.start(when, offsetRefA.current);
      } catch {
        startTimeRefA.current = ctx.currentTime;
        src.start(0, offsetRefA.current);
      }
      setDeckA((s) => ({ ...s, isPlaying: true, positionSec: offsetRefA.current }));
      return;
    }

    const nodes = deckBRef.current;
    const currentDeckB = deckBStateRef.current;
    if (!nodes || !currentDeckB.buffer) {
      console.warn("startDeckAt B: No nodes or buffer");
      return;
    }
    stopSource(nodes);
    offsetRefB.current = clamp(offsetSec, 0, currentDeckB.buffer.duration);
    const src = makeSource(ctx, nodes, currentDeckB.buffer);
    src.playbackRate.value = currentDeckB.playbackRate;
    nodes.source = src;
    applyDeckParams(currentDeckB, nodes);
    startTimeRefB.current = when;
    try {
      src.start(when, offsetRefB.current);
    } catch {
      startTimeRefB.current = ctx.currentTime;
      src.start(0, offsetRefB.current);
    }
    setDeckB((s) => ({ ...s, isPlaying: true, positionSec: offsetRefB.current }));
  };

  const togglePlay = async (id: DeckId) => {
    try {
      const ctx = await ensureContextRunning();

      if (id === "A") {
        const nodes = deckARef.current;
        if (!nodes || !deckA.buffer) {
          console.warn("Deck A: No nodes or buffer available");
          return;
        }

        if (deckA.isPlaying) {
          // Pause
          offsetRefA.current = deckA.positionSec;
          stopSource(nodes);
          setDeckA((s) => ({ ...s, isPlaying: false }));
          // Update crossfade gains after stopping
          updateCrossfadeGains();
        } else {
          // Play
          const src = makeSource(ctx, nodes, deckA.buffer);
          src.playbackRate.value = deckA.playbackRate;
          nodes.source = src;
          applyDeckParams(deckA, nodes);
          startTimeRefA.current = ctx.currentTime;
          try {
            src.start(0, offsetRefA.current);
            setDeckA((s) => ({ ...s, isPlaying: true }));
            // Update crossfade gains after starting
            updateCrossfadeGains();
          } catch (error) {
            console.error("Error starting Deck A:", error);
            stopSource(nodes);
            setDeckA((s) => ({ ...s, isPlaying: false }));
          }
        }
        return;
      }

      // Deck B
      const nodes = deckBRef.current;
      if (!nodes || !deckB.buffer) {
        console.warn("Deck B: No nodes or buffer available");
        return;
      }

      if (deckB.isPlaying) {
        // Pause
        offsetRefB.current = deckB.positionSec;
        stopSource(nodes);
        setDeckB((s) => ({ ...s, isPlaying: false }));
        // Update crossfade gains after stopping
        updateCrossfadeGains();
      } else {
        // Play
        const src = makeSource(ctx, nodes, deckB.buffer);
        src.playbackRate.value = deckB.playbackRate;
        nodes.source = src;
        applyDeckParams(deckB, nodes);
        startTimeRefB.current = ctx.currentTime;
        try {
          src.start(0, offsetRefB.current);
          setDeckB((s) => ({ ...s, isPlaying: true }));
          // Update crossfade gains after starting
          updateCrossfadeGains();
        } catch (error) {
          console.error("Error starting Deck B:", error);
          stopSource(nodes);
          setDeckB((s) => ({ ...s, isPlaying: false }));
        }
      }
    } catch (error) {
      console.error("Error in togglePlay:", error);
    }
  };

  const setDeckParam = (id: DeckId, patch: Partial<DeckState>) => {
    if (id === "A") {
      setDeckA((s) => {
        const next = { ...s, ...patch };
        if (deckARef.current) applyDeckParams(next, deckARef.current);
        return next;
      });
    } else {
      setDeckB((s) => {
        const next = { ...s, ...patch };
        if (deckBRef.current) applyDeckParams(next, deckBRef.current);
        return next;
      });
    }
  };

  const nudge = async (id: DeckId, deltaSec: number) => {
    await initAudio();
    const ctx = ctxRef.current!;

    if (id === "A") {
      const nodes = deckARef.current;
      if (!nodes || !deckA.buffer) return;
      const nextOffset = clamp(deckA.positionSec + deltaSec, 0, deckA.buffer.duration);
      offsetRefA.current = nextOffset;
      if (deckA.isPlaying) {
        stopSource(nodes);
        const src = makeSource(ctx, nodes, deckA.buffer);
        src.playbackRate.value = deckA.playbackRate;
        nodes.source = src;
        applyDeckParams(deckA, nodes);
        startTimeRefA.current = ctx.currentTime;
        src.start(0, offsetRefA.current);
      }
      setDeckA((s) => ({ ...s, positionSec: nextOffset }));
    } else {
      const nodes = deckBRef.current;
      if (!nodes || !deckB.buffer) return;
      const nextOffset = clamp(deckB.positionSec + deltaSec, 0, deckB.buffer.duration);
      offsetRefB.current = nextOffset;
      if (deckB.isPlaying) {
        stopSource(nodes);
        const src = makeSource(ctx, nodes, deckB.buffer);
        src.playbackRate.value = deckB.playbackRate;
        nodes.source = src;
        applyDeckParams(deckB, nodes);
        startTimeRefB.current = ctx.currentTime;
        src.start(0, offsetRefB.current);
      }
      setDeckB((s) => ({ ...s, positionSec: nextOffset }));
    }
  };

  const resetDeck = async (id: DeckId) => {
    await initAudio();
    const ctx = ctxRef.current!;
    if (id === "A") {
      if (deckARef.current) stopSource(deckARef.current);
      offsetRefA.current = 0;
      startTimeRefA.current = ctx.currentTime;
      setDeckA((s) => ({ ...s, isPlaying: false, positionSec: 0 }));
    } else {
      if (deckBRef.current) stopSource(deckBRef.current);
      offsetRefB.current = 0;
      startTimeRefB.current = ctx.currentTime;
      setDeckB((s) => ({ ...s, isPlaying: false, positionSec: 0 }));
    }
  };

  const chooseTargetBpm = () => {
    // Prefer dominant deck BPM; else any available BPM.
    const a = deckA.track?.bpm;
    const b = deckB.track?.bpm;
    const dominant: DeckId = crossfader < 0.5 ? "A" : "B";
    if (dominant === "A" && a) return a;
    if (dominant === "B" && b) return b;
    return a || b || 128;
  };

  const syncDeckToBpm = (id: DeckId, targetBpm: number) => {
    const d = id === "A" ? deckA : deckB;
    const bpm = d.track?.bpm;
    if (!bpm || bpm <= 0) return;

    // Clamp to sane DJ tempo range (small warps only)
    const ratio = targetBpm / bpm;
    const newRate = clamp(ratio, 0.85, 1.18);

    setDeckParam(id, { playbackRate: newRate });
    const nodes = id === "A" ? deckARef.current : deckBRef.current;
    if (nodes?.source) nodes.source.playbackRate.value = newRate;
  };

  const performAIDJ = async () => {
    const ctx = await ensureContextRunning();

    // Use refs for current state to avoid stale closures
    const currentA = deckAStateRef.current;
    const currentB = deckBStateRef.current;

    const hasA = Boolean(currentA.buffer && currentA.track);
    const hasB = Boolean(currentB.buffer && currentB.track);

    console.log("AI DJ: hasA=", hasA, "hasB=", hasB);

    if (!hasA && !hasB) {
      setAiNote("Load tracks into Deck A and Deck B first.");
      return;
    }

    // If only one track exists, just start it (hands-free).
    if (hasA && !hasB) {
      setAiNote("Only Deck A is loaded — starting Deck A.");
      await startDeckAt("A", ctx.currentTime, 0);
      setCrossfader(0);
      return;
    }
    if (hasB && !hasA) {
      setAiNote("Only Deck B is loaded — starting Deck B.");
      await startDeckAt("B", ctx.currentTime, 0);
      setCrossfader(1);
      return;
    }

    // Decide outgoing/incoming based on current crossfader position (what the listener hears more).
    const outgoing: DeckId = crossfader < 0.5 ? "A" : "B";
    const incoming: DeckId = outgoing === "A" ? "B" : "A";

    const targetBpm = chooseTargetBpm();
    syncDeckToBpm("A", targetBpm);
    syncDeckToBpm("B", targetBpm);

    // Quantize the incoming start to the next beat boundary (global clock) for cleaner transitions.
    const beatSec = 60 / (targetBpm || 128);
    const now = ctx.currentTime;
    const nextBeat = now + (beatSec - (now % beatSec));

    // Ensure outgoing is playing (or start it now)
    if (outgoing === "A") {
      if (!currentA.isPlaying) await startDeckAt("A", now, 0);
    } else {
      if (!currentB.isPlaying) await startDeckAt("B", now, 0);
    }

    // Start incoming on the next beat, slightly filtered-in for a classic DJ feel.
    const inNodes = incoming === "A" ? deckARef.current : deckBRef.current;
    if (inNodes) inNodes.filter.frequency.value = 550;
    await startDeckAt(incoming, nextBeat, 0);

    // Hands-free predictable behavior: snap crossfader to outgoing then transition.
    const from = outgoing === "A" ? 0 : 1;
    const to = incoming === "A" ? 0 : 1;
    setCrossfader(from);

    // Transition length: 8 bars (4/4) feels musical.
    const bars = 8;
    const beatsPerBar = 4;
    const durationSec = bars * beatsPerBar * beatSec;

    const outNodes = outgoing === "A" ? deckARef.current : deckBRef.current;
    if (outNodes) outNodes.filter.frequency.value = 12000;

    // Always auto-fade when AI DJ runs.
    if (autoFade) {
      await new Promise<void>((resolve) => {
        const start = ctx.currentTime;
        const step = () => {
          const t = (ctx.currentTime - start) / durationSec;
          const k = easeInOutSmooth(clamp(t, 0, 1));
          const v = from + (to - from) * k;
          setCrossfader(v);

          // Filter sweeps (same easing for cohesive feel)
          if (outNodes) outNodes.filter.frequency.value = 12000 - (12000 - 900) * k;
          if (inNodes) inNodes.filter.frequency.value = 550 + (12000 - 550) * k;

          if (k >= 1) {
            resolve();
            return;
          }
          requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
      });
    } else {
      setCrossfader(to);
    }

    // Stop outgoing after handoff (full-auto behavior).
    if (fullAuto) {
      if (outgoing === "A" && deckARef.current) {
        stopSource(deckARef.current);
        setDeckA((s) => ({ ...s, isPlaying: false }));
      }
      if (outgoing === "B" && deckBRef.current) {
        stopSource(deckBRef.current);
        setDeckB((s) => ({ ...s, isPlaying: false }));
      }
    }

    const aBpm = deckA.track?.bpm ?? null;
    const bBpm = deckB.track?.bpm ?? null;
    setAiNote(
      `Auto-mix done: ${outgoing} → ${incoming} | target ~${targetBpm} BPM | transition ${bars} bars. ` +
        `Detected BPMs: A=${aBpm ?? "?"}, B=${bBpm ?? "?"}.`
    );
  };

  const Turntable = ({ d, nodes }: { d: DeckState; nodes: DeckNodes | null }) => {
    const hasTrack = Boolean(d.track);
    const rotationRef = useRef(0);
    const [rotation, setRotation] = useState(0);

    useRafInterval(
      () => {
        if (d.isPlaying) {
          rotationRef.current += 0.5;
          if (rotationRef.current >= 360) rotationRef.current -= 360;
          setRotation(rotationRef.current);
        }
      },
      d.isPlaying
    );

    return (
      <div className="relative bg-gradient-to-b from-gray-900 to-black rounded-lg p-6 border-2 border-gray-800 shadow-2xl">
        {/* Turntable Platter */}
        <div className="relative mx-auto mb-4" style={{ width: "280px", height: "280px" }}>
          {/* Outer ring */}
          <div className="absolute inset-0 rounded-full bg-gradient-to-br from-gray-800 to-gray-900 border-4 border-gray-700 shadow-inner" />
          
          {/* Spinning vinyl */}
          <div
            className="absolute inset-4 rounded-full border-2 border-gray-700 transition-transform duration-100"
            style={{
              background: "radial-gradient(circle, #1f2937 0%, #111827 50%, #000000 100%)",
              transform: d.isPlaying ? `rotate(${rotation}deg)` : "rotate(0deg)",
              transitionTimingFunction: "linear",
            }}
          >
            {/* Vinyl grooves */}
            <div className="absolute inset-2 rounded-full border border-gray-700/50" />
            <div className="absolute inset-6 rounded-full border border-gray-700/50" />
            <div className="absolute inset-10 rounded-full border border-gray-700/50" />
            <div className="absolute inset-14 rounded-full border border-gray-700/50" />
            
            {/* Center label */}
            <div className="absolute inset-1/2 -translate-x-1/2 -translate-y-1/2 w-16 h-16 rounded-full bg-gradient-to-br from-gray-700 to-gray-900 border-2 border-gray-600 flex items-center justify-center">
              <div className="w-4 h-4 rounded-full bg-black" />
            </div>
          </div>

          {/* Tonearm (static visual) */}
          <div className="absolute top-0 right-8 w-1 h-32 bg-gradient-to-b from-gray-600 to-gray-800 rounded-full origin-top" style={{ transform: "rotate(15deg)" }} />
        </div>

        {/* Track Info */}
        <div className="text-center mb-4">
          <div className="text-white font-bold text-lg mb-1">DECK {d.id}</div>
          <div className="text-gray-400 text-sm truncate px-4">
            {hasTrack ? d.track!.name : "No Track Loaded"}
          </div>
          <div className="flex items-center justify-center gap-2 mt-2">
            {hasTrack && d.track!.bpm && (
              <Badge className="bg-red-600 text-white border-0">
                {d.track!.bpm} BPM
              </Badge>
            )}
            <Badge variant="outline" className="text-gray-300 border-gray-600">
              {d.playbackRate.toFixed(2)}x
            </Badge>
          </div>
        </div>

        {/* Waveform */}
        <div className="mb-4">
          <Waveform nodes={nodes} />
        </div>

        {/* Time Display */}
        <div className="flex items-center justify-between text-white font-mono text-sm mb-4 px-2">
          <span>{formatTime(d.positionSec)}</span>
          <span className="text-gray-400">{hasTrack ? formatTime(d.track!.duration) : "--:--"}</span>
        </div>

        {/* VU Meter */}
        <div className="mb-4">
          <Meter nodes={nodes} />
        </div>

        {/* Transport Controls */}
        <div className="flex items-center justify-center gap-3 mb-4">
          <Button
            variant="outline"
            size="sm"
            className="rounded-full w-12 h-12 border-gray-600 hover:bg-gray-800"
            onClick={() => nudge(d.id, -2)}
            disabled={!hasTrack}
          >
            <SkipBack className="h-5 w-5" />
          </Button>
          <Button
            className="rounded-full w-16 h-16 bg-red-600 hover:bg-red-700 active:bg-red-800 border-0 shadow-lg transition-all"
            onClick={(e) => {
              e.preventDefault();
              e.stopPropagation();
              togglePlay(d.id);
            }}
            disabled={!hasTrack}
            type="button"
          >
            {d.isPlaying ? <Pause className="h-6 w-6" /> : <Play className="h-6 w-6 ml-1" />}
          </Button>
          <Button
            variant="outline"
            size="sm"
            className="rounded-full w-12 h-12 border-gray-600 hover:bg-gray-800"
            onClick={() => nudge(d.id, +2)}
            disabled={!hasTrack}
          >
            <SkipForward className="h-5 w-5" />
          </Button>
          <Button
            variant="outline"
            size="sm"
            className="rounded-full w-12 h-12 border-gray-600 hover:bg-gray-800"
            onClick={() => resetDeck(d.id)}
            disabled={!hasTrack}
          >
            <RotateCcw className="h-5 w-5" />
          </Button>
        </div>

        {/* File Input */}
        <div className="mb-4">
          <Input
            type="file"
            accept="audio/*"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) loadFileToDeck(d.id, f);
            }}
            className="bg-gray-800 border-gray-600 text-white file:bg-gray-700 file:text-white file:border-0"
          />
        </div>

        {/* Volume Fader */}
        <div className="mb-4">
          <div className="h-40">
            <VolumeFader
              value={d.volume}
              min={0}
              max={1}
              step={0.01}
              onChange={(v) => setDeckParam(d.id, { volume: v })}
              label="VOLUME"
              valueLabel={`${Math.round(d.volume * 100)}%`}
            />
          </div>
        </div>

        {/* EQ Section */}
        <div className="grid grid-cols-3 gap-3">
          <VerticalFader
            value={d.eqLow}
            min={-12}
            max={12}
            step={1}
            onChange={(v) => setDeckParam(d.id, { eqLow: v })}
            label="LOW"
            valueLabel={d.eqLow > 0 ? `+${d.eqLow.toFixed(0)}` : d.eqLow.toFixed(0)}
            className="h-24"
          />
          <VerticalFader
            value={d.eqMid}
            min={-12}
            max={12}
            step={1}
            onChange={(v) => setDeckParam(d.id, { eqMid: v })}
            label="MID"
            valueLabel={d.eqMid > 0 ? `+${d.eqMid.toFixed(0)}` : d.eqMid.toFixed(0)}
            className="h-24"
          />
          <VerticalFader
            value={d.eqHigh}
            min={-12}
            max={12}
            step={1}
            onChange={(v) => setDeckParam(d.id, { eqHigh: v })}
            label="HIGH"
            valueLabel={d.eqHigh > 0 ? `+${d.eqHigh.toFixed(0)}` : d.eqHigh.toFixed(0)}
            className="h-24"
          />
        </div>

        {/* Filter & FX */}
        <div className="mt-4 space-y-2">
          <div className="flex items-center justify-between">
            <Label className="text-white text-xs">FILTER</Label>
            <Switch
              checked={d.filterOn}
              onCheckedChange={(v) => setDeckParam(d.id, { filterOn: v })}
              className="data-[state=checked]:bg-red-600"
            />
          </div>
          <div className="flex items-center justify-between">
            <Label className="text-white text-xs">DELAY</Label>
            <Switch
              checked={d.delayOn}
              onCheckedChange={(v) => setDeckParam(d.id, { delayOn: v })}
              className="data-[state=checked]:bg-red-600"
            />
          </div>
        </div>
      </div>
    );
  };

  return (
    <div className="min-h-screen w-full bg-gradient-to-b from-gray-950 via-black to-gray-950 p-4 md:p-6">
      <div className="mx-auto max-w-[1800px]">
        {/* Header */}
        <div className="mb-6 flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div>
            <h1 className="text-3xl md:text-4xl font-bold tracking-tight text-white mb-2">AI DJ STUDIO</h1>
            <p className="text-sm text-gray-400">
              Professional DJ mixing with AI-powered transitions
            </p>
          </div>
          <div className="flex items-center gap-3">
            <Button 
              className="rounded-lg bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-700 hover:to-pink-700 text-white border-0 shadow-lg" 
              onClick={performAIDJ}
              size="lg"
            >
              <Wand2 className="h-5 w-5 mr-2" /> AI DJ
            </Button>
            <div className="flex items-center gap-2 rounded-lg border border-gray-700 bg-gray-900/50 px-3 py-2">
              <Label className="text-white text-sm">Auto-fade</Label>
              <Switch checked={autoFade} onCheckedChange={setAutoFade} className="data-[state=checked]:bg-red-600" />
            </div>
            <div className="flex items-center gap-2 rounded-lg border border-gray-700 bg-gray-900/50 px-3 py-2">
              <Label className="text-white text-sm">Full auto</Label>
              <Switch checked={fullAuto} onCheckedChange={setFullAuto} className="data-[state=checked]:bg-red-600" />
            </div>
            <div className="flex items-center gap-2 rounded-lg border border-green-700 bg-green-900/30 px-3 py-2">
              <Label className="text-white text-sm">Continuous</Label>
              <Switch checked={continuousMode} onCheckedChange={setContinuousMode} className="data-[state=checked]:bg-green-600" />
            </div>
          </div>
        </div>

        {/* Main DJ Set Layout */}
        <div className="grid grid-cols-1 lg:grid-cols-[1fr_400px_1fr] gap-4 mb-6">
          {/* Deck A */}
          <div>
            <Turntable d={deckA} nodes={deckARef.current} />
          </div>

          {/* Mixer Section */}
          <div className="bg-gradient-to-b from-gray-900 to-black rounded-lg p-6 border-2 border-gray-800 shadow-2xl">
            <div className="text-center mb-6">
              <h2 className="text-2xl font-bold text-white mb-1">MIXER</h2>
              <div className="text-xs text-gray-400">PROFESSIONAL DJ MIXER</div>
            </div>

            {/* Crossfader */}
            <div className="mb-6">
              <div className="flex items-center justify-between text-white text-xs mb-3">
                <span className="font-bold">CROSSFADER</span>
                <span className="text-gray-400">
                  {crossfader <= 0.02 ? "A" : crossfader >= 0.98 ? "B" : "A ↔ B"}
                </span>
              </div>
              <div className="h-12 bg-gray-800 rounded-lg border-2 border-gray-700 flex items-center justify-center px-2">
                <Slider
                  value={[crossfader]}
                  min={0}
                  max={1}
                  step={0.001}
                  onValueChange={(v) => setCrossfader(v[0])}
                  className="w-full"
                />
              </div>
              <div className="flex justify-between mt-2">
                <span className="text-red-500 text-xs font-bold">DECK A</span>
                <span className="text-blue-500 text-xs font-bold">DECK B</span>
              </div>
            </div>

            {/* Master Volume */}
            <div className="mb-6">
              <div className="h-48 flex items-center justify-center">
                <VolumeFader
                  value={master}
                  min={0}
                  max={1}
                  step={0.01}
                  onChange={(v) => setMaster(v)}
                  label="MASTER"
                  valueLabel={`${Math.round(master * 100)}%`}
                />
              </div>
            </div>

            {/* AI Status */}
            <div className="bg-gray-900/50 rounded-lg border border-gray-700 p-3 mb-4">
              <div className="text-white text-xs font-bold mb-1">AI STATUS</div>
              <div className="text-gray-400 text-xs leading-relaxed">{aiNote}</div>
            </div>

            {/* Audio Engine Status */}
            {!ready && (
              <div className="bg-yellow-900/30 border border-yellow-700 rounded-lg p-3">
                <div className="text-yellow-200 text-xs font-bold mb-1">AUDIO ENGINE</div>
                <div className="text-yellow-300/80 text-xs mb-2">
                  Browser requires user gesture to start audio
                </div>
                <Button 
                  className="w-full rounded-lg bg-yellow-600 hover:bg-yellow-700 text-white border-0" 
                  onClick={initAudio}
                  size="sm"
                >
                  Start Audio Engine
                </Button>
              </div>
            )}
          </div>

          {/* Deck B */}
          <div>
            <Turntable d={deckB} nodes={deckBRef.current} />
          </div>
        </div>

        {/* Playlist Queue Section */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 mb-6">
          <PlaylistQueue
            ref={playlistRef}
            audioContext={ctxRef.current}
            currentTrack={
              crossfader < 0.5
                ? deckA.track
                  ? { name: deckA.track.name, bpm: deckA.track.bpm, energy: deckA.track.rms }
                  : null
                : deckB.track
                ? { name: deckB.track.name, bpm: deckB.track.bpm, energy: deckB.track.rms }
                : null
            }
            currentEmbedding={crossfader < 0.5 ? deckAEmbedding : deckBEmbedding}
            onSelectTrack={handleQueueTrackSelect}
            onAIRecommendation={handleAiRecommendation}
            onQueueChange={setQueue}
            autoMode={continuousMode}
          />

          {/* Info Card */}
          <Card className="bg-gray-900/50 border-gray-800 rounded-lg">
            <CardHeader className="pb-2">
              <CardTitle className="text-white text-base">How to Use</CardTitle>
            </CardHeader>
            <CardContent className="text-sm text-gray-400 space-y-2">
              <ol className="list-decimal pl-5 space-y-1">
                <li>Click <span className="text-white">Start Audio Engine</span> (required once by the browser).</li>
                <li>Add up to <span className="text-white">10 tracks</span> to the Playlist Queue.</li>
                <li>Click <span className="text-white">Load AI</span> to enable intelligent song selection.</li>
                <li>Load a track to Deck A and press <span className="text-white">Play</span>.</li>
                <li>Enable <span className="text-green-400">Continuous</span> mode for auto-advancement.</li>
                <li>The AI will automatically pick and transition to the next best track!</li>
              </ol>
              <div className="mt-4 p-3 bg-green-900/20 border border-green-700/50 rounded-lg">
                <div className="text-green-400 font-semibold text-xs mb-1">Continuous Mode</div>
                <p className="text-xs text-green-300/80">
                  When enabled, the AI automatically:
                </p>
                <ul className="text-xs text-green-300/80 mt-2 space-y-1">
                  <li>• Monitors the playing track's position</li>
                  <li>• Picks the best next track ~30 seconds before end</li>
                  <li>• Loads it to the opposite deck</li>
                  <li>• Performs a smooth DJ transition</li>
                  <li>• Removes played tracks from queue</li>
                </ul>
              </div>
              <div className="mt-3 p-3 bg-purple-900/20 border border-purple-700/50 rounded-lg">
                <div className="text-purple-400 font-semibold text-xs mb-1">AI Song Selection</div>
                <p className="text-xs text-purple-300/80">
                  Tracks are analyzed for:
                </p>
                <ul className="text-xs text-purple-300/80 mt-2 space-y-1">
                  <li>• <strong>Musical similarity</strong> - Similar vibe and sound</li>
                  <li>• <strong>BPM compatibility</strong> - Mixable tempos</li>
                  <li>• <strong>Energy flow</strong> - Smooth energy transitions</li>
                </ul>
              </div>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}