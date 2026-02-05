"use client";

import React, { useState, useCallback, useEffect, useImperativeHandle, forwardRef } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import {
  Music2,
  Trash2,
  Loader2,
  Sparkles,
  Upload,
  Brain,
  CheckCircle,
  Zap,
} from "lucide-react";
import {
  QueuedTrack,
  SimilarityScore,
  loadEmbeddingModel,
  isModelLoaded,
  analyzeTrackFull,
  findBestNextTrack,
} from "@/lib/audio-embeddings";

export type PlaylistQueueRef = {
  getQueue: () => QueuedTrack[];
  getBestNextTrack: (currentTrack: QueuedTrack) => QueuedTrack | null;
  removeTrack: (id: string) => void;
  isReady: () => boolean;
};

type PlaylistQueueProps = {
  audioContext: AudioContext | null;
  currentTrack?: { name: string; bpm: number | null; energy?: number } | null;
  currentEmbedding?: Float32Array;
  onSelectTrack: (track: QueuedTrack, deckId: "A" | "B") => void;
  onAIRecommendation?: (track: QueuedTrack) => void;
  onQueueChange?: (queue: QueuedTrack[]) => void;
  autoMode?: boolean;
};

export const PlaylistQueue = forwardRef<PlaylistQueueRef, PlaylistQueueProps>(
  function PlaylistQueue(
    {
      audioContext,
      currentTrack,
      currentEmbedding,
      onSelectTrack,
      onAIRecommendation,
      onQueueChange,
      autoMode = false,
    },
    ref
  ) {
    const [queue, setQueue] = useState<QueuedTrack[]>([]);
    const [modelStatus, setModelStatus] = useState<{
      loading: boolean;
      progress: number;
      message: string;
      ready: boolean;
    }>({
      loading: false,
      progress: 0,
      message: "",
      ready: isModelLoaded(),
    });
    const [recommendations, setRecommendations] = useState<SimilarityScore[]>([]);
    const [analyzingId, setAnalyzingId] = useState<string | null>(null);

    // Notify parent when queue changes
    useEffect(() => {
      onQueueChange?.(queue);
    }, [queue, onQueueChange]);

    // Expose methods to parent via ref
    useImperativeHandle(ref, () => ({
      getQueue: () => queue,
      getBestNextTrack: (currentTrack: QueuedTrack) => {
        const analyzed = queue.filter(t => t.embedding && t.id !== currentTrack.id);
        if (analyzed.length === 0) return null;

        const scores = findBestNextTrack(currentTrack, analyzed);
        return scores.length > 0 ? scores[0].track : null;
      },
      removeTrack: (id: string) => {
        setQueue(q => q.filter(t => t.id !== id));
        setRecommendations(r => r.filter(s => s.track.id !== id));
      },
      isReady: () => modelStatus.ready && queue.some(t => t.embedding),
    }));

    // Load AI model
    const handleLoadModel = useCallback(async () => {
      if (modelStatus.ready || modelStatus.loading) return;

      setModelStatus((s) => ({ ...s, loading: true, message: "Starting..." }));

      try {
        await loadEmbeddingModel((progress, status) => {
          setModelStatus((s) => ({
            ...s,
            progress,
            message: status,
          }));
        });
        setModelStatus({
          loading: false,
          progress: 100,
          message: "Ready!",
          ready: true,
        });
      } catch (error) {
        console.error("Failed to load model:", error);
        setModelStatus({
          loading: false,
          progress: 0,
          message: "Failed to load model. Using basic analysis.",
          ready: false,
        });
      }
    }, [modelStatus.ready, modelStatus.loading]);

    // Add files to queue
    const handleAddFiles = useCallback(
      async (files: FileList) => {
        if (!audioContext) return;

        const newTracks: QueuedTrack[] = [];

        for (let i = 0; i < Math.min(files.length, 10 - queue.length); i++) {
          const file = files[i];
          if (!file.type.startsWith("audio/")) continue;

          const track: QueuedTrack = {
            id: `${Date.now()}-${i}-${Math.random().toString(36).substr(2, 9)}`,
            file,
            name: file.name.replace(/\.[^/.]+$/, ""),
            isAnalyzing: true,
          };

          newTracks.push(track);
        }

        if (newTracks.length === 0) return;

        setQueue((q) => [...q, ...newTracks]);

        // Analyze each track
        for (const track of newTracks) {
          setAnalyzingId(track.id);
          try {
            const analysis = await analyzeTrackFull(
              track.file,
              audioContext,
              (status) => {
                setQueue((q) =>
                  q.map((t) =>
                    t.id === track.id ? { ...t, name: `${track.file.name.replace(/\.[^/.]+$/, "")} - ${status}` } : t
                  )
                );
              }
            );

            setQueue((q) =>
              q.map((t) =>
                t.id === track.id
                  ? {
                      ...t,
                      embedding: analysis.embedding,
                      bpm: analysis.bpm,
                      energy: analysis.energy,
                      duration: analysis.duration,
                      isAnalyzing: false,
                      name: track.file.name.replace(/\.[^/.]+$/, ""),
                    }
                  : t
              )
            );
          } catch (error) {
            console.error("Error analyzing track:", error);
            setQueue((q) =>
              q.map((t) =>
                t.id === track.id ? { ...t, isAnalyzing: false } : t
              )
            );
          }
        }
        setAnalyzingId(null);
      },
      [audioContext, queue.length]
    );

    // Remove track from queue
    const handleRemoveTrack = useCallback((id: string) => {
      setQueue((q) => q.filter((t) => t.id !== id));
      setRecommendations((r) => r.filter((s) => s.track.id !== id));
    }, []);

    // Get AI recommendation for next track
    const handleGetRecommendation = useCallback(() => {
      if (!currentTrack || queue.length === 0) return;

      const current: QueuedTrack = {
        id: "current",
        file: new File([], "current"),
        name: currentTrack.name,
        bpm: currentTrack.bpm,
        energy: currentTrack.energy,
        embedding: currentEmbedding,
      };

      const scores = findBestNextTrack(current, queue, {
        embeddingWeight: 0.5,
        bpmWeight: 0.3,
        energyWeight: 0.2,
      });

      setRecommendations(scores);

      if (scores.length > 0 && onAIRecommendation) {
        onAIRecommendation(scores[0].track);
      }
    }, [currentTrack, currentEmbedding, queue, onAIRecommendation]);

    const formatDuration = (sec: number | undefined) => {
      if (!sec) return "--:--";
      const m = Math.floor(sec / 60);
      const s = Math.floor(sec % 60);
      return `${m}:${String(s).padStart(2, "0")}`;
    };

    const analyzedCount = queue.filter(t => t.embedding).length;

    return (
      <Card className="bg-gray-900/80 border-gray-700 rounded-lg">
        <CardHeader className="pb-3">
          <div className="flex items-center justify-between">
            <CardTitle className="text-white text-lg flex items-center gap-2">
              <Music2 className="h-5 w-5" />
              Playlist ({analyzedCount}/{queue.length} ready)
            </CardTitle>
            <div className="flex items-center gap-2">
              {autoMode && (
                <Badge className="bg-green-600/20 text-green-400 border-green-600">
                  <Zap className="h-3 w-3 mr-1" />
                  Auto
                </Badge>
              )}
              {!modelStatus.ready && (
                <Button
                  size="sm"
                  variant="outline"
                  onClick={handleLoadModel}
                  disabled={modelStatus.loading}
                  className="border-purple-600 text-purple-400 hover:bg-purple-900/30"
                >
                  {modelStatus.loading ? (
                    <>
                      <Loader2 className="h-4 w-4 mr-1 animate-spin" />
                      {Math.round(modelStatus.progress)}%
                    </>
                  ) : (
                    <>
                      <Brain className="h-4 w-4 mr-1" />
                      Load AI
                    </>
                  )}
                </Button>
              )}
              {modelStatus.ready && (
                <Badge className="bg-green-600/20 text-green-400 border-green-600">
                  <CheckCircle className="h-3 w-3 mr-1" />
                  AI Ready
                </Badge>
              )}
            </div>
          </div>
          {modelStatus.loading && (
            <div className="mt-2">
              <div className="h-1 bg-gray-700 rounded-full overflow-hidden">
                <div
                  className="h-full bg-purple-600 transition-all duration-300"
                  style={{ width: `${modelStatus.progress}%` }}
                />
              </div>
              <div className="text-xs text-gray-400 mt-1">{modelStatus.message}</div>
            </div>
          )}
        </CardHeader>

        <CardContent className="space-y-3">
          {/* File Upload */}
          <div className="relative">
            <input
              type="file"
              accept="audio/*"
              multiple
              onChange={(e) => e.target.files && handleAddFiles(e.target.files)}
              className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
              disabled={queue.length >= 10}
            />
            <div
              className={`border-2 border-dashed rounded-lg p-4 text-center transition-colors ${
                queue.length >= 10
                  ? "border-gray-700 text-gray-600"
                  : "border-gray-600 hover:border-purple-500 text-gray-400 hover:text-purple-400"
              }`}
            >
              <Upload className="h-6 w-6 mx-auto mb-2" />
              <div className="text-sm">
                {queue.length >= 10
                  ? "Queue full (10 tracks max)"
                  : "Drop audio files here or click to add"}
              </div>
            </div>
          </div>

          {/* AI Recommendation Button */}
          {queue.length > 0 && currentTrack && (
            <Button
              className="w-full bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-700 hover:to-pink-700 text-white"
              onClick={handleGetRecommendation}
            >
              <Sparkles className="h-4 w-4 mr-2" />
              Find Best Next Track
            </Button>
          )}

          {/* Queue List */}
          <div className="space-y-2 max-h-[400px] overflow-y-auto">
            {queue.length === 0 ? (
              <div className="text-center text-gray-500 py-6">
                <Music2 className="h-8 w-8 mx-auto mb-2 opacity-50" />
                <div className="text-sm">No tracks in queue</div>
                <div className="text-xs mt-1">Add up to 10 tracks for AI mixing</div>
              </div>
            ) : (
              queue.map((track, index) => {
                const rec = recommendations.find((r) => r.track.id === track.id);
                const isTop = rec && recommendations.indexOf(rec) === 0;

                return (
                  <div
                    key={track.id}
                    className={`flex items-center gap-3 p-3 rounded-lg border transition-all ${
                      isTop
                        ? "bg-purple-900/30 border-purple-600"
                        : "bg-gray-800/50 border-gray-700 hover:border-gray-600"
                    }`}
                  >
                    {/* Track Number */}
                    <div className="text-gray-500 text-sm w-6 text-center">
                      {track.isAnalyzing ? (
                        <Loader2 className="h-4 w-4 animate-spin mx-auto" />
                      ) : (
                        index + 1
                      )}
                    </div>

                    {/* Track Info */}
                    <div className="flex-1 min-w-0">
                      <div className="text-white text-sm truncate">{track.name}</div>
                      <div className="flex items-center gap-2 mt-1">
                        {track.bpm && (
                          <Badge variant="outline" className="text-xs border-gray-600 text-gray-400">
                            {track.bpm} BPM
                          </Badge>
                        )}
                        {track.duration && (
                          <span className="text-xs text-gray-500">
                            {formatDuration(track.duration)}
                          </span>
                        )}
                        {track.embedding && (
                          <Badge className="text-xs bg-green-900/30 text-green-400 border-green-700">
                            Ready
                          </Badge>
                        )}
                      </div>
                      {rec && (
                        <div className="text-xs text-purple-400 mt-1 flex items-center gap-1">
                          <Sparkles className="h-3 w-3" />
                          {rec.reason} ({Math.round(rec.score * 100)}% match)
                        </div>
                      )}
                    </div>

                    {/* Actions */}
                    <div className="flex items-center gap-1">
                      {isTop && (
                        <Badge className="bg-purple-600 text-white border-0 mr-1">
                          Best
                        </Badge>
                      )}
                      <Button
                        size="sm"
                        variant="ghost"
                        className="h-8 w-8 p-0 text-gray-400 hover:text-white hover:bg-gray-700"
                        onClick={() => onSelectTrack(track, "A")}
                        title="Load to Deck A"
                      >
                        A
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        className="h-8 w-8 p-0 text-gray-400 hover:text-white hover:bg-gray-700"
                        onClick={() => onSelectTrack(track, "B")}
                        title="Load to Deck B"
                      >
                        B
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        className="h-8 w-8 p-0 text-red-400 hover:text-red-300 hover:bg-red-900/30"
                        onClick={() => handleRemoveTrack(track.id)}
                      >
                        <Trash2 className="h-4 w-4" />
                      </Button>
                    </div>
                  </div>
                );
              })
            )}
          </div>

          {/* Current Track Info */}
          {currentTrack && (
            <div className="mt-4 p-3 bg-gray-800/50 rounded-lg border border-gray-700">
              <div className="text-xs text-gray-400 mb-1">NOW PLAYING</div>
              <div className="text-white text-sm truncate">{currentTrack.name}</div>
              {currentTrack.bpm && (
                <Badge variant="outline" className="text-xs mt-1 border-gray-600">
                  {currentTrack.bpm} BPM
                </Badge>
              )}
            </div>
          )}
        </CardContent>
      </Card>
    );
  }
);
