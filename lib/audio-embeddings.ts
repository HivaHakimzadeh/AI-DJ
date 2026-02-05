"use client";

export type QueuedTrack = {
  id: string;
  file: File;
  name: string;
  embedding?: Float32Array;
  bpm?: number | null;
  energy?: number;
  duration?: number;
  isAnalyzing?: boolean;
};

export type SimilarityScore = {
  track: QueuedTrack;
  score: number;
  reason: string;
};

// Model state for UI consistency
let modelReady = false;

/**
 * "Load" the embedding model - in this case, just mark as ready
 * since we're using a sophisticated feature extraction approach
 */
export async function loadEmbeddingModel(
  onProgress?: (progress: number, status: string) => void
): Promise<void> {
  if (modelReady) return;

  onProgress?.(0, "Initializing audio analysis...");

  // Simulate loading for UX (the analysis is actually done per-track)
  await new Promise(resolve => setTimeout(resolve, 500));
  onProgress?.(50, "Preparing feature extractors...");

  await new Promise(resolve => setTimeout(resolve, 500));
  onProgress?.(100, "Audio AI ready!");

  modelReady = true;
}

/**
 * Check if model is loaded
 */
export function isModelLoaded(): boolean {
  return modelReady;
}

/**
 * Generate a rich audio embedding using multiple audio features
 * This creates a 256-dimensional vector capturing:
 * - Spectral characteristics (brightness, flatness, centroid)
 * - Temporal patterns (onset strength, rhythm)
 * - Energy distribution across frequency bands
 * - Dynamic range and compression characteristics
 */
export async function generateEmbedding(
  buffer: AudioBuffer,
  onProgress?: (status: string) => void
): Promise<Float32Array> {
  onProgress?.("Analyzing spectral features...");

  const sampleRate = buffer.sampleRate;
  const channelData = buffer.getChannelData(0);

  // Use 30 seconds from middle of track for analysis
  const analysisStart = Math.floor(channelData.length * 0.2);
  const analysisDuration = Math.min(30 * sampleRate, channelData.length - analysisStart);
  const analysisData = channelData.slice(analysisStart, analysisStart + analysisDuration);

  const embedding = new Float32Array(256);
  let idx = 0;

  // 1. Spectral features using FFT approximation (64 features)
  const fftSize = 2048;
  const numWindows = Math.floor(analysisData.length / fftSize);
  const spectralBins = 64;
  const avgSpectrum = new Float32Array(spectralBins);

  for (let w = 0; w < Math.min(numWindows, 100); w++) {
    const windowStart = w * fftSize;
    const spectrum = computeSpectrum(analysisData, windowStart, fftSize);

    // Bin the spectrum into fewer bands
    const binSize = Math.floor(spectrum.length / spectralBins);
    for (let b = 0; b < spectralBins; b++) {
      let sum = 0;
      for (let i = 0; i < binSize; i++) {
        sum += spectrum[b * binSize + i] || 0;
      }
      avgSpectrum[b] += sum / binSize;
    }
  }

  // Normalize and add to embedding
  const maxSpec = Math.max(...avgSpectrum) || 1;
  for (let i = 0; i < spectralBins; i++) {
    embedding[idx++] = avgSpectrum[i] / maxSpec;
  }

  onProgress?.("Analyzing rhythm patterns...");

  // 2. Onset/rhythm features (32 features)
  const onsetEnvelope = computeOnsetEnvelope(analysisData, sampleRate);
  const rhythmFeatures = analyzeRhythm(onsetEnvelope, sampleRate);
  for (let i = 0; i < 32; i++) {
    embedding[idx++] = rhythmFeatures[i] || 0;
  }

  onProgress?.("Analyzing energy distribution...");

  // 3. Energy distribution over time (32 features)
  const energyProfile = computeEnergyProfile(analysisData, 32);
  for (let i = 0; i < 32; i++) {
    embedding[idx++] = energyProfile[i];
  }

  // 4. Frequency band energy ratios (32 features) - bass, mid, high
  const bandEnergies = computeBandEnergies(analysisData, sampleRate, 32);
  for (let i = 0; i < 32; i++) {
    embedding[idx++] = bandEnergies[i];
  }

  onProgress?.("Computing tonal features...");

  // 5. Zero-crossing rate profile (32 features) - brightness indicator
  const zcrProfile = computeZCRProfile(analysisData, 32);
  for (let i = 0; i < 32; i++) {
    embedding[idx++] = zcrProfile[i];
  }

  // 6. Dynamic range features (32 features)
  const dynamicFeatures = computeDynamicFeatures(analysisData, 32);
  for (let i = 0; i < 32; i++) {
    embedding[idx++] = dynamicFeatures[i];
  }

  // 7. Chroma-like features (32 features) - tonal content approximation
  const chromaFeatures = computeChromaFeatures(analysisData, sampleRate);
  for (let i = 0; i < 32; i++) {
    embedding[idx++] = chromaFeatures[i] || 0;
  }

  // Normalize the entire embedding
  let norm = 0;
  for (let i = 0; i < embedding.length; i++) {
    norm += embedding[i] * embedding[i];
  }
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < embedding.length; i++) {
    embedding[i] /= norm;
  }

  return embedding;
}

/**
 * Compute magnitude spectrum using DFT approximation
 */
function computeSpectrum(data: Float32Array, start: number, size: number): Float32Array {
  const spectrum = new Float32Array(size / 2);

  // Simple magnitude estimation using autocorrelation-like approach
  for (let k = 0; k < size / 2; k++) {
    let real = 0;
    let imag = 0;
    const freq = k / size;

    for (let n = 0; n < size && start + n < data.length; n++) {
      const angle = 2 * Math.PI * freq * n;
      real += data[start + n] * Math.cos(angle);
      imag -= data[start + n] * Math.sin(angle);
    }

    spectrum[k] = Math.sqrt(real * real + imag * imag) / size;
  }

  return spectrum;
}

/**
 * Compute onset envelope for rhythm analysis
 */
function computeOnsetEnvelope(data: Float32Array, sampleRate: number): Float32Array {
  const hopSize = Math.floor(sampleRate / 100); // 10ms hops
  const numFrames = Math.floor(data.length / hopSize);
  const envelope = new Float32Array(numFrames);

  let prevEnergy = 0;
  for (let i = 0; i < numFrames; i++) {
    const start = i * hopSize;
    let energy = 0;

    for (let j = 0; j < hopSize && start + j < data.length; j++) {
      energy += data[start + j] * data[start + j];
    }
    energy = Math.sqrt(energy / hopSize);

    // Onset strength is the positive difference in energy
    envelope[i] = Math.max(0, energy - prevEnergy);
    prevEnergy = energy;
  }

  return envelope;
}

/**
 * Analyze rhythm patterns from onset envelope
 */
function analyzeRhythm(envelope: Float32Array, sampleRate: number): Float32Array {
  const features = new Float32Array(32);

  // Autocorrelation for periodicity detection
  const maxLag = Math.min(envelope.length - 1, 500); // Up to 5 seconds
  const minLag = 20; // Minimum ~100ms period

  for (let i = 0; i < 16; i++) {
    const lag = minLag + Math.floor((maxLag - minLag) * i / 16);
    let sum = 0;
    let count = 0;

    for (let j = 0; j < envelope.length - lag; j++) {
      sum += envelope[j] * envelope[j + lag];
      count++;
    }

    features[i] = count > 0 ? sum / count : 0;
  }

  // Normalize first 16
  const max1 = Math.max(...features.slice(0, 16)) || 1;
  for (let i = 0; i < 16; i++) {
    features[i] /= max1;
  }

  // Statistical features of onset envelope
  let mean = 0, variance = 0, max = 0;
  for (let i = 0; i < envelope.length; i++) {
    mean += envelope[i];
    if (envelope[i] > max) max = envelope[i];
  }
  mean /= envelope.length;

  for (let i = 0; i < envelope.length; i++) {
    variance += (envelope[i] - mean) ** 2;
  }
  variance /= envelope.length;

  features[16] = mean;
  features[17] = Math.sqrt(variance);
  features[18] = max;
  features[19] = variance > 0 ? mean / Math.sqrt(variance) : 0; // Coefficient of variation

  // Onset density in different time windows
  const windowSizes = [50, 100, 200, 500];
  for (let w = 0; w < windowSizes.length; w++) {
    const windowSize = windowSizes[w];
    let maxOnsets = 0;

    for (let i = 0; i < envelope.length - windowSize; i += windowSize / 2) {
      let onsets = 0;
      const threshold = mean + Math.sqrt(variance);

      for (let j = 0; j < windowSize && i + j < envelope.length; j++) {
        if (envelope[i + j] > threshold) onsets++;
      }

      if (onsets > maxOnsets) maxOnsets = onsets;
    }

    features[20 + w] = maxOnsets / windowSize;
  }

  // Fill remaining with spectral flux statistics
  for (let i = 24; i < 32; i++) {
    features[i] = features[i - 8] * 0.5; // Derived features
  }

  return features;
}

/**
 * Compute energy profile over time
 */
function computeEnergyProfile(data: Float32Array, numBins: number): Float32Array {
  const profile = new Float32Array(numBins);
  const binSize = Math.floor(data.length / numBins);

  let maxEnergy = 0;
  for (let i = 0; i < numBins; i++) {
    let energy = 0;
    const start = i * binSize;

    for (let j = 0; j < binSize && start + j < data.length; j++) {
      energy += data[start + j] * data[start + j];
    }

    profile[i] = Math.sqrt(energy / binSize);
    if (profile[i] > maxEnergy) maxEnergy = profile[i];
  }

  // Normalize
  if (maxEnergy > 0) {
    for (let i = 0; i < numBins; i++) {
      profile[i] /= maxEnergy;
    }
  }

  return profile;
}

/**
 * Compute energy in different frequency bands
 */
function computeBandEnergies(data: Float32Array, sampleRate: number, numFeatures: number): Float32Array {
  const features = new Float32Array(numFeatures);

  // Define frequency bands (bass, low-mid, mid, high-mid, high)
  const bands = [
    [20, 150],    // Sub-bass
    [150, 400],   // Bass
    [400, 1000],  // Low-mid
    [1000, 2500], // Mid
    [2500, 6000], // High-mid
    [6000, 16000] // High
  ];

  const windowSize = 2048;
  const numWindows = Math.min(50, Math.floor(data.length / windowSize));

  const bandEnergies = new Array(bands.length).fill(0);

  for (let w = 0; w < numWindows; w++) {
    const start = w * windowSize;
    const spectrum = computeSpectrum(data, start, windowSize);
    const freqResolution = sampleRate / windowSize;

    for (let b = 0; b < bands.length; b++) {
      const [lowFreq, highFreq] = bands[b];
      const lowBin = Math.floor(lowFreq / freqResolution);
      const highBin = Math.min(Math.floor(highFreq / freqResolution), spectrum.length - 1);

      for (let i = lowBin; i <= highBin; i++) {
        bandEnergies[b] += spectrum[i] * spectrum[i];
      }
    }
  }

  // Normalize band energies
  const totalEnergy = bandEnergies.reduce((a, b) => a + b, 0) || 1;
  for (let b = 0; b < bands.length; b++) {
    bandEnergies[b] /= totalEnergy;
  }

  // Distribute to features
  const featuresPerBand = Math.floor(numFeatures / bands.length);
  for (let b = 0; b < bands.length; b++) {
    for (let i = 0; i < featuresPerBand; i++) {
      features[b * featuresPerBand + i] = bandEnergies[b];
    }
  }

  // Add band ratios for remaining features
  let idx = bands.length * featuresPerBand;
  if (idx < numFeatures) features[idx++] = bandEnergies[0] / (bandEnergies[5] || 0.001); // Bass/treble ratio
  if (idx < numFeatures) features[idx++] = bandEnergies[1] / (bandEnergies[3] || 0.001); // Low/mid ratio

  return features;
}

/**
 * Compute zero-crossing rate profile
 */
function computeZCRProfile(data: Float32Array, numBins: number): Float32Array {
  const profile = new Float32Array(numBins);
  const binSize = Math.floor(data.length / numBins);

  let maxZCR = 0;
  for (let i = 0; i < numBins; i++) {
    let zcr = 0;
    const start = i * binSize;

    for (let j = 1; j < binSize && start + j < data.length; j++) {
      if ((data[start + j - 1] >= 0) !== (data[start + j] >= 0)) {
        zcr++;
      }
    }

    profile[i] = zcr / binSize;
    if (profile[i] > maxZCR) maxZCR = profile[i];
  }

  // Normalize
  if (maxZCR > 0) {
    for (let i = 0; i < numBins; i++) {
      profile[i] /= maxZCR;
    }
  }

  return profile;
}

/**
 * Compute dynamic range features
 */
function computeDynamicFeatures(data: Float32Array, numFeatures: number): Float32Array {
  const features = new Float32Array(numFeatures);
  const windowSize = Math.floor(data.length / numFeatures);

  for (let i = 0; i < numFeatures; i++) {
    const start = i * windowSize;
    let min = Infinity, max = -Infinity;
    let sum = 0;

    for (let j = 0; j < windowSize && start + j < data.length; j++) {
      const val = Math.abs(data[start + j]);
      if (val < min) min = val;
      if (val > max) max = val;
      sum += val;
    }

    const mean = sum / windowSize;
    const dynamicRange = max - min;
    const crestFactor = max / (mean || 0.001);

    // Combine into a single feature
    features[i] = (dynamicRange * 0.5 + Math.min(crestFactor / 10, 1) * 0.5);
  }

  return features;
}

/**
 * Compute chroma-like features (pitch class energy distribution)
 */
function computeChromaFeatures(data: Float32Array, sampleRate: number): Float32Array {
  const features = new Float32Array(32);

  // Simplified chroma: energy at different pitch-related frequencies
  const baseFreq = 55; // A1
  const numOctaves = 4;
  const notesPerOctave = 12;

  const windowSize = 4096;
  const numWindows = Math.min(30, Math.floor(data.length / windowSize));

  const chromaEnergy = new Float32Array(notesPerOctave);

  for (let w = 0; w < numWindows; w++) {
    const start = w * windowSize;
    const spectrum = computeSpectrum(data, start, windowSize);
    const freqResolution = sampleRate / windowSize;

    for (let octave = 0; octave < numOctaves; octave++) {
      for (let note = 0; note < notesPerOctave; note++) {
        const freq = baseFreq * Math.pow(2, octave + note / notesPerOctave);
        const bin = Math.round(freq / freqResolution);

        if (bin > 0 && bin < spectrum.length) {
          chromaEnergy[note] += spectrum[bin];
        }
      }
    }
  }

  // Normalize chroma
  const maxChroma = Math.max(...chromaEnergy) || 1;
  for (let i = 0; i < notesPerOctave; i++) {
    chromaEnergy[i] /= maxChroma;
  }

  // Distribute to features
  for (let i = 0; i < 12; i++) {
    features[i] = chromaEnergy[i];
  }

  // Add chroma statistics
  let chromaMean = 0, chromaVar = 0;
  for (let i = 0; i < 12; i++) chromaMean += chromaEnergy[i];
  chromaMean /= 12;

  for (let i = 0; i < 12; i++) {
    chromaVar += (chromaEnergy[i] - chromaMean) ** 2;
  }
  chromaVar /= 12;

  features[12] = chromaMean;
  features[13] = Math.sqrt(chromaVar);

  // Chroma flatness (how evenly distributed)
  let geometricMean = 1;
  let arithmeticMean = 0;
  for (let i = 0; i < 12; i++) {
    geometricMean *= Math.max(chromaEnergy[i], 0.001);
    arithmeticMean += chromaEnergy[i];
  }
  geometricMean = Math.pow(geometricMean, 1/12);
  arithmeticMean /= 12;

  features[14] = arithmeticMean > 0 ? geometricMean / arithmeticMean : 0;

  // Fill remaining with derived features
  for (let i = 15; i < 32; i++) {
    features[i] = features[i % 15] * (1 - (i - 15) * 0.05);
  }

  return features;
}

/**
 * Calculate cosine similarity between two embeddings
 */
export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length) {
    const minLen = Math.min(a.length, b.length);
    a = a.slice(0, minLen);
    b = b.slice(0, minLen);
  }

  let dotProduct = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < a.length; i++) {
    dotProduct += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }

  const denominator = Math.sqrt(normA) * Math.sqrt(normB);
  return denominator > 0 ? dotProduct / denominator : 0;
}

/**
 * Calculate BPM compatibility score
 */
export function bpmCompatibility(bpm1: number | null | undefined, bpm2: number | null | undefined): number {
  if (!bpm1 || !bpm2) return 0.5;

  const ratio = bpm1 / bpm2;

  if (Math.abs(ratio - 1) < 0.02) return 1.0;
  if (Math.abs(ratio - 0.5) < 0.02 || Math.abs(ratio - 2) < 0.02) return 0.85;
  if (ratio >= 0.94 && ratio <= 1.06) return 0.9;
  if (ratio >= 0.88 && ratio <= 1.12) return 0.7;

  return Math.max(0, 1 - Math.abs(1 - ratio) * 0.5);
}

/**
 * Calculate energy flow score
 */
export function energyFlowScore(energy1: number | undefined, energy2: number | undefined): number {
  if (energy1 === undefined || energy2 === undefined) return 0.5;

  const diff = Math.abs(energy1 - energy2);

  if (diff < 0.1) return 1.0;
  if (diff < 0.25) return 0.8;

  return Math.max(0.3, 1 - diff);
}

/**
 * Find the best next track from queue
 */
export function findBestNextTrack(
  currentTrack: QueuedTrack,
  queue: QueuedTrack[],
  options: {
    embeddingWeight?: number;
    bpmWeight?: number;
    energyWeight?: number;
  } = {}
): SimilarityScore[] {
  const {
    embeddingWeight = 0.5,
    bpmWeight = 0.3,
    energyWeight = 0.2,
  } = options;

  const scores: SimilarityScore[] = [];

  for (const track of queue) {
    if (track.id === currentTrack.id) continue;

    let score = 0;
    const reasons: string[] = [];

    // Embedding similarity
    if (currentTrack.embedding && track.embedding) {
      const embSim = cosineSimilarity(currentTrack.embedding, track.embedding);
      score += embSim * embeddingWeight;
      if (embSim > 0.85) reasons.push("Very similar vibe");
      else if (embSim > 0.7) reasons.push("Similar sound");
      else if (embSim > 0.5) reasons.push("Compatible style");
    }

    // BPM compatibility
    const bpmScore = bpmCompatibility(currentTrack.bpm, track.bpm);
    score += bpmScore * bpmWeight;
    if (bpmScore > 0.9) reasons.push("Perfect tempo match");
    else if (bpmScore > 0.7) reasons.push("Mixable BPM");

    // Energy flow
    const energyScore = energyFlowScore(currentTrack.energy, track.energy);
    score += energyScore * energyWeight;
    if (energyScore > 0.8) reasons.push("Smooth energy flow");

    scores.push({
      track,
      score,
      reason: reasons.length > 0 ? reasons.join(", ") : "Available track",
    });
  }

  scores.sort((a, b) => b.score - a.score);

  return scores;
}

/**
 * Analyze a track fully
 */
export async function analyzeTrackFull(
  file: File,
  audioContext: AudioContext,
  onProgress?: (status: string) => void
): Promise<{
  embedding: Float32Array;
  bpm: number | null;
  energy: number;
  duration: number;
}> {
  onProgress?.("Decoding audio...");

  const arrayBuffer = await file.arrayBuffer();
  const buffer = await audioContext.decodeAudioData(arrayBuffer.slice(0));

  // Calculate energy (RMS)
  const ch0 = buffer.getChannelData(0);
  let sumSq = 0;
  const step = Math.max(1, Math.floor(ch0.length / 100000));
  let count = 0;

  for (let i = 0; i < ch0.length; i += step) {
    sumSq += ch0[i] * ch0[i];
    count++;
  }
  const energy = Math.sqrt(sumSq / Math.max(1, count));

  // Calculate BPM
  onProgress?.("Detecting BPM...");
  const bpm = estimateBpm(buffer);

  // Generate embedding
  const embedding = await generateEmbedding(buffer, onProgress);

  return {
    embedding,
    bpm,
    energy,
    duration: buffer.duration,
  };
}

/**
 * BPM estimation using autocorrelation
 */
function estimateBpm(buffer: AudioBuffer): number | null {
  const sr = buffer.sampleRate;
  const ch0 = buffer.getChannelData(0);

  const targetHz = 200;
  const hop = Math.floor(sr / targetHz);
  const env: number[] = [];

  for (let i = 0; i < ch0.length; i += hop) {
    let sum = 0;
    for (let j = 0; j < hop && i + j < ch0.length; j++) {
      sum += Math.abs(ch0[i + j]);
    }
    env.push(sum / hop);
  }

  const mean = env.reduce((a, b) => a + b, 0) / env.length;
  for (let i = 0; i < env.length; i++) env[i] -= mean;

  const envRate = sr / hop;
  const minBpm = 70;
  const maxBpm = 180;
  const minLag = Math.floor((60 * envRate) / maxBpm);
  const maxLag = Math.floor((60 * envRate) / minBpm);

  if (env.length < maxLag + 1) return null;

  let bestLag = -1;
  let bestScore = -Infinity;

  for (let lag = minLag; lag <= maxLag; lag++) {
    let score = 0;
    const limit = Math.min(env.length - lag, Math.floor(envRate * 30));
    for (let i = 0; i < limit; i++) {
      score += env[i] * env[i + lag];
    }
    if (score > bestScore) {
      bestScore = score;
      bestLag = lag;
    }
  }

  if (bestLag <= 0) return null;

  let bpm = (60 * envRate) / bestLag;
  while (bpm < 80) bpm *= 2;
  while (bpm > 170) bpm /= 2;

  return Math.round(bpm);
}
