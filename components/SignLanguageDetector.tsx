'use client';

import React, { useEffect, useRef, useState, useCallback } from 'react';
import Webcam from 'react-webcam';
import * as tf from '@tensorflow/tfjs';
import {
    FilesetResolver,
    HandLandmarker,
    DrawingUtils,
} from '@mediapipe/tasks-vision';
import { Loader2, Camera, CameraOff, BrainCircuit } from 'lucide-react';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

function cn(...inputs: ClassValue[]) {
    return twMerge(clsx(inputs));
}

// 24 Classes: A-I, K-Y (J and Z excluded usually, or just J)
// Based on training: 0-8 -> A-I, 9->K, ...
const LABELS = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y'
];

export default function SignLanguageDetector() {
    const webcamRef = useRef<Webcam>(null);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const hiddenCanvasRef = useRef<HTMLCanvasElement>(null); // For model input

    const [isModelLoaded, setIsModelLoaded] = useState(false);
    const [webcamRunning, setWebcamRunning] = useState(false);
    const [prediction, setPrediction] = useState<{ label: string, confidence: number } | null>(null);
    const [status, setStatus] = useState<string>('Initializing...');

    const landmarkerRef = useRef<HandLandmarker | null>(null);
    const modelRef = useRef<tf.GraphModel | null>(null);
    // const modelRef = useRef<tf.LayersModel | null>(null); 
    const lastPredictionTime = useRef(0);
    const rafId = useRef<number | null>(null);

    useEffect(() => {
        const loadResources = async () => {
            try {
                setStatus('Loading MediaPipe...');
                const vision = await FilesetResolver.forVisionTasks(
                    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'
                );

                landmarkerRef.current = await HandLandmarker.createFromOptions(vision, {
                    baseOptions: {
                        modelAssetPath: '/models/hand_landmarker.task',
                        delegate: 'GPU',
                    },
                    runningMode: 'VIDEO',
                    numHands: 1,
                    minHandDetectionConfidence: 0.5,
                    minHandPresenceConfidence: 0.5,
                    minTrackingConfidence: 0.5,
                });

                setStatus('Loading TFJS Model...');
                // Load our custom CNN trained on images
                // Note: /model/model.json must exist in public/ folder
                try {
                    // Load as GraphModel (exported from SavedModel)
                    // Add timestamp to prevent caching old model.json
                    modelRef.current = await tf.loadGraphModel(`/model/model.json?v=${new Date().getTime()}`);
                    setStatus('Ready');
                    setIsModelLoaded(true);
                } catch (e) {
                    console.error("Model load failed:", e);
                    setStatus('Model Missing (Check /public/model)');
                }
            } catch (error) {
                console.error('Initialization error:', error);
                setStatus('Failed to load resources');
            }
        };

        loadResources();

        return () => {
            if (rafId.current) cancelAnimationFrame(rafId.current);
        };
    }, []);

    const processFrame = useCallback(() => {
        if (!landmarkerRef.current || !webcamRef.current?.video || !canvasRef.current || !hiddenCanvasRef.current) return;

        const video = webcamRef.current.video;
        const canvas = canvasRef.current;
        const ctx = canvas.getContext('2d');
        const hiddenCtx = hiddenCanvasRef.current.getContext('2d');

        if (!ctx || !hiddenCtx) return;

        if (video.readyState !== 4) {
            rafId.current = requestAnimationFrame(processFrame);
            return;
        }

        // Match canvas size
        const videoWidth = video.videoWidth;
        const videoHeight = video.videoHeight;
        canvas.width = videoWidth;
        canvas.height = videoHeight;

        // Detect hands
        const startTimeMs = performance.now();
        const results = landmarkerRef.current.detectForVideo(video, startTimeMs);

        // Draw overlays on main canvas
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        if (results.landmarks && results.landmarks.length > 0) {
            const landmarks = results.landmarks[0];

            // Draw visible skeleton on user video
            const drawingUtils = new DrawingUtils(ctx);
            drawingUtils.drawConnectors(landmarks, HandLandmarker.HAND_CONNECTIONS, { color: '#00FF00', lineWidth: 3 });
            drawingUtils.drawLandmarks(landmarks, { color: '#FF0000', lineWidth: 2 });

            // 3. Predict from Image Crop (CNN)
            if (modelRef.current && (Date.now() - lastPredictionTime.current > 100)) {

                // Compute Bounding Box
                let minX = 1.0, minY = 1.0, maxX = 0.0, maxY = 0.0;
                for (const lm of landmarks) {
                    if (lm.x < minX) minX = lm.x;
                    if (lm.x > maxX) maxX = lm.x;
                    if (lm.y < minY) minY = lm.y;
                    if (lm.y > maxY) maxY = lm.y;
                }

                // Add Padding
                const padding = 0.05; // 5% padding
                minX = Math.max(0, minX - padding);
                maxX = Math.min(1, maxX + padding);
                minY = Math.max(0, minY - padding);
                maxY = Math.min(1, maxY + padding);

                // Convert to Pixel Coords
                const x = minX * videoWidth;
                const y = minY * videoHeight;
                const w = (maxX - minX) * videoWidth;
                const h = (maxY - minY) * videoHeight;

                // Crop and Resize to 64x64 directly onto hidden canvas
                // Make sure to clear hidden canvas first? (drawImage covers it mostly but good practice)
                hiddenCtx.drawImage(video, x, y, w, h, 0, 0, 64, 64);

                tf.tidy(() => {
                    // Create tensor from hidden canvas (64x64)
                    // Request 1 channel (Grayscale)
                    const imgTensor = tf.browser.fromPixels(hiddenCanvasRef.current!, 1);

                    // Normalize 0-255 -> 0-1
                    const normalized = imgTensor.div(255.0);

                    // Expand batch dim [1, 64, 64, 1]
                    const input = normalized.expandDims(0);

                    const predictionTensor = modelRef.current!.predict(input) as tf.Tensor;
                    const probs = predictionTensor.dataSync();
                    const maxProb = Math.max(...probs);
                    const classIndex = probs.indexOf(maxProb);

                    if (maxProb > 0.4) { // Lower threshold slightly
                        setPrediction({
                            label: LABELS[classIndex] || `Class ${classIndex}`,
                            confidence: maxProb
                        });
                    } else {
                        setPrediction(null);
                    }
                });
                lastPredictionTime.current = Date.now();
            }
        } else {
            setPrediction(null);
        }

        if (webcamRunning) {
            rafId.current = requestAnimationFrame(processFrame);
        }
    }, [webcamRunning]);

    const toggleCamera = () => {
        setWebcamRunning(!webcamRunning);
    };

    useEffect(() => {
        if (webcamRunning && isModelLoaded) {
            rafId.current = requestAnimationFrame(processFrame);
        } else {
            if (rafId.current) cancelAnimationFrame(rafId.current);
            setPrediction(null);
            // Clear canvas
            const canvas = canvasRef.current;
            if (canvas) {
                const ctx = canvas.getContext('2d');
                ctx?.clearRect(0, 0, canvas.width, canvas.height);
            }
        }
    }, [webcamRunning, isModelLoaded, processFrame]);

    return (
        <div className="flex flex-col items-center gap-6 w-full max-w-4xl mx-auto p-6">

            {/* Header / Status */}
            <div className="w-full text-center space-y-2">
                <h2 className="text-3xl font-bold tracking-tight bg-gradient-to-r from-purple-400 to-pink-600 bg-clip-text text-transparent">
                    Sign Language Recognition
                </h2>
                <div className="flex items-center justify-center gap-2 text-sm text-gray-400 font-mono">
                    <BrainCircuit className={cn("w-4 h-4", isModelLoaded ? "text-green-500" : "text-yellow-500 animate-pulse")} />
                    <span>{status}</span>
                </div>
            </div>

            {/* Main Display Area */}
            <div className="relative w-full aspect-video bg-gray-900 rounded-2xl overflow-hidden border border-gray-800 shadow-2xl">
                {!webcamRunning && (
                    <div className="absolute inset-0 flex items-center justify-center flex-col gap-4 z-10 text-gray-500">
                        <CameraOff className="w-16 h-16 opacity-50" />
                        <p>Camera is paused</p>
                    </div>
                )}

                <Webcam
                    ref={webcamRef}
                    audio={false}
                    mirrored={true} // Mirror for natural interaction
                    screenshotFormat="image/jpeg"
                    videoConstraints={{ facingMode: "user", width: 640, height: 480 }}
                    className={cn("absolute inset-0 w-full h-full object-cover transition-opacity duration-500", webcamRunning ? "opacity-100" : "opacity-0")}
                    onUserMediaError={(e) => setStatus(`Camera Error: ${e}`)}
                />

                {/* Overlay Canvas */}
                <canvas
                    ref={canvasRef}
                    className="absolute inset-0 w-full h-full pointer-events-none scale-x-[-1]"
                />

                {/* Prediction Overlay */}
                {prediction && (
                    <div className="absolute top-4 left-1/2 -translate-x-1/2 bg-black/60 backdrop-blur-md px-6 py-3 rounded-full border border-white/10 flex items-center gap-4 animate-in fade-in zoom-in slide-in-from-top-4 duration-300">
                        <span className="text-4xl font-black text-white drop-shadow-lg">{prediction.label}</span>
                        <div className="h-8 w-px bg-white/20"></div>
                        <div className="flex flex-col items-start leading-tight">
                            <span className="text-[10px] uppercase tracking-wider text-gray-300 font-bold">Confidence</span>
                            <span className="text-sm font-mono text-green-400">{(prediction.confidence * 100).toFixed(0)}%</span>
                        </div>
                    </div>
                )}
            </div>

            {/* Controls */}
            <div className="flex gap-4">
                <button
                    onClick={toggleCamera}
                    disabled={!isModelLoaded}
                    className={cn(
                        "flex items-center gap-2 px-8 py-4 rounded-xl font-bold transition-all shadow-lg hover:shadow-xl active:scale-95 disabled:opacity-50 disabled:cursor-not-allowed",
                        webcamRunning
                            ? "bg-red-500/10 text-red-500 hover:bg-red-500/20 border border-red-500/50"
                            : "bg-purple-600 text-white hover:bg-purple-500 ring-2 ring-purple-600/50 ring-offset-2 ring-offset-gray-950"
                    )}
                >
                    {isModelLoaded ? (
                        webcamRunning ? <><CameraOff className="w-5 h-5" /> Stop Camera</> : <><Camera className="w-5 h-5" /> Start Camera</>
                    ) : (
                        <><Loader2 className="w-5 h-5 animate-spin" /> Loading Models...</>
                    )}
                </button>
            </div>

            {/* Hidden Canvas for Model Input */}
            <canvas
                ref={hiddenCanvasRef}
                width={64}
                height={64}
                className="fixed top-0 left-0 pointer-events-none opacity-0"
                style={{ visibility: 'hidden' }}
            />

            {/* Instructions */}
            <div className="text-center text-gray-500 text-sm max-w-md">
                <p>Ensure your hand is clearly visible. The model was trained on skeletal data, so we reconstruct your hand&apos;s skeleton for recognition.</p>
            </div>
        </div>
    );
}
