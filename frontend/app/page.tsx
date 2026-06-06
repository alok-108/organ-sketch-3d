"use client";

import React, { useRef, useState, useEffect } from "react";
import CanvasDraw from "react-canvas-draw";
import { Canvas } from "@react-three/fiber";
import { OrbitControls, Stage } from "@react-three/drei";
import { OBJLoader } from "three/examples/jsm/loaders/OBJLoader";
import axios from "axios";
import { Download, UploadCloud, RefreshCw, Wand2, Activity } from "lucide-react";
import * as THREE from 'three';

// Mesh component to load and render the OBJ file
const Model = ({ url }: { url: string }) => {
  const [obj, setObj] = useState<THREE.Group | null>(null);

  useEffect(() => {
    const loader = new OBJLoader();
    loader.load(url, (loadedObj) => {
      setObj(loadedObj);
    });
  }, [url]);

  return obj ? <primitive object={obj} /> : null;
};

// Main Page
export default function Home() {
  const canvasRef = useRef<any>(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [modelUrl, setModelUrl] = useState<string | null>(null);
  const [detectedOrgan, setDetectedOrgan] = useState<string | null>(null);
  const [confidence, setConfidence] = useState<number | null>(null);
  const [brushRadius, setBrushRadius] = useState(4);
  const [brushColor, setBrushColor] = useState("#ffffff");

  const [history, setHistory] = useState<any[]>([]);

  useEffect(() => {
    // Load mock history
    const stored = localStorage.getItem("generation_history");
    if (stored) {
      setHistory(JSON.parse(stored));
    }
  }, []);

  const saveHistory = (item: any) => {
    const newHistory = [item, ...history];
    setHistory(newHistory);
    localStorage.setItem("generation_history", JSON.stringify(newHistory));
  };

  const clearCanvas = () => {
    canvasRef.current?.clear();
  };

  const handleGenerate = async () => {
    if (!canvasRef.current) return;
    
    setIsGenerating(true);
    setModelUrl(null);
    setDetectedOrgan(null);

    try {
      // 1. Get base64 image from canvas
      const dataUrl = canvasRef.current.canvasContainer.children[1].toDataURL("image/png");
      const blob = await (await fetch(dataUrl)).blob();

      const formData = new FormData();
      formData.append("file", blob, "sketch.png");

      const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

      // 2. Submit to backend
      const res = await axios.post(`${API_URL}/api/v1/sketch/process`, formData);
      const taskId = res.data.task_id;

      // 3. Poll for status
      let attempts = 0;
      while (attempts < 20) {
        await new Promise((r) => setTimeout(r, 2000)); // Wait 2s
        const statusRes = await axios.get(`${API_URL}/api/v1/sketch/${taskId}/status`);
        if (statusRes.data.status === "completed") {
          const downloadUrl = `${API_URL}${statusRes.data.result.model_url}`;
          setModelUrl(downloadUrl);
          setDetectedOrgan(statusRes.data.result.organ_type);
          setConfidence(statusRes.data.result.confidence);
          
          saveHistory({
            id: taskId,
            organ: statusRes.data.result.organ_type,
            date: new Date().toISOString(),
            url: downloadUrl
          });
          
          break;
        } else if (statusRes.data.status === "failed") {
          alert("Generation failed on server.");
          break;
        }
        attempts++;
      }
    } catch (err) {
      console.error(err);
      alert("Error connecting to the backend. Is it running?");
    } finally {
      setIsGenerating(false);
    }
  };

  return (
    <main className="min-h-screen bg-slate-950 text-slate-50 font-sans p-4 md:p-8 selection:bg-indigo-500/30">
      <div className="max-w-7xl mx-auto space-y-12">
        {/* Header */}
        <header className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="p-3 bg-indigo-600 rounded-xl shadow-lg shadow-indigo-600/20">
              <Activity className="w-6 h-6 text-white" />
            </div>
            <h1 className="text-2xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-indigo-400 to-cyan-400">
              DrawGen Medical
            </h1>
          </div>
          <div className="flex gap-4">
            <button className="px-5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 transition-colors text-sm font-medium">
              Dashboard
            </button>
            <button className="px-5 py-2 rounded-lg bg-gradient-to-r from-indigo-600 to-cyan-600 hover:from-indigo-500 hover:to-cyan-500 transition-colors shadow-lg shadow-indigo-500/20 text-sm font-medium">
              Login
            </button>
          </div>
        </header>

        {/* Hero Section */}
        <section className="text-center space-y-4 pt-4 pb-6">
          <h2 className="text-4xl md:text-6xl font-extrabold tracking-tight text-white">
            Convert Sketches to <span className="text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 to-blue-500">3D Models</span>
          </h2>
          <p className="text-slate-400 max-w-2xl mx-auto text-lg">
            Draw a human organ (heart, liver, lungs, kidney) and our deep learning model will automatically classify it and generate a volumetric 3D mesh.
          </p>
        </section>

        {/* Main Work Area */}
        <div className="grid lg:grid-cols-2 gap-8">
          {/* Sketch Canvas Container */}
          <div className="bg-slate-900 border border-slate-800 rounded-3xl p-6 shadow-2xl flex flex-col gap-6 relative overflow-hidden">
            <div className="absolute top-0 inset-x-0 h-1 bg-gradient-to-r from-indigo-500 via-cyan-500 to-blue-500"></div>
            <div className="flex justify-between items-center">
              <h3 className="text-xl font-semibold flex items-center gap-2">
                <UploadCloud className="w-5 h-5 text-indigo-400" />
                Drawing Canvas
              </h3>
              <div className="flex gap-2">
                <button onClick={clearCanvas} className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition-colors" title="Clear Canvas">
                  <RefreshCw className="w-4 h-4" />
                </button>
              </div>
            </div>
            
            <div className="flex-1 bg-slate-950 rounded-2xl border border-slate-800 flex items-center justify-center overflow-hidden h-[500px]">
              <CanvasDraw
                ref={canvasRef}
                canvasWidth={500}
                canvasHeight={500}
                brushRadius={brushRadius}
                brushColor={brushColor}
                lazyRadius={0}
                backgroundColor="transparent"
                hideGrid={true}
                className="cursor-crosshair bg-slate-900 rounded-xl"
              />
            </div>

            <div className="flex justify-between items-center pt-2">
              <div className="flex items-center gap-4">
                 <div className="flex flex-col">
                   <label className="text-xs text-slate-400 mb-1">Brush Size</label>
                   <input type="range" min="1" max="20" value={brushRadius} onChange={(e) => setBrushRadius(Number(e.target.value))} className="accent-indigo-500" />
                 </div>
                 <div className="flex flex-col">
                   <label className="text-xs text-slate-400 mb-1">Color</label>
                   <input type="color" value={brushColor} onChange={(e) => setBrushColor(e.target.value)} className="w-8 h-8 rounded cursor-pointer bg-transparent border-0" />
                 </div>
              </div>

              <button 
                onClick={handleGenerate} 
                disabled={isGenerating}
                className={`flex items-center gap-2 px-8 py-3 rounded-xl font-semibold shadow-xl transition-all ${isGenerating ? 'bg-slate-800 text-slate-400 cursor-not-allowed' : 'bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 text-white shadow-indigo-500/25'}`}
              >
                {isGenerating ? (
                  <>
                    <RefreshCw className="w-5 h-5 animate-spin" />
                    Generating...
                  </>
                ) : (
                  <>
                    <Wand2 className="w-5 h-5" />
                    Generate 3D
                  </>
                )}
              </button>
            </div>
          </div>

          {/* 3D Viewer Container */}
          <div className="bg-slate-900 border border-slate-800 rounded-3xl p-6 shadow-2xl flex flex-col gap-6 relative overflow-hidden">
            <div className="absolute top-0 inset-x-0 h-1 bg-gradient-to-r from-cyan-500 via-blue-500 to-indigo-500"></div>
            <div className="flex justify-between items-center">
              <h3 className="text-xl font-semibold flex items-center gap-2">
                <Activity className="w-5 h-5 text-cyan-400" />
                3D Viewer
              </h3>
              {modelUrl && (
                <a href={modelUrl} download className="flex items-center gap-2 px-4 py-2 bg-slate-800 hover:bg-slate-700 rounded-lg text-sm transition-colors text-cyan-400 font-medium">
                  <Download className="w-4 h-4" />
                  .OBJ
                </a>
              )}
            </div>

            <div className="flex-1 bg-slate-950 rounded-2xl border border-slate-800 relative flex flex-col items-center justify-center min-h-[400px]">
              {isGenerating ? (
                <div className="flex flex-col items-center gap-4 animate-pulse">
                  <div className="w-16 h-16 border-4 border-indigo-500/30 border-t-indigo-500 rounded-full animate-spin"></div>
                  <p className="text-slate-400">Processing sketch via DrawGen AI...</p>
                </div>
              ) : modelUrl ? (
                <div className="w-full h-full absolute inset-0">
                  <Canvas shadows dpr={[1, 2]} camera={{ fov: 50, position: [0, 0, 10] }}>
                    <Stage preset="soft" intensity={1} environment="city">
                      <Model url={modelUrl} />
                    </Stage>
                    <OrbitControls makeDefault autoRotate autoRotateSpeed={2} />
                  </Canvas>
                </div>
              ) : (
                <div className="text-slate-500 flex flex-col items-center gap-3">
                  <Wand2 className="w-12 h-12 text-slate-800" />
                  <p>Your 3D model will appear here</p>
                </div>
              )}
            </div>

            {detectedOrgan && (
              <div className="bg-slate-800/50 p-4 rounded-xl border border-slate-700 flex justify-between items-center">
                <div>
                  <p className="text-xs text-slate-400 uppercase tracking-wider font-semibold">Detected Organ</p>
                  <p className="text-lg font-bold text-white capitalize">{detectedOrgan}</p>
                </div>
                <div className="text-right">
                  <p className="text-xs text-slate-400 uppercase tracking-wider font-semibold">Confidence</p>
                  <p className="text-lg font-bold text-cyan-400">{(confidence! * 100).toFixed(1)}%</p>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* History Section */}
        {history.length > 0 && (
          <section className="bg-slate-900 border border-slate-800 rounded-3xl p-8">
            <h3 className="text-xl font-semibold mb-6">Recent Generations</h3>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              {history.map((item, i) => (
                <div key={i} className="bg-slate-950 border border-slate-800 rounded-xl p-4 hover:border-indigo-500/50 transition-colors group cursor-pointer" onClick={() => setModelUrl(item.url)}>
                  <div className="aspect-square bg-slate-900 rounded-lg mb-3 flex items-center justify-center relative overflow-hidden group-hover:bg-slate-800 transition-colors">
                    <Activity className="w-8 h-8 text-slate-700 group-hover:text-indigo-400 transition-colors" />
                  </div>
                  <p className="font-semibold text-sm text-slate-200 capitalize">{item.organ}</p>
                  <p className="text-xs text-slate-500">{new Date(item.date).toLocaleDateString()}</p>
                </div>
              ))}
            </div>
          </section>
        )}
      </div>
    </main>
  );
}
