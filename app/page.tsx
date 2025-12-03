"use client";

import { useState, useCallback, useRef, useEffect } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

// ============================================================
// Neural Network Implementation (TypeScript port from Python)
// ============================================================

// Helper functions
function randn(rows: number, cols: number, scale: number = 1): number[][] {
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => {
      // Box-Muller transform for normal distribution
      const u1 = Math.random();
      const u2 = Math.random();
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * scale;
    })
  );
}

function zeros(rows: number, cols: number): number[][] {
  return Array.from({ length: rows }, () => Array(cols).fill(0));
}

function dot(A: number[][], B: number[][]): number[][] {
  const rowsA = A.length,
    colsA = A[0].length;
  const colsB = B[0].length;
  const result = zeros(rowsA, colsB);
  for (let i = 0; i < rowsA; i++) {
    for (let j = 0; j < colsB; j++) {
      let sum = 0;
      for (let k = 0; k < colsA; k++) {
        sum += A[i][k] * B[k][j];
      }
      result[i][j] = sum;
    }
  }
  return result;
}

function transpose(A: number[][]): number[][] {
  const rows = A.length,
    cols = A[0].length;
  const result = zeros(cols, rows);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      result[j][i] = A[i][j];
    }
  }
  return result;
}

function addBias(A: number[][], bias: number[][]): number[][] {
  return A.map((row) => row.map((val, j) => val + bias[0][j]));
}

function relu(A: number[][]): number[][] {
  return A.map((row) => row.map((val) => Math.max(0, val)));
}

function reluDeriv(A: number[][]): number[][] {
  return A.map((row) => row.map((val) => (val > 0 ? 1 : 0)));
}

function softmax(A: number[][]): number[][] {
  return A.map((row) => {
    const max = Math.max(...row);
    const exps = row.map((val) => Math.exp(val - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((e) => e / sum);
  });
}

function argmax(row: number[]): number {
  let maxIdx = 0;
  for (let i = 1; i < row.length; i++) {
    if (row[i] > row[maxIdx]) maxIdx = i;
  }
  return maxIdx;
}

// Neural Network Class
class NeuralNet {
  mode: "backprop" | "feedback_alignment";
  lr: number;
  W1: number[][];
  b1: number[][];
  W2: number[][];
  b2: number[][];
  B?: number[][];
  z1: number[][] = [];
  a1: number[][] = [];
  z2: number[][] = [];
  a2: number[][] = [];

  constructor(
    inputSize: number,
    hiddenSize: number,
    outputSize: number,
    learningRate: number = 0.01,
    mode: "backprop" | "feedback_alignment" = "backprop"
  ) {
    this.mode = mode;
    this.lr = learningRate;

    this.W1 = randn(inputSize, hiddenSize, 0.1);
    this.b1 = zeros(1, hiddenSize);
    this.W2 = randn(hiddenSize, outputSize, 0.1);
    this.b2 = zeros(1, outputSize);

    if (mode === "feedback_alignment") {
      // Fixed random matrix - never changes during training!
      this.B = randn(outputSize, hiddenSize, 0.5);
    }
  }

  forward(X: number[][]): number[][] {
    this.z1 = addBias(dot(X, this.W1), this.b1);
    this.a1 = relu(this.z1);
    this.z2 = addBias(dot(this.a1, this.W2), this.b2);
    this.a2 = softmax(this.z2);
    return this.a2;
  }

  backward(X: number[][], yTrue: number[][]): void {
    const m = yTrue.length;

    // Output layer error
    const errorOutput = this.a2.map((row, i) =>
      row.map((val, j) => val - yTrue[i][j])
    );

    // Gradients for Layer 2
    const dW2 = dot(transpose(this.a1), errorOutput).map((row) =>
      row.map((v) => v / m)
    );
    const db2 = [
      errorOutput[0].map((_, j) =>
        errorOutput.reduce((sum, row) => sum + row[j], 0) / m
      ),
    ];

    // CRITICAL: Hidden layer error calculation
    let backPropSignal: number[][];
    if (this.mode === "backprop") {
      // Uses W2.T - biologically implausible!
      backPropSignal = dot(errorOutput, transpose(this.W2));
    } else {
      // Uses fixed random B - biologically plausible!
      backPropSignal = dot(errorOutput, this.B!);
    }

    const reluD = reluDeriv(this.z1);
    const errorHidden = backPropSignal.map((row, i) =>
      row.map((val, j) => val * reluD[i][j])
    );

    // Gradients for Layer 1
    const dW1 = dot(transpose(X), errorHidden).map((row) =>
      row.map((v) => v / m)
    );
    const db1 = [
      errorHidden[0].map((_, j) =>
        errorHidden.reduce((sum, row) => sum + row[j], 0) / m
      ),
    ];

    // Update weights
    this.W1 = this.W1.map((row, i) =>
      row.map((v, j) => v - this.lr * dW1[i][j])
    );
    this.b1 = this.b1.map((row, i) =>
      row.map((v, j) => v - this.lr * db1[i][j])
    );
    this.W2 = this.W2.map((row, i) =>
      row.map((v, j) => v - this.lr * dW2[i][j])
    );
    this.b2 = this.b2.map((row, i) =>
      row.map((v, j) => v - this.lr * db2[i][j])
    );
  }
}

// ============================================================
// Data loading - uses real sklearn digits dataset from JSON
// ============================================================
type DigitsData = {
  X_train: number[][];
  X_test: number[][];
  y_train: number[][];
  y_test: number[][];
};

async function loadDigitsData(): Promise<DigitsData> {
  const response = await fetch('/digits-data.json');
  return response.json();
}

// ============================================================
// Main Component
// ============================================================
export default function Home() {
  // Default parameters match main.py EXACTLY
  const [epochs, setEpochs] = useState(150);
  const [hiddenSize, setHiddenSize] = useState(128);
  const [learningRate, setLearningRate] = useState(0.5);
  const [batchSize, setBatchSize] = useState(128);
  const [isRunning, setIsRunning] = useState(false);
  const [dataLoaded, setDataLoaded] = useState(false);
  const [digitsData, setDigitsData] = useState<DigitsData | null>(null);
  const [chartData, setChartData] = useState<
    { epoch: number; backprop: number; feedbackAlignment: number }[]
  >([]);
  const [finalResults, setFinalResults] = useState<{
    backprop: number;
    feedbackAlignment: number;
  } | null>(null);
  const stopRef = useRef(false);

  // Load digits data on mount
  useEffect(() => {
    loadDigitsData().then((data) => {
      setDigitsData(data);
      setDataLoaded(true);
    }).catch((err) => {
      console.error('Failed to load digits data:', err);
    });
  }, []);

  const runExperiment = useCallback(async () => {
    if (!digitsData) return;
    
    setIsRunning(true);
    setChartData([]);
    setFinalResults(null);
    stopRef.current = false;

    const { X_train, X_test, y_train, y_test } = digitsData;
    const inputSize = X_train[0].length;  // 64
    const outputSize = y_train[0].length; // 10

    // Initialize networks (same as main.py)
    const netA = new NeuralNet(inputSize, hiddenSize, outputSize, learningRate, "backprop");
    const netB = new NeuralNet(inputSize, hiddenSize, outputSize, learningRate, "feedback_alignment");

    const newChartData: { epoch: number; backprop: number; feedbackAlignment: number }[] = [];

    for (let epoch = 0; epoch < epochs; epoch++) {
      if (stopRef.current) break;

      // Mini-batch training (same as main.py)
      const indices = Array.from({ length: X_train.length }, (_, i) => i);
      for (let i = indices.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [indices[i], indices[j]] = [indices[j], indices[i]];
      }

      const batchIndices = indices.slice(0, Math.min(batchSize, X_train.length));
      const X_batch = batchIndices.map((i) => X_train[i]);
      const y_batch = batchIndices.map((i) => y_train[i]);

      // Train both networks
      netA.forward(X_batch);
      netA.backward(X_batch, y_batch);
      netB.forward(X_batch);
      netB.backward(X_batch, y_batch);

      // Evaluate on test set
      const outA = netA.forward(X_test);
      const outB = netB.forward(X_test);

      let correctA = 0,
        correctB = 0;
      for (let i = 0; i < X_test.length; i++) {
        if (argmax(outA[i]) === argmax(y_test[i])) correctA++;
        if (argmax(outB[i]) === argmax(y_test[i])) correctB++;
      }

      const accA = correctA / X_test.length;
      const accB = correctB / X_test.length;

      newChartData.push({
        epoch: epoch + 1,
        backprop: Math.round(accA * 1000) / 10,
        feedbackAlignment: Math.round(accB * 1000) / 10,
      });

      // Update chart every 5 epochs for smoother UI
      if (epoch % 5 === 0 || epoch === epochs - 1) {
        setChartData([...newChartData]);
        await new Promise((r) => setTimeout(r, 10));
      }
    }

    if (!stopRef.current && newChartData.length > 0) {
      const last = newChartData[newChartData.length - 1];
      setFinalResults({
        backprop: last.backprop,
        feedbackAlignment: last.feedbackAlignment,
      });
    }

    setIsRunning(false);
  }, [epochs, hiddenSize, learningRate, batchSize, digitsData]);

  const stopExperiment = () => {
    stopRef.current = true;
  };

  return (
    <div className="min-h-screen bg-gradient-to-b from-zinc-900 to-black text-white p-8">
      <div className="max-w-5xl mx-auto">
        <h1 className="text-4xl font-bold text-center mb-2 bg-gradient-to-r from-blue-400 to-orange-400 bg-clip-text text-transparent">
          Can the Brain Learn with Random Feedback?
        </h1>
        <p className="text-center text-zinc-400 mb-8 max-w-2xl mx-auto">
          Comparing <span className="text-blue-400 font-semibold">Backpropagation</span> (biologically implausible) vs{" "}
          <span className="text-orange-400 font-semibold">Feedback Alignment</span> (biologically plausible)
        </p>

        {/* Parameter Controls */}
        <div className="bg-zinc-800/50 rounded-xl p-6 mb-8 border border-zinc-700">
          <h2 className="text-lg font-semibold mb-4 text-zinc-200">Experiment Parameters</h2>
          <p className="text-xs text-zinc-500 mb-4">
            Dataset: sklearn digits (1437 train, 360 test, 64 features, 10 classes)
          </p>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div>
              <label className="block text-sm text-zinc-400 mb-1">Epochs</label>
              <input
                type="number"
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full bg-zinc-700 rounded px-3 py-2 text-white border border-zinc-600 focus:border-blue-500 focus:outline-none"
                min={10}
                max={500}
                disabled={isRunning}
              />
            </div>
            <div>
              <label className="block text-sm text-zinc-400 mb-1">Hidden Size</label>
              <input
                type="number"
                value={hiddenSize}
                onChange={(e) => setHiddenSize(Number(e.target.value))}
                className="w-full bg-zinc-700 rounded px-3 py-2 text-white border border-zinc-600 focus:border-blue-500 focus:outline-none"
                min={16}
                max={256}
                disabled={isRunning}
              />
            </div>
            <div>
              <label className="block text-sm text-zinc-400 mb-1">Learning Rate</label>
              <input
                type="number"
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="w-full bg-zinc-700 rounded px-3 py-2 text-white border border-zinc-600 focus:border-blue-500 focus:outline-none"
                step={0.1}
                min={0.01}
                max={2}
                disabled={isRunning}
              />
            </div>
            <div>
              <label className="block text-sm text-zinc-400 mb-1">Batch Size</label>
              <input
                type="number"
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-full bg-zinc-700 rounded px-3 py-2 text-white border border-zinc-600 focus:border-blue-500 focus:outline-none"
                min={16}
                max={256}
                disabled={isRunning}
              />
            </div>
          </div>
          <div className="mt-4 flex gap-3">
            <button
              onClick={runExperiment}
              disabled={isRunning || !dataLoaded}
              className="px-6 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-zinc-600 rounded-lg font-medium transition-colors"
            >
              {!dataLoaded ? "Loading data..." : isRunning ? "Running..." : "Run Experiment"}
            </button>
            {isRunning && (
              <button
                onClick={stopExperiment}
                className="px-6 py-2 bg-red-600 hover:bg-red-700 rounded-lg font-medium transition-colors"
              >
                Stop
              </button>
            )}
          </div>
        </div>

        {/* Chart */}
        <div className="bg-zinc-800/50 rounded-xl p-6 border border-zinc-700 mb-8">
          <h2 className="text-lg font-semibold mb-4 text-zinc-200">Test Accuracy Over Training</h2>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#444" />
                <XAxis
                  dataKey="epoch"
                  stroke="#888"
                  label={{ value: "Epoch", position: "bottom", fill: "#888" }}
                />
                <YAxis
                  stroke="#888"
                  domain={[0, 100]}
                  label={{ value: "Accuracy (%)", angle: -90, position: "insideLeft", fill: "#888" }}
                />
                <Tooltip
                  contentStyle={{ backgroundColor: "#27272a", border: "1px solid #3f3f46" }}
                />
                <Legend />
                <Line
                  type="monotone"
                  dataKey="backprop"
                  stroke="#60a5fa"
                  strokeWidth={2}
                  dot={false}
                  name="Backprop (W^T)"
                />
                <Line
                  type="monotone"
                  dataKey="feedbackAlignment"
                  stroke="#fb923c"
                  strokeWidth={2}
                  dot={false}
                  name="Feedback Alignment (Random B)"
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Results */}
        {finalResults && (
          <div className="bg-zinc-800/50 rounded-xl p-6 border border-zinc-700 mb-8">
            <h2 className="text-lg font-semibold mb-4 text-zinc-200">Final Results</h2>
            <div className="grid grid-cols-2 gap-6">
              <div className="text-center p-4 bg-blue-900/30 rounded-lg border border-blue-700">
                <div className="text-3xl font-bold text-blue-400">{finalResults.backprop}%</div>
                <div className="text-sm text-zinc-400 mt-1">Backpropagation</div>
                <div className="text-xs text-zinc-500">Uses W² transpose</div>
              </div>
              <div className="text-center p-4 bg-orange-900/30 rounded-lg border border-orange-700">
                <div className="text-3xl font-bold text-orange-400">{finalResults.feedbackAlignment}%</div>
                <div className="text-sm text-zinc-400 mt-1">Feedback Alignment</div>
                <div className="text-xs text-zinc-500">Uses fixed random B</div>
              </div>
            </div>
            <p className="text-center text-zinc-400 mt-4 text-sm">
              {Math.abs(finalResults.backprop - finalResults.feedbackAlignment) < 5
                ? "✨ Both methods achieve similar performance! Feedback Alignment works despite using random weights."
                : finalResults.backprop > finalResults.feedbackAlignment
                ? "Backprop outperforms, but Feedback Alignment still learns effectively."
                : "Feedback Alignment surprisingly outperformed Backprop this run!"}
            </p>
          </div>
        )}

        {/* Explanation */}
        <div className="bg-zinc-800/50 rounded-xl p-6 border border-zinc-700">
          <h2 className="text-lg font-semibold mb-4 text-zinc-200">The Weight Transport Problem</h2>
          <div className="grid md:grid-cols-2 gap-6 text-sm text-zinc-300">
            <div>
              <h3 className="font-semibold text-blue-400 mb-2">🔵 Backpropagation</h3>
              <p className="mb-2">
                Standard backprop uses the <strong>transpose of forward weights</strong> (W²ᵀ) to propagate
                errors backward. This requires each synapse to &quot;know&quot; the weight of other
                synapses—biologically impossible!
              </p>
              <code className="block bg-black/30 p-2 rounded text-xs">
                error_hidden = error × W²ᵀ
              </code>
            </div>
            <div>
              <h3 className="font-semibold text-orange-400 mb-2">🟠 Feedback Alignment</h3>
              <p className="mb-2">
                Uses a <strong>fixed random matrix B</strong> instead of W²ᵀ. Surprisingly, learning
                still works! The forward weights &quot;align&quot; with B over time.
              </p>
              <code className="block bg-black/30 p-2 rounded text-xs">
                error_hidden = error × B (fixed random)
              </code>
            </div>
          </div>
          <p className="text-zinc-400 mt-4 text-sm text-center">
            This demonstrates that biological neural networks could potentially learn using local
            information only—a key insight for understanding brain learning mechanisms.
          </p>
        </div>

        <footer className="text-center text-zinc-600 text-sm mt-8">
          CSCI 317 Final Project Demo — Backprop vs Feedback Alignment
        </footer>
      </div>
    </div>
  );
}
