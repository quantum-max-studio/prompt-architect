import React, { useState, useEffect, useRef } from 'react';
import { createRoot } from 'react-dom/client';
import * as tf from '@tensorflow/tfjs';

// --- DATASET & CONFIGURATION ---

const INTENTS = {
  IMAGE_GEN: 0,
  CODE_DEV: 1,
  DATA_STRUCT: 2,
  TEXT_ANALYSIS: 3
};

const INTENT_LABELS = ['Image Generation', 'Code Development', 'Data Structure', 'Text Analysis'];

// Small seed dataset to train our local model
const TRAINING_DATA = [
  { text: "draw a cyberpunk cat", intent: INTENTS.IMAGE_GEN },
  { text: "create a logo for my brand", intent: INTENTS.IMAGE_GEN },
  { text: "hyper realistic photo of sunset", intent: INTENTS.IMAGE_GEN },
  { text: "make an image of a robot", intent: INTENTS.IMAGE_GEN },
  { text: "midjourney prompt for forest", intent: INTENTS.IMAGE_GEN },
  
  { text: "write a python script to sort list", intent: INTENTS.CODE_DEV },
  { text: "javascript function for api call", intent: INTENTS.CODE_DEV },
  { text: "debug this react component", intent: INTENTS.CODE_DEV },
  { text: "create a sql query for users", intent: INTENTS.CODE_DEV },
  { text: "code a landing page in html", intent: INTENTS.CODE_DEV },
  
  { text: "convert this csv to json", intent: INTENTS.DATA_STRUCT },
  { text: "format this data as xml", intent: INTENTS.DATA_STRUCT },
  { text: "create a schema for user profile", intent: INTENTS.DATA_STRUCT },
  { text: "structure for api response", intent: INTENTS.DATA_STRUCT },
  
  { text: "summarize this paragraph", intent: INTENTS.TEXT_ANALYSIS },
  { text: "extract keywords from text", intent: INTENTS.TEXT_ANALYSIS },
  { text: "check grammar and tone", intent: INTENTS.TEXT_ANALYSIS },
  { text: "rewrite this to be professional", intent: INTENTS.TEXT_ANALYSIS },
];

// Simple Tokenizer / Vectorizer
class TextVectorizer {
  vocabulary: Map<string, number>;
  vocabSize: number;

  constructor() {
    this.vocabulary = new Map();
    this.vocabSize = 0;
  }

  fit(texts: string[]) {
    const uniqueWords = new Set<string>();
    texts.forEach(text => {
      text.toLowerCase().replace(/[^a-z0-9\s]/g, '').split(/\s+/).forEach(word => {
        if (word) uniqueWords.add(word);
      });
    });
    
    this.vocabSize = uniqueWords.size + 1; // +1 for OOV (Out of Vocab)
    let index = 1;
    uniqueWords.forEach(word => {
      this.vocabulary.set(word, index++);
    });
  }

  transform(text: string): number[] {
    const vector = new Array(this.vocabSize).fill(0);
    const words = text.toLowerCase().replace(/[^a-z0-9\s]/g, '').split(/\s+/);
    words.forEach(word => {
      if (this.vocabulary.has(word)) {
        vector[this.vocabulary.get(word)!] = 1; // Multi-hot encoding
      }
    });
    return vector;
  }
}

const App = () => {
  // State
  const [model, setModel] = useState<tf.LayersModel | null>(null);
  const [vectorizer, setVectorizer] = useState<TextVectorizer | null>(null);
  const [isTraining, setIsTraining] = useState(false);
  const [trainingLogs, setTrainingLogs] = useState<{epoch: number, loss: number, acc: number}[]>([]);
  const [input, setInput] = useState('');
  const [prediction, setPrediction] = useState<any | null>(null);
  const [systemStatus, setSystemStatus] = useState('IDLE - Model Not Trained');

  // Logic Engine for PLP Generation (The "Debug" part)
  const generatePLP = (intentIndex: number, rawInput: string) => {
    const cleanInput = rawInput.trim();
    // Simple heuristic keyword extraction for "advanced precision"
    const keywords = cleanInput.split(' ').filter(w => w.length > 3).join(', ');
    
    const baseStructure = {
      timestamp: new Date().toISOString(),
      source_device: "LOCAL_BROWSER_COMPUTE",
      model_intent_classification: INTENT_LABELS[intentIndex],
      debug_trace: {
        raw_input: cleanInput,
        noise_reduction_level: "HIGH",
        extracted_entities: keywords
      }
    };

    let plpOutput = {};
    let dataSchema = {};

    switch(intentIndex) {
      case INTENTS.IMAGE_GEN:
        plpOutput = {
          protocol: "VISUAL_SYNTHESIS_V6",
          target_model: "Midjourney/StableDiffusion",
          prompt_string: `/imagine prompt:${cleanInput} --ar 16:9 --v 6.0 --style raw`,
          negative_prompt: "text, watermark, blurry, deformed, mutation",
          parameters: {
            chaos: 10,
            stylize: 250
          }
        };
        dataSchema = { format: "JSON", fields: ["prompt", "aspect_ratio", "negative_prompt"] };
        break;
      case INTENTS.CODE_DEV:
        plpOutput = {
          protocol: "CODE_GENERATION_COT",
          target_model: "LLM_CODING_SPECIALIST",
          system_instruction: "You are a Senior Software Engineer. Write clean, efficient, typed code.",
          task_definition: `Implement: ${cleanInput}`,
          constraints: ["Use Error Handling", "Add Comments", "Follow DRY principle"]
        };
        dataSchema = { format: "Markdown", fields: ["language", "snippet", "dependencies"] };
        break;
      case INTENTS.DATA_STRUCT:
        plpOutput = {
          protocol: "STRUCTURAL_TRANSFORMATION",
          target_model: "DATA_PROCESSOR",
          input_format: "DETECT_AUTO",
          output_requirement: "Strict JSON/XML",
          content: cleanInput
        };
        dataSchema = { format: "Schema Definition", type: "Typescript Interface / JSON Schema" };
        break;
      default:
        plpOutput = {
          protocol: "GENERAL_NLP_TASK",
          prompt: `Analyze the following text: "${cleanInput}"`,
          mode: "analytical"
        };
        dataSchema = { format: "Plain Text", max_tokens: 1024 };
    }

    return {
      ...baseStructure,
      plp_directive: plpOutput,
      required_input_schema: dataSchema
    };
  };

  const trainModel = async () => {
    if (isTraining) return;
    setIsTraining(true);
    setSystemStatus('INITIALIZING TENSORS...');
    setTrainingLogs([]);

    // 1. Prepare Data
    const vec = new TextVectorizer();
    vec.fit(TRAINING_DATA.map(d => d.text));
    setVectorizer(vec);

    const xsData = TRAINING_DATA.map(d => vec.transform(d.text));
    const ysData = TRAINING_DATA.map(d => {
      const y = new Array(4).fill(0);
      y[d.intent] = 1;
      return y;
    });

    const xs = tf.tensor2d(xsData);
    const ys = tf.tensor2d(ysData);

    // 2. Define Model
    const m = tf.sequential();
    m.add(tf.layers.dense({ units: 16, activation: 'relu', inputShape: [vec.vocabSize] }));
    m.add(tf.layers.dropout({ rate: 0.2 }));
    m.add(tf.layers.dense({ units: 8, activation: 'relu' }));
    m.add(tf.layers.dense({ units: 4, activation: 'softmax' }));

    m.compile({
      optimizer: tf.train.adam(0.05),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy']
    });

    setSystemStatus('TRAINING NETWORK ON LOCAL CPU...');

    // 3. Train
    await m.fit(xs, ys, {
      epochs: 50,
      shuffle: true,
      callbacks: {
        onEpochEnd: (epoch, logs) => {
          setTrainingLogs(prev => [...prev, {
            epoch: epoch + 1,
            loss: logs?.loss || 0,
            acc: logs?.acc || 0
          }]);
          setSystemStatus(`EPOCH ${epoch + 1}/50 - LOSS: ${(logs?.loss || 0).toFixed(4)}`);
        }
      }
    });

    setModel(m);
    setIsTraining(false);
    setSystemStatus('MODEL READY - LOCAL COMPUTE');
    
    // Cleanup tensors
    xs.dispose();
    ys.dispose();
  };

  const runInference = async () => {
    if (!model || !vectorizer || !input.trim()) return;

    setSystemStatus('RUNNING INFERENCE...');
    
    // Convert input to tensor
    const inputVector = vectorizer.transform(input);
    const inputTensor = tf.tensor2d([inputVector]);

    // Predict
    const predictionTensor = model.predict(inputTensor) as tf.Tensor;
    const data = await predictionTensor.data();
    
    // Find Max index
    let maxScore = -1;
    let maxIndex = 0;
    data.forEach((score, i) => {
      if (score > maxScore) {
        maxScore = score;
        maxIndex = i;
      }
    });

    const result = generatePLP(maxIndex, input);
    setPrediction({ ...result, confidence: (maxScore * 100).toFixed(1) });
    setSystemStatus('INFERENCE COMPLETE');

    inputTensor.dispose();
    predictionTensor.dispose();
  };

  return (
    <div className="container">
      <header>
        <div className="status-indicator">
          <div className={`led ${model ? 'green' : isTraining ? 'yellow' : 'red'}`}></div>
          <span>{systemStatus}</span>
        </div>
        <h1>LOCAL ML CORE <span className="mono">TFJS-v1.0</span></h1>
      </header>

      <div className="grid">
        {/* Left Column: Model Controls */}
        <div className="panel control-panel">
          <h2>NEURAL NETWORK CONTROL</h2>
          
          <div className="stats-box">
            <div className="stat">
              <label>BACKEND</label>
              <span>{tf.getBackend().toUpperCase()}</span>
            </div>
            <div className="stat">
              <label>TENSORS</label>
              <span>{tf.memory().numTensors}</span>
            </div>
            <div className="stat">
              <label>DATASET SIZE</label>
              <span>{TRAINING_DATA.length} Samples</span>
            </div>
          </div>

          <div className="chart-container">
            {trainingLogs.length > 0 ? (
              <div className="bars">
                {trainingLogs.map((log, i) => (
                  <div 
                    key={i} 
                    className="bar" 
                    style={{ height: `${Math.min(log.loss * 50, 100)}%` }}
                    title={`Epoch ${log.epoch}: Loss ${log.loss.toFixed(3)}`}
                  ></div>
                ))}
              </div>
            ) : (
              <div className="placeholder-chart">Waiting for training...</div>
            )}
            <div className="chart-label">LOSS FUNCTION VISUALIZATION</div>
          </div>

          <button 
            className="btn-primary" 
            onClick={trainModel} 
            disabled={isTraining}
          >
            {isTraining ? 'TRAINING...' : model ? 'RETRAIN MODEL' : 'INITIATE TRAINING'}
          </button>

          <div className="dataset-preview">
            <h3>TRAINING DATA SUBSET</h3>
            <div className="code-tiny">
              {TRAINING_DATA.slice(0, 5).map((d, i) => (
                <div key={i}><span className="keyword">{d.text}</span> → {INTENT_LABELS[d.intent]}</div>
              ))}
              <div>...</div>
            </div>
          </div>
        </div>

        {/* Right Column: Inference & PLP Output */}
        <div className="panel io-panel">
          <h2>INPUT PROCESSING UNIT</h2>
          
          <div className="input-group">
            <textarea 
              value={input}
              onChange={e => setInput(e.target.value)}
              placeholder="Enter messy human command (e.g., 'i need a cool logo for my tech startup')"
              disabled={!model}
            />
            <button 
              className="btn-action" 
              onClick={runInference} 
              disabled={!model || !input}
            >
              RUN MODEL PREDICTION
            </button>
          </div>

          {prediction && (
            <div className="output-area">
              <div className="result-header">
                <h3>GENERATED PLP STRUCTURE</h3>
                <span className="confidence">CONFIDENCE: {prediction.confidence}%</span>
              </div>
              
              <div className="json-viewer">
                {JSON.stringify(prediction, null, 2)}
              </div>
            </div>
          )}
          
          {!model && (
            <div className="warning-overlay">
              <p>⚠ NEURAL NETWORK NOT LOADED</p>
              <p className="small">Please initiate training sequence to enable compute engine.</p>
            </div>
          )}
        </div>
      </div>

      <style>{`
        .container {
          max-width: 1400px;
          margin: 0 auto;
          padding: 20px;
          color: var(--text-primary);
        }

        header {
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: 30px;
          border-bottom: 1px solid var(--border);
          padding-bottom: 20px;
        }

        h1 { margin: 0; font-size: 1.5rem; letter-spacing: 2px; }
        h2 { font-size: 1rem; color: var(--text-secondary); margin-top: 0; letter-spacing: 1px; }
        .mono { font-family: monospace; color: var(--accent); font-size: 1rem; }

        .status-indicator {
          display: flex;
          align-items: center;
          gap: 10px;
          font-family: monospace;
          background: #111;
          padding: 8px 16px;
          border-radius: 20px;
          border: 1px solid var(--border);
        }

        .led { width: 10px; height: 10px; border-radius: 50%; background: #333; }
        .led.red { background: #ff4444; box-shadow: 0 0 10px #ff4444; }
        .led.yellow { background: #ffbb00; box-shadow: 0 0 10px #ffbb00; }
        .led.green { background: #00ff9d; box-shadow: 0 0 10px #00ff9d; }

        .grid {
          display: grid;
          grid-template-columns: 350px 1fr;
          gap: 20px;
        }

        .panel {
          background: var(--card-bg);
          border: 1px solid var(--border);
          padding: 20px;
          border-radius: 8px;
          display: flex;
          flex-direction: column;
          gap: 20px;
        }

        .stats-box {
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 10px;
          background: #000;
          padding: 10px;
          border-radius: 4px;
        }

        .stat { display: flex; flex-direction: column; }
        .stat label { font-size: 0.7rem; color: var(--text-secondary); }
        .stat span { font-family: monospace; color: var(--accent); }

        .chart-container {
          height: 150px;
          background: #000;
          border: 1px solid var(--border);
          position: relative;
          padding: 10px;
          display: flex;
          flex-direction: column;
          justify-content: flex-end;
        }

        .bars {
          display: flex;
          align-items: flex-end;
          gap: 2px;
          height: 100%;
        }

        .bar {
          flex: 1;
          background: var(--accent);
          opacity: 0.7;
          min-width: 2px;
        }

        .chart-label {
          position: absolute;
          top: 5px;
          right: 5px;
          font-size: 0.7rem;
          color: var(--text-secondary);
        }

        .placeholder-chart {
          height: 100%;
          display: flex;
          align-items: center;
          justify-content: center;
          color: #333;
          font-size: 0.8rem;
        }

        .btn-primary {
          background: var(--accent);
          color: #000;
          border: none;
          padding: 15px;
          font-weight: bold;
          cursor: pointer;
          letter-spacing: 1px;
          transition: 0.2s;
        }
        .btn-primary:hover:not(:disabled) { background: var(--accent-hover); }
        .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; }

        .dataset-preview {
          margin-top: auto;
        }
        .code-tiny {
          font-family: monospace;
          font-size: 0.75rem;
          color: var(--text-secondary);
          line-height: 1.5;
        }
        .keyword { color: #fff; }

        .io-panel { position: relative; }

        .input-group {
          display: flex;
          flex-direction: column;
          gap: 10px;
        }

        textarea {
          background: #000;
          border: 1px solid var(--border);
          color: var(--text-primary);
          padding: 15px;
          min-height: 100px;
          font-family: monospace;
          resize: vertical;
        }
        textarea:focus { outline: none; border-color: var(--accent); }

        .btn-action {
          background: #333;
          color: #fff;
          border: 1px solid var(--border);
          padding: 10px;
          cursor: pointer;
        }
        .btn-action:hover:not(:disabled) { background: #444; }

        .output-area {
          background: #000;
          border: 1px solid var(--border);
          padding: 20px;
          border-radius: 4px;
          flex-grow: 1;
          display: flex;
          flex-direction: column;
        }

        .result-header {
          display: flex;
          justify-content: space-between;
          border-bottom: 1px solid #333;
          padding-bottom: 10px;
          margin-bottom: 15px;
        }

        .confidence { color: var(--accent); font-family: monospace; }

        .json-viewer {
          font-family: 'Consolas', 'Monaco', monospace;
          font-size: 0.9rem;
          color: #a5b4fc;
          white-space: pre-wrap;
          overflow-y: auto;
          flex-grow: 1;
        }

        .warning-overlay {
          position: absolute;
          top: 0; left: 0; right: 0; bottom: 0;
          background: rgba(0,0,0,0.8);
          backdrop-filter: blur(2px);
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: center;
          color: var(--error);
          font-weight: bold;
          border: 1px solid var(--error);
          border-radius: 8px;
        }
        .small { font-size: 0.8rem; color: #fff; font-weight: normal; margin-top: 5px; }
      `}</style>
    </div>
  );
};

const root = createRoot(document.getElementById('root')!);
root.render(<App />);