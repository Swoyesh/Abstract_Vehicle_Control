import { useState, useEffect } from "react";
import CarSimulation from "./assets/CarSimulation";

interface ParsedPlan {
  [key: string]: any;
}

interface AssembledToken {
  action: string;
  direction: string;
  degree: number;
  destination: string;
  distance: number | string | null;
  duration: number | string | null;
  speed: string;
  speed_rpm: number;
  speed_mps: number;
  normalized_command?: string;
}

interface CommandEntry {
  timestamp: string;
  model_path: string;
  transcribed_command: string;
  parsed_plan: ParsedPlan;
  normalized_plan?: ParsedPlan;
  assembled_tokens?: {
    tokens: AssembledToken[];
  };
  input_type?: string;
}

interface DetectionResult {
  found: boolean;
  distance: number | null;
  direction: string | null;
  confidence: number;
  error?: string;
}

// Helper function to safely format numeric values
const formatNumericValue = (value: any, unit: string = ""): string => {
  if (value === null || value === undefined || value === "<none>") {
    return "N/A";
  }
  if (typeof value === "number") {
    return `${value.toFixed(2)}${unit}`;
  }
  if (typeof value === "string" && !isNaN(parseFloat(value))) {
    return `${parseFloat(value).toFixed(2)}${unit}`;
  }
  return "N/A";
};

export default function App() {
  const [loading, setLoading] = useState(false);
  const [transcription, setTranscription] = useState("");
  const [linearizedPlan, setLinearizedPlan] = useState("");
  const [parsedPlan, setParsedPlan] = useState<ParsedPlan | null>(null);
  const [normalizedPlan, setNormalizedPlan] = useState<ParsedPlan | null>(null);
  const [assembledTokens, setAssembledTokens] = useState<{ tokens: AssembledToken[] } | null>(null);
  const [error, setError] = useState("");
  const [textCommand, setTextCommand] = useState("");
  const [inputType, setInputType] = useState<"voice" | "text">("text");

  const [allCommands, setAllCommands] = useState<CommandEntry[]>([]);
  const [fetchingCommands, setFetchingCommands] = useState(false);
  const [showHistory, setShowHistory] = useState(false);

  const [cameraAvailable, setCameraAvailable] = useState(false);
  const [cameraMode, setCameraMode] = useState<"stream" | "snapshot">("stream");
  const [snapshot, setSnapshot] = useState<string | null>(null);
  const [detectingObject, setDetectingObject] = useState(false);
  const [detectionResult, setDetectionResult] = useState<DetectionResult | null>(null);
  const [cameraOperation, setCameraOperation] = useState<string | null>(null);

  const isCameraLocked = loading || detectingObject || cameraOperation !== null;

  useEffect(() => {
    checkCameraStatus();
  }, []);

  const checkCameraStatus = async () => {
    try {
      const response = await fetch("http://localhost:8000/camera/status");
      const data = await response.json();
      setCameraAvailable(data.available);
    } catch (err) {
      console.error("Camera status check failed:", err);
      setCameraAvailable(false);
    }
  };

  const captureSnapshot = async () => {
    setCameraOperation("Capturing snapshot...");
    try {
      const response = await fetch("http://localhost:8000/camera/snapshot");
      const data = await response.json();
      setSnapshot(data.image);
    } catch (err) {
      console.error("Snapshot failed:", err);
      setError("Failed to capture snapshot");
    } finally {
      setCameraOperation(null);
    }
  };

  const detectObject = async (targetObject: string) => {
    setDetectingObject(true);
    setDetectionResult(null);
    setError("");
    
    try {
      const response = await fetch("http://localhost:8000/detect-object", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ target_object: targetObject }),
      });

      const data = await response.json();
      setDetectionResult(data);
    } catch (err) {
      console.error("Object detection failed:", err);
      setError("Failed to detect object");
    } finally {
      setDetectingObject(false);
    }
  };

  const clearResults = () => {
    setTranscription("");
    setLinearizedPlan("");
    setParsedPlan(null);
    setNormalizedPlan(null);
    setAssembledTokens(null);
    setError("");
    setDetectionResult(null);
  };

  const handleRecord = async () => {
    setLoading(true);
    clearResults();

    try {
      const response = await fetch("http://localhost:8000/record-once", {
        method: "POST",
      });

      if (!response.ok) {
        const errData = await response.json();
        setError(errData.detail || "Unknown error");
      } else {
        const data = await response.json();
        setTranscription(data.transcription);
        setLinearizedPlan(data.linearized_plan);
        setParsedPlan(data.parsed_plan);
        setNormalizedPlan(data.normalized_plan);
        setAssembledTokens(data.assembled_tokens);
        
        if (data.parsed_plan.detection_status === "Success") {
          setDetectionResult({
            found: true,
            distance: parseFloat(data.parsed_plan.distance),
            direction: data.parsed_plan.direction,
            confidence: data.parsed_plan.detection_confidence || 0
          });
        }
      }
    } catch (err) {
      console.error(err);
      setError("Failed to connect to server");
    } finally {
      setLoading(false);
    }
  };

  const handleTextCommand = async () => {
    if (!textCommand.trim()) {
      setError("Please enter a command");
      return;
    }

    setLoading(true);
    clearResults();

    try {
      const response = await fetch("http://localhost:8000/text-command", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ command: textCommand }),
      });

      if (!response.ok) {
        const errData = await response.json();
        setError(errData.detail || "Unknown error");
      } else {
        const data = await response.json();
        setTranscription(data.transcription);
        setLinearizedPlan(data.linearized_plan);
        setParsedPlan(data.parsed_plan);
        setNormalizedPlan(data.normalized_plan);
        setAssembledTokens(data.assembled_tokens);
        setTextCommand("");
        
        if (data.parsed_plan.detection_status === "Success") {
          setDetectionResult({
            found: true,
            distance: parseFloat(data.parsed_plan.distance),
            direction: data.parsed_plan.direction,
            confidence: data.parsed_plan.detection_confidence || 0
          });
        }
      }
    } catch (err) {
      console.error(err);
      setError("Failed to connect to server");
    } finally {
      setLoading(false);
    }
  };

  const handleFetchCommands = async () => {
    setFetchingCommands(true);
    setError("");

    try {
      const response = await fetch("http://localhost:8000/commands");
      if (!response.ok) throw new Error("Failed to fetch commands");

      const data = await response.json();
      setAllCommands(data.commands || []);
      setShowHistory(true);
    } catch (err) {
      console.error(err);
      setError("Failed to fetch previous commands");
    } finally {
      setFetchingCommands(false);
    }
  };

  return (
    <div className="app-container">
      <div className="header">
        <div className="header-content">
          <h1 className="header-title">VehicleCommand AI</h1>
          <p className="header-subtitle">Natural Language to Abstract Vehicular Commands</p>
        </div>
      </div>

      <div className="main-content">
        <div className="grid-container">
          <div className="left-panel">
            <div className="card">
              <h2 className="card-title">
                <div className="status-indicator"></div>
                Command Input
              </h2>

              <div className="toggle-container">
                <button
                  onClick={() => setInputType("text")}
                  className={`toggle-btn ${inputType === "text" ? "toggle-btn-active" : "toggle-btn-inactive"}`}
                  disabled={loading}
                >
                  Text Input
                </button>
                <button
                  onClick={() => setInputType("voice")}
                  className={`toggle-btn ${inputType === "voice" ? "toggle-btn-active" : "toggle-btn-inactive"}`}
                  disabled={loading}
                >
                  Voice Input
                </button>
              </div>

              {inputType === "text" ? (
                <div className="input-container">
                  <div className="input-wrapper">
                    <input
                      type="text"
                      value={textCommand}
                      onChange={(e) => setTextCommand(e.target.value)}
                      onKeyPress={(e) => e.key === "Enter" && handleTextCommand()}
                      placeholder="Type your command here... (e.g., 'Move to the chair')"
                      className="text-input"
                      disabled={loading}
                    />
                    <button
                      onClick={handleTextCommand}
                      disabled={loading || !textCommand.trim()}
                      className="submit-btn"
                    >
                      →
                    </button>
                  </div>
                </div>
              ) : (
                <button onClick={handleRecord} disabled={loading} className="btn-primary">
                  🎤 {loading ? "Recording..." : "Record Command (5s)"}
                </button>
              )}

              <button onClick={handleFetchCommands} disabled={fetchingCommands} className="btn-secondary">
                {fetchingCommands ? "Loading..." : "View Command History"}
              </button>
            </div>

            {error && (
              <div className="error-card">
                <p className="error-text">
                  <span>⚠ </span> {error}
                </p>
              </div>
            )}

            {detectionResult && detectionResult.found && (
              <div className="card" style={{ backgroundColor: '#e8f5e9', borderColor: '#4caf50' }}>
                <h3 className="card-title" style={{ color: '#2e7d32' }}>🎯 Object Detected</h3>
                <div style={{ padding: '10px' }}>
                  <p><strong>Distance:</strong> {detectionResult.distance?.toFixed(2)}m</p>
                  <p><strong>Direction:</strong> {detectionResult.direction}</p>
                  <p><strong>Confidence:</strong> {(detectionResult.confidence * 100).toFixed(1)}%</p>
                </div>
              </div>
            )}

            {(transcription || linearizedPlan || parsedPlan || normalizedPlan || assembledTokens) && (
              <div className="results-container">
                {transcription && (
                  <div className="result-card">
                    <h3 className="result-title">Transcription</h3>
                    <p className="result-text">{transcription}</p>
                  </div>
                )}

                {linearizedPlan && (
                  <div className="result-card">
                    <h3 className="result-title">Linearized Plan</h3>
                    <pre className="result-pre">{linearizedPlan}</pre>
                  </div>
                )}

                {parsedPlan && (
                  <div className="result-card">
                    <h3 className="result-title">Parsed Plan (JSON)</h3>
                    <pre className="result-pre">{JSON.stringify(parsedPlan, null, 2)}</pre>
                    {parsedPlan.detection_status && (
                      <div style={{ 
                        marginTop: '10px', padding: '10px', 
                        backgroundColor: parsedPlan.detection_status === 'Success' ? '#e8f5e9' : parsedPlan.detection_status === 'Failed' ? '#ffebee' : '#fff3e0',
                        borderRadius: '8px', fontSize: '14px'
                      }}>
                        <strong>Detection Status:</strong> {parsedPlan.detection_status}
                        {parsedPlan.error && (
                          <p style={{ color: '#d32f2f', marginTop: '5px' }}>{parsedPlan.error}</p>
                        )}
                      </div>
                    )}
                  </div>
                )}

                {normalizedPlan && (
                  <div className="result-card" style={{ borderColor: '#9c27b0', borderWidth: '2px' }}>
                    <h3 className="result-title" style={{ color: '#9c27b0' }}>🔄 Normalized Plan</h3>
                    <pre className="result-pre">{JSON.stringify(normalizedPlan, null, 2)}</pre>
                    {normalizedPlan.plan && Array.isArray(normalizedPlan.plan) && (
                      <div style={{ marginTop: '10px', padding: '10px', backgroundColor: '#f3e5f5', borderRadius: '8px', fontSize: '13px' }}>
                        <strong>Normalized Actions:</strong>
                        {normalizedPlan.plan.map((action: string, idx: number) => (
                          <div key={idx} style={{ marginTop: '5px', paddingLeft: '10px', color: '#7b1fa2', fontWeight: 'bold' }}>
                            {idx + 1}. {action}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {assembledTokens && assembledTokens.tokens && assembledTokens.tokens.length > 0 && (
                  <div className="result-card" style={{ borderColor: '#ff5722', borderWidth: '3px' }}>
                    <h3 className="result-title" style={{ color: '#ff5722' }}>🔧 Final Assembled Tokens</h3>
                    <div style={{ marginTop: '10px' }}>
                      {assembledTokens.tokens.map((token, idx) => (
                        <div key={idx} style={{ marginBottom: '15px', padding: '15px', backgroundColor: '#fff3e0', borderRadius: '8px', border: '2px solid #ff9800' }}>
                          <div style={{ fontSize: '16px', fontWeight: 'bold', color: '#e65100', marginBottom: '10px' }}>
                            Token {idx + 1}: {token.normalized_command || `${token.action}-${token.direction}-${token.degree}`}
                          </div>
                          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px', fontSize: '13px' }}>
                            <div><strong>Action:</strong> {token.action}</div>
                            <div><strong>Direction:</strong> {token.direction}</div>
                            <div><strong>Degree:</strong> {token.degree}°</div>
                            <div><strong>Destination:</strong> {token.destination || 'N/A'}</div>
                            <div><strong>Distance:</strong> {formatNumericValue(token.distance, 'm')}</div>
                            <div><strong>Duration:</strong> {formatNumericValue(token.duration, 's')}</div>
                            <div style={{ color: '#d32f2f' }}><strong>Speed (Label):</strong> {token.speed}</div>
                            <div style={{ color: '#d32f2f' }}><strong>Speed (RPM):</strong> {token.speed_rpm}</div>
                            <div style={{ color: '#1976d2' }}><strong>Speed (m/s):</strong> {typeof token.speed_mps === 'number' ? token.speed_mps.toFixed(2) : 'N/A'}</div>
                          </div>
                        </div>
                      ))}
                    </div>
                    <details style={{ marginTop: '10px' }}>
                      <summary style={{ cursor: 'pointer', color: '#ff5722', fontWeight: 'bold' }}>View Raw JSON</summary>
                      <pre className="result-pre" style={{ marginTop: '10px' }}>{JSON.stringify(assembledTokens, null, 2)}</pre>
                    </details>
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="right-panel">
            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
                <h2 className="card-title">
                  📷 Camera Feed
                  {cameraAvailable && !isCameraLocked && (
                    <span style={{ color: '#4caf50', fontSize: '12px', marginLeft: '8px' }}>● Live</span>
                  )}
                  {isCameraLocked && (
                    <span style={{ color: '#ff9800', fontSize: '12px', marginLeft: '8px' }}>● Busy</span>
                  )}
                </h2>
                <div style={{ display: 'flex', gap: '5px' }}>
                  <button
                    onClick={() => setCameraMode("stream")}
                    disabled={isCameraLocked}
                    style={{
                      padding: '4px 8px', fontSize: '12px',
                      backgroundColor: cameraMode === "stream" ? '#2196f3' : '#ccc',
                      color: 'white', border: 'none', borderRadius: '4px',
                      cursor: isCameraLocked ? 'not-allowed' : 'pointer',
                      opacity: isCameraLocked ? 0.5 : 1
                    }}
                  >
                    Stream
                  </button>
                  <button
                    onClick={() => {
                      setCameraMode("snapshot");
                      captureSnapshot();
                    }}
                    disabled={isCameraLocked}
                    style={{
                      padding: '4px 8px', fontSize: '12px',
                      backgroundColor: cameraMode === "snapshot" ? '#2196f3' : '#ccc',
                      color: 'white', border: 'none', borderRadius: '4px',
                      cursor: isCameraLocked ? 'not-allowed' : 'pointer',
                      opacity: isCameraLocked ? 0.5 : 1
                    }}
                  >
                    Snapshot
                  </button>
                </div>
              </div>
              
              <div style={{ position: 'relative', backgroundColor: '#000', borderRadius: '8px', overflow: 'hidden' }}>
                {!cameraAvailable ? (
                  <div className="placeholder-container">
                    <div className="placeholder-text">
                      <p>❌ Camera not available</p>
                      <button 
                        onClick={checkCameraStatus}
                        style={{
                          marginTop: '10px', padding: '8px 16px',
                          backgroundColor: '#2196f3', color: 'white',
                          border: 'none', borderRadius: '4px', cursor: 'pointer'
                        }}
                      >
                        Retry
                      </button>
                    </div>
                  </div>
                ) : cameraMode === "stream" ? (
                  <div style={{ position: 'relative' }}>
                    <img 
                      src="http://localhost:8000/camera/stream"
                      alt="Camera Feed"
                      style={{ width: '100%', height: 'auto', display: 'block' }}
                    />
                    {detectingObject && (
                      <div style={{ 
                        position: 'absolute', top: '10px', left: '10px',
                        backgroundColor: 'rgba(255, 152, 0, 0.9)', color: 'white',
                        padding: '8px 12px', borderRadius: '4px',
                        fontSize: '14px', fontWeight: 'bold'
                      }}>
                        🔍 Detecting object...
                      </div>
                    )}
                  </div>
                ) : (
                  <div style={{ position: 'relative' }}>
                    {snapshot ? (
                      <img 
                        src={snapshot}
                        alt="Camera Snapshot"
                        style={{ width: '100%', height: 'auto', display: 'block' }}
                      />
                    ) : (
                      <div className="placeholder-container">
                        <div className="placeholder-text">
                          <p>Click Snapshot to capture</p>
                        </div>
                      </div>
                    )}
                    <button
                      onClick={captureSnapshot}
                      disabled={isCameraLocked}
                      style={{
                        position: 'absolute', bottom: '10px', right: '10px',
                        padding: '8px 16px', backgroundColor: '#4caf50',
                        color: 'white', border: 'none', borderRadius: '4px',
                        cursor: isCameraLocked ? 'not-allowed' : 'pointer',
                        opacity: isCameraLocked ? 0.5 : 1
                      }}
                    >
                      📸 {cameraOperation || "Capture"}
                    </button>
                  </div>
                )}
              </div>

              {cameraAvailable && (
                <div style={{ marginTop: '10px' }}>
                  <div style={{ display: 'flex', gap: '5px' }}>
                    <input
                      type="text"
                      placeholder="Object to detect (e.g., chair, bottle)"
                      disabled={isCameraLocked}
                      style={{
                        flex: 1, padding: '8px',
                        border: '1px solid #ccc', borderRadius: '4px',
                        opacity: isCameraLocked ? 0.5 : 1
                      }}
                      onKeyPress={(e) => {
                        if (e.key === "Enter" && e.currentTarget.value.trim() && !isCameraLocked) {
                          detectObject(e.currentTarget.value.trim());
                          e.currentTarget.value = "";
                        }
                      }}
                    />
                    <button
                      onClick={(e) => {
                        const input = e.currentTarget.previousElementSibling as HTMLInputElement;
                        if (input.value.trim()) {
                          detectObject(input.value.trim());
                          input.value = "";
                        }
                      }}
                      disabled={isCameraLocked}
                      style={{
                        padding: '8px 16px', backgroundColor: '#ff9800',
                        color: 'white', border: 'none', borderRadius: '4px',
                        cursor: isCameraLocked ? 'not-allowed' : 'pointer',
                        opacity: isCameraLocked ? 0.5 : 1
                      }}
                    >
                      {detectingObject ? "Detecting..." : "🔍 Detect"}
                    </button>
                  </div>
                </div>
              )}
            </div>

            <div className="card">
              <h2 className="card-title">🚗 Simulation</h2>
              <div style={{ padding: '10px' }}>
                <CarSimulation tokens={assembledTokens?.tokens || []} />
              </div>
            </div>
          </div>
        </div>

        {showHistory && (
          <div className="modal-overlay">
            <div className="modal-content">
              <div className="modal-header">
                <h2 className="modal-title">Command History</h2>
                <button onClick={() => setShowHistory(false)} className="modal-close-btn">✕</button>
              </div>
              <div className="modal-body">
                {allCommands.length === 0 ? (
                  <p className="empty-state">No commands recorded yet</p>
                ) : (
                  allCommands.map((cmd, index) => (
                    <div key={index} className="command-item">
                      <div className="command-header">
                        <div className="command-meta">
                          <span className="badge">
                            {cmd.input_type === "voice" ? "🎤 Voice" : "⌨️ Text"}
                          </span>
                          <span className="timestamp">{new Date(cmd.timestamp).toLocaleString()}</span>
                        </div>
                      </div>
                      <p className="command-text">
                        <span className="command-label">Command:</span> {cmd.transcribed_command}
                      </p>
                      {cmd.parsed_plan.detection_status === "Success" && (
                        <p style={{ color: '#4caf50', fontSize: '14px', marginTop: '5px' }}>
                          🎯 Object detected: {cmd.parsed_plan.distance}m, {cmd.parsed_plan.direction}
                        </p>
                      )}
                      
                      {cmd.normalized_plan && cmd.normalized_plan.plan && (
                        <div style={{ marginTop: '8px', padding: '8px', backgroundColor: '#f3e5f5', borderRadius: '4px', fontSize: '12px' }}>
                          <strong style={{ color: '#9c27b0' }}>🔄 Normalized Actions:</strong>
                          <div style={{ marginTop: '4px', paddingLeft: '8px' }}>
                            {cmd.normalized_plan.plan.map((action: string, idx: number) => (
                              <div key={idx} style={{ color: '#7b1fa2' }}>• {action}</div>
                            ))}
                          </div>
                        </div>
                      )}

                      {cmd.assembled_tokens && cmd.assembled_tokens.tokens && cmd.assembled_tokens.tokens.length > 0 && (
                        <div style={{ marginTop: '8px', padding: '8px', backgroundColor: '#fff3e0', borderRadius: '4px', fontSize: '12px' }}>
                          <strong style={{ color: '#ff5722' }}>🔧 Final Tokens:</strong>
                          <div style={{ marginTop: '4px' }}>
                            {cmd.assembled_tokens.tokens.map((token: AssembledToken, idx: number) => (
                              <div key={idx} style={{ marginTop: '6px', padding: '6px', backgroundColor: '#ffe0b2', borderRadius: '3px', fontSize: '11px' }}>
                                <div style={{ fontWeight: 'bold', color: '#e65100', marginBottom: '3px' }}>
                                  {idx + 1}. {token.normalized_command || `${token.action}-${token.direction}-${token.degree}`}
                                </div>
                                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '4px' }}>
                                  <div>Distance: {formatNumericValue(token.distance, 'm')}</div>
                                  <div>Duration: {formatNumericValue(token.duration, 's')}</div>
                                  <div style={{ color: '#d32f2f' }}>Speed: {token.speed} ({token.speed_rpm} RPM)</div>
                                  <div style={{ color: '#1976d2' }}>{typeof token.speed_mps === 'number' ? token.speed_mps.toFixed(2) : 'N/A'} m/s</div>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                      
                      <details className="command-details">
                        <summary>View Parsed Plan</summary>
                        <pre>{JSON.stringify(cmd.parsed_plan, null, 2)}</pre>
                      </details>
                      
                      {cmd.normalized_plan && (
                        <details className="command-details" style={{ marginTop: '5px' }}>
                          <summary style={{ color: '#9c27b0' }}>View Normalized Plan</summary>
                          <pre>{JSON.stringify(cmd.normalized_plan, null, 2)}</pre>
                        </details>
                      )}

                      {cmd.assembled_tokens && (
                        <details className="command-details" style={{ marginTop: '5px' }}>
                          <summary style={{ color: '#ff5722' }}>View Assembled Tokens JSON</summary>
                          <pre>{JSON.stringify(cmd.assembled_tokens, null, 2)}</pre>
                        </details>
                      )}
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}