import React, { useState } from 'react';
import './App.css';

function App() {
  const [input, setInput] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState("");
  const [mode, setMode] = useState("type"); // 'type' or 'record'

  const fetchHistory = async () => {
    const res = await fetch("http://localhost:8000/commands");
    const data = await res.json();
    setHistory(data.commands || []);
  };

  React.useEffect(() => {
    fetchHistory();
  }, []);

  const handleRecord = async () => {
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const res = await fetch("http://localhost:8000/record-once", { method: "POST" });
      const data = await res.json();
      if (data.error) setError(data.error);
      else setResult(data);
      fetchHistory();
    } catch (e) {
      setError("Failed to record or connect to backend.");
    }
    setLoading(false);
  };

  const handleTextSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const res = await fetch("http://localhost:8000/predict", {
        method: "POST",
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ utterance: input })
      });
      const data = await res.json();
      if (data.error) setError(data.error);
      else setResult(data);
      fetchHistory();
    } catch (e) {
      setError("Failed to connect to backend.");
    }
    setLoading(false);
  };

  return (
    <div className="container">
      <h1 className="title gradient-text">Voice Command Planner</h1>
      <div className="mode-switch">
        <button className={mode === "type" ? "active" : ""} onClick={() => setMode("type")}>Type</button>
        <button className={mode === "record" ? "active" : ""} onClick={() => setMode("record")}>Record</button>
      </div>
      <div className="input-section card">
        {mode === "record" ? (
          <button className="record-btn pulse" onClick={handleRecord} disabled={loading}>
            🎤 Record Voice
          </button>
        ) : (
          <form onSubmit={handleTextSubmit} className="text-form">
            <input
              type="text"
              value={input}
              onChange={e => setInput(e.target.value)}
              placeholder="Type your command here..."
              className="text-input"
              disabled={loading}
            />
            <button type="submit" className="submit-btn" disabled={loading || !input.trim()}>
              ➡️ Submit
            </button>
          </form>
        )}
      </div>
      {loading && <div className="loading spinner">Processing...</div>}
      {error && <div className="error">{error}</div>}
      {result && (
        <div className="result card">
          <h2>Result</h2>
          <div><b>Timestamp:</b> {result.timestamp}</div>
          <div><b>Transcription:</b> {result.transcription}</div>
          <div><b>Linearized Plan:</b> <pre>{result.linearized_plan}</pre></div>
          <div><b>Parsed Plan:</b> <pre>{JSON.stringify(result.parsed_plan, null, 2)}</pre></div>
        </div>
      )}
      <div className="history card">
        <h2>Command History</h2>
        <ul>
          {history.map((cmd, idx) => (
            <li key={idx} className="history-item">
              <div><b>{cmd.timestamp}</b></div>
              <div><b>Input:</b> {cmd.transcribed_command}</div>
              <div><b>Plan:</b> <pre>{JSON.stringify(cmd.parsed_plan, null, 2)}</pre></div>
            </li>
          ))}
        </ul>
      </div>
      <footer className="footer">Made with <span style={{color: '#e25555'}}>&hearts;</span> for Autonomous Command Understanding</footer>
    </div>
  );
}

export default App;