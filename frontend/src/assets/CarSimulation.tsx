import { useEffect, useRef, useState } from 'react';

interface Token {
  action: string;
  direction: string;
  degree: number;
  destination: string;
  distance: number | string | null;  // Updated to handle string/null
  duration: number | string | null;  // Updated to handle string/null
  speed: string;
  speed_rpm: number;
  speed_mps: number;
  normalized_command?: string;
}

interface CarSimulationProps {
  tokens?: Token[];
}

// Helper function to safely convert to number
const toNumber = (value: number | string | null | undefined, defaultValue: number = 0): number => {
  if (value === null || value === undefined || value === "<none>") {
    return defaultValue;
  }
  if (typeof value === "number") {
    return value;
  }
  if (typeof value === "string") {
    const parsed = parseFloat(value);
    return isNaN(parsed) ? defaultValue : parsed;
  }
  return defaultValue;
};

// Helper function to format display value
const formatValue = (value: number | string | null | undefined, unit: string = ""): string => {
  if (value === null || value === undefined || value === "<none>") {
    return "";
  }
  const numValue = toNumber(value);
  return numValue > 0 ? ` - ${numValue.toFixed(2)}${unit}` : "";
};

export default function CarSimulation({ tokens }: CarSimulationProps) {
  const canvasRef = useRef<HTMLDivElement>(null);
  const sketchRef = useRef<any>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [currentCommand, setCurrentCommand] = useState(0);
  const [totalCommands, setTotalCommands] = useState(0);

  useEffect(() => {
    if (!canvasRef.current) return;

    // Dynamically import p5
    import('p5').then((p5Module) => {
      const p5 = p5Module.default;

      const sketch = (p: any) => {
        let car: any;
        let commands: any[] = [];
        let active = false;
        let objects: any[] = [];
        let scaleFactor = 50;
        let margin = 120;

        p.setup = () => {
          p.createCanvas(800, 500);
          car = new Car(p.width / 2, p.height / 2);
        };

        p.draw = () => {
          p.background(240);
          car.update();
          car.display();

          for (let obj of objects) obj.display();

          handleCanvasExpansion();

          // Update React state
          if (active) {
            setIsRunning(true);
          } else {
            setIsRunning(false);
          }
        };

        // Expose method to load commands from React
        (p as any).loadCommands = (newTokens: Token[]) => {
          if (!newTokens || newTokens.length === 0) return;

          commands = convertTokensToCommands(newTokens);
          setTotalCommands(commands.length);
          setCurrentCommand(0);
          
          // Reset car position
          car = new Car(p.width / 2, p.height / 2);
          objects = [];
          
          processNextCommand();
        };

        (p as any).resetSimulation = () => {
          car = new Car(p.width / 2, p.height / 2);
          objects = [];
          commands = [];
          active = false;
          setIsRunning(false);
          setCurrentCommand(0);
          setTotalCommands(0);
        };

        function convertTokensToCommands(tokens: Token[]) {
          return tokens.map(token => ({
            action: token.action,
            direction: token.direction,
            duration: toNumber(token.duration, 0),
            distance: toNumber(token.distance, 0),
            speed_rpm: token.speed_rpm,
            speed_mps: token.speed_mps,
            destination: token.destination || '<none>',
            degree: token.degree || 0
          }));
        }

        function processNextCommand() {
          if (commands.length === 0) {
            active = false;
            setIsRunning(false);
            return;
          }

          let cmd = commands.shift();
          active = true;
          setCurrentCommand((prev) => prev + 1);

          let deg = Number(cmd.degree) || 0;

          let duration = cmd.duration;
          if ((duration === null || duration === undefined || duration === 0) && cmd.distance != null && cmd.distance > 0) {
            duration = cmd.distance / cmd.speed_mps;
          }

          // Default duration if still null or zero
          if (duration === null || duration === undefined || duration === 0) {
            duration = 2; // 2 seconds default
          }

          let totalDistPx = (cmd.distance != null && cmd.distance > 0) 
            ? cmd.distance * scaleFactor 
            : cmd.speed_mps * duration * scaleFactor;

          let newHeading = car.heading + deg;
          let rad = p.radians(newHeading) - p.radians(90);

          let startX = car.x;
          let startY = car.y;
          let destX = startX + p.cos(rad) * totalDistPx;
          let destY = startY + p.sin(rad) * totalDistPx;

          if (cmd.destination && cmd.destination.trim() !== "<none>" && cmd.destination.trim() !== "") {
            objects.push(new SimObject(cmd.destination, destX, destY));
          }

          car.startTimedMove(startX, startY, destX, destY, duration, () => {
            car.heading = newHeading % 360;
            processNextCommand();
          });
        }

        function handleCanvasExpansion() {
          let farRight = car.x;
          let farBottom = car.y;
          let farLeft = car.x;
          let farTop = car.y;

          for (let o of objects) {
            farRight = p.max(farRight, o.x);
            farBottom = p.max(farBottom, o.y);
            farLeft = p.min(farLeft, o.x);
            farTop = p.min(farTop, o.y);
          }

          if (farRight + margin > p.width) p.resizeCanvas(p.width + 400, p.height);
          if (farBottom + margin > p.height) p.resizeCanvas(p.width, p.height + 300);
          if (farLeft - margin < 0) {
            let shift = 300;
            translateCanvas(shift, 0);
            p.resizeCanvas(p.width + shift, p.height);
          }
          if (farTop - margin < 0) {
            let shift = 200;
            translateCanvas(0, shift);
            p.resizeCanvas(p.width, p.height + shift);
          }
        }

        function translateCanvas(dx: number, dy: number) {
          car.translate(dx, dy);
          for (let o of objects) {
            o.x += dx;
            o.y += dy;
          }
        }

        class Car {
          x: number;
          y: number;
          heading: number;
          moveStartX: number | null;
          moveStartY: number | null;
          moveDestX: number | null;
          moveDestY: number | null;
          moveDurationMs: number;
          moveStartTime: number;
          moving: boolean;
          onFinish: (() => void) | null;

          constructor(x: number, y: number) {
            this.x = x;
            this.y = y;
            this.heading = 0;
            this.moveStartX = null;
            this.moveStartY = null;
            this.moveDestX = null;
            this.moveDestY = null;
            this.moveDurationMs = 0;
            this.moveStartTime = 0;
            this.moving = false;
            this.onFinish = null;
          }

          startTimedMove(startX: number, startY: number, destX: number, destY: number, durationSeconds: number, callback: () => void) {
            this.moveStartX = startX;
            this.moveStartY = startY;
            this.moveDestX = destX;
            this.moveDestY = destY;
            this.moveDurationMs = durationSeconds * 1000;
            this.moveStartTime = p.millis();
            this.moving = true;
            this.onFinish = callback;

            this.x = startX;
            this.y = startY;
          }

          translate(dx: number, dy: number) {
            this.x += dx;
            this.y += dy;
            if (this.moveStartX !== null && this.moveStartY !== null) {
              this.moveStartX += dx;
              this.moveStartY += dy;
              if (this.moveDestX !== null) this.moveDestX += dx;
              if (this.moveDestY !== null) this.moveDestY += dy;
            }
          }

          update() {
            if (!this.moving) return;

            let elapsed = p.millis() - this.moveStartTime;
            if (elapsed >= this.moveDurationMs) {
              this.x = this.moveDestX!;
              this.y = this.moveDestY!;
              this.moving = false;
              if (this.onFinish) this.onFinish();
              return;
            }

            let t = elapsed / this.moveDurationMs;
            this.x = this.moveStartX! + (this.moveDestX! - this.moveStartX!) * t;
            this.y = this.moveStartY! + (this.moveDestY! - this.moveStartY!) * t;
          }

          display() {
            p.push();
            p.translate(this.x, this.y);
            p.rotate(p.radians(this.heading));
            
            // Car body
            p.rectMode(p.CENTER);
            p.fill(0, 150, 255);
            p.rect(0, 0, 40, 60, 5);

            // Wheels
            p.fill(255, 50, 50);
            p.ellipse(-15, -20, 10, 10);
            p.ellipse(15, -20, 10, 10);
            p.ellipse(-15, 20, 10, 10);
            p.ellipse(15, 20, 10, 10);

            // Front indicator
            p.fill(255, 255, 0);
            p.ellipse(0, -25, 12, 12);
            
            p.pop();
          }
        }

        class SimObject {
          name: string;
          x: number;
          y: number;

          constructor(name: string, x: number, y: number) {
            this.name = name;
            this.x = x;
            this.y = y;
          }

          display() {
            p.push();
            p.stroke(0);
            p.fill(100, 200, 100, 220);
            p.ellipse(this.x, this.y, 32, 32);
            p.fill(0);
            p.noStroke();
            p.textAlign(p.CENTER, p.TOP);
            p.text(this.name, this.x, this.y + 18);
            p.pop();
          }
        }
      };

      // Clean up existing sketch
      if (sketchRef.current) {
        sketchRef.current.remove();
      }

      // Create new sketch
      sketchRef.current = new p5(sketch, canvasRef.current as HTMLElement);
    });

    return () => {
      if (sketchRef.current) {
        sketchRef.current.remove();
      }
    };
  }, []);

  // Load tokens when they change
  useEffect(() => {
    if (tokens && tokens.length > 0 && sketchRef.current) {
      sketchRef.current.loadCommands(tokens);
    }
  }, [tokens]);

  const handleReset = () => {
    if (sketchRef.current) {
      sketchRef.current.resetSimulation();
    }
  };

  const handleReplay = () => {
    if (tokens && tokens.length > 0 && sketchRef.current) {
      sketchRef.current.loadCommands(tokens);
    }
  };

  return (
    <div style={{ width: '100%' }}>
      <div style={{ 
        marginBottom: '10px', 
        display: 'flex', 
        gap: '10px', 
        alignItems: 'center',
        padding: '10px',
        backgroundColor: '#f5f5f5',
        borderRadius: '8px'
      }}>
        <button
          onClick={handleReplay}
          disabled={!tokens || tokens.length === 0 || isRunning}
          style={{
            padding: '8px 16px',
            backgroundColor: tokens && tokens.length > 0 ? '#4caf50' : '#ccc',
            color: 'white',
            border: 'none',
            borderRadius: '4px',
            cursor: tokens && tokens.length > 0 && !isRunning ? 'pointer' : 'not-allowed',
            fontWeight: 'bold'
          }}
        >
          ▶️ {isRunning ? 'Running...' : 'Play Simulation'}
        </button>
        <button
          onClick={handleReset}
          style={{
            padding: '8px 16px',
            backgroundColor: '#f44336',
            color: 'white',
            border: 'none',
            borderRadius: '4px',
            cursor: 'pointer',
            fontWeight: 'bold'
          }}
        >
          🔄 Reset
        </button>
        <div style={{ 
          marginLeft: 'auto',
          fontSize: '14px',
          color: isRunning ? '#4caf50' : '#666'
        }}>
          {isRunning ? (
            <span>🟢 Running: Command {currentCommand}/{totalCommands}</span>
          ) : totalCommands > 0 ? (
            <span>✅ Completed {totalCommands} commands</span>
          ) : (
            <span>⏸️ Waiting for commands...</span>
          )}
        </div>
      </div>
      
      <div 
        ref={canvasRef} 
        style={{ 
          border: '2px solid #ddd',
          borderRadius: '8px',
          overflow: 'hidden',
          backgroundColor: '#f0f0f0'
        }}
      />
      
      {tokens && tokens.length > 0 && (
        <div style={{ 
          marginTop: '10px',
          padding: '10px',
          backgroundColor: '#e3f2fd',
          borderRadius: '8px',
          fontSize: '12px'
        }}>
          <strong>📋 Loaded Commands:</strong>
          <div style={{ marginTop: '5px' }}>
            {tokens.map((token, idx) => (
              <div key={idx} style={{ 
                padding: '4px 8px',
                margin: '2px 0',
                backgroundColor: 'white',
                borderRadius: '4px',
                borderLeft: '3px solid #2196f3'
              }}>
                {idx + 1}. {token.normalized_command || `${token.action}-${token.direction}-${token.degree}`}
                {formatValue(token.distance, 'm')}
                {formatValue(token.duration, 's')}
                {` @ ${token.speed_mps}m/s`}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}