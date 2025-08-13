import React, { useEffect, useState } from "react";
import ChatTable from "./components/ChatTable";

function App() {
  const [messages, setMessages] = useState([]);
  const [status, setStatus] = useState("Connecting...");

  useEffect(() => {
    const ws = new WebSocket("ws://localhost:8000/ws");

    ws.onopen = () => setStatus("Connected");
    ws.onclose = () => setStatus("Disconnected");
    ws.onerror = () => setStatus("Error");

    ws.onmessage = (e) => {
      try {
        const data = JSON.parse(e.data);

        // Pastikan tipe datanya benar
        if (data.type === "prediction") {
          setMessages((prev) => [
            {
              comment: data.text,
              sentiment: data.label,
              inference_time: data.inference_time_ms
            },
            ...prev
          ]);
        }
      } catch (err) {
        console.error("Error parsing message:", err);
      }
    };

    return () => ws.close();
  }, []);

  return (
    <div style={{ padding: "20px" }}>
      <h1>Cyberbullying Live Monitor</h1>
      <p>Status: {status}</p>
      <ChatTable messages={messages} />
    </div>
  );
}

export default App;
