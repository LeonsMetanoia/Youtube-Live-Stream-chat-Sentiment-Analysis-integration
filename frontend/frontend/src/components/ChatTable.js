import React from "react";

function ChatTable({ messages }) {
  return (
    <table
      border="1"
      cellPadding="8"
      style={{ width: "100%", borderCollapse: "collapse" }}
    >
      <thead>
        <tr>
          <th>Comment</th>
          <th>Sentiment</th>
          <th>Inference Time (ms)</th>
        </tr>
      </thead>
      <tbody>
        {messages.length === 0 ? (
          <tr>
            <td colSpan="3" style={{ textAlign: "center" }}>
              No data yet
            </td>
          </tr>
        ) : (
          messages.map((msg, index) => (
            <tr key={index}>
              <td>{msg.comment}</td>
              <td>{msg.sentiment}</td>
              <td>{msg.inference_time}</td>
            </tr>
          ))
        )}
      </tbody>
    </table>
  );
}

export default ChatTable;
