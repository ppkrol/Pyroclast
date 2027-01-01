// What the microphone hears, in pieces of a tenth of a second (1,600 samples at 16,000 a second). It runs beside the page, see live.js.
registerProcessor("mic", class extends AudioWorkletProcessor {
  constructor() { super(); this.piece = new Float32Array(1600); this.full = 0; }
  process(inputs) {
    const heard = inputs[0][0];
    if (heard) for (const x of heard) { this.piece[this.full++] = x; if (this.full === 1600) { this.port.postMessage(this.piece.slice()); this.full = 0; } }
    return true;
  }
});
