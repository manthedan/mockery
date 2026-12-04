class PCM16DownsamplerProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = options?.processorOptions || {};
    this.targetSampleRate = opts.targetSampleRate || 16000;
    this.chunkSamples = opts.chunkSamples || 1600;
    this.ratio = sampleRate / this.targetSampleRate;
    this.outBuffer = new Int16Array(this.chunkSamples);
    this._monoBuf = new Float32Array(256);
    this.outIndex = this._carryLen = this.readPos = this.sumSq = this.meterCounter = 0;
    this.port.onmessage = ({ data }) => {
      if (data?.type !== "flush") return;
      if (this.outIndex > 0) this._postChunk(this.outBuffer.slice(0, this.outIndex));
      this.port.postMessage({ flushed: true });
    };
  }

  _postChunk(buf) {
    const rms = Math.sqrt(this.sumSq / Math.max(1, this.meterCounter));
    this.sumSq = this.meterCounter = this.outIndex = 0;
    this.port.postMessage({ pcmBuffer: buf.buffer, rms }, [buf.buffer]);
  }

  _pushSample(sample) {
    this.sumSq += sample * sample;
    this.meterCounter++;
    const clamped = sample < -1 ? -1 : sample > 1 ? 1 : sample;
    this.outBuffer[this.outIndex++] = Math.round(clamped * (clamped < 0 ? 0x8000 : 0x7fff));
    if (this.outIndex >= this.chunkSamples) {
      const finished = this.outBuffer;
      this.outBuffer = new Int16Array(this.chunkSamples);
      this._postChunk(finished);
    }
  }

  process(inputs) {
    const ch0 = inputs[0]?.[0];
    if (!ch0) return true;
    const ch1 = inputs[0].length > 1 ? inputs[0][1] : null;
    const carryLen = this._carryLen, totalLen = carryLen + ch0.length;
    if (totalLen > this._monoBuf.length) {
      const next = new Float32Array(totalLen + 64);
      if (carryLen > 0) next.set(this._monoBuf.subarray(0, carryLen), 0);
      this._monoBuf = next;
    }
    const mono = this._monoBuf;
    if (ch1) for (let i = 0; i < ch0.length; i++) mono[carryLen + i] = 0.5 * (ch0[i] + ch1[i]);
    else mono.set(ch0, carryLen);

    // Boxcar filter across [start, end): exact 3:1 average at 48 kHz and fractional for 44.1/96 kHz.
    while (this.readPos + this.ratio <= totalLen) {
      const start = this.readPos, end = start + this.ratio;
      const i0 = Math.floor(start), i1 = Math.min(totalLen, Math.ceil(end));
      let acc = 0, weight = 0;
      for (let j = i0; j < i1; j++) {
        const w = Math.max(0, Math.min(j + 1, end) - Math.max(j, start));
        acc += mono[j] * w;
        weight += w;
      }
      this._pushSample(weight > 0 ? acc / weight : mono[i0]);
      this.readPos = end;
    }
    const dropCount = Math.floor(this.readPos);
    const rem = totalLen - dropCount;
    if (rem > 0 && dropCount > 0) mono.copyWithin(0, dropCount, totalLen);
    this._carryLen = Math.max(0, rem);
    this.readPos -= dropCount;
    return true;
  }
}

registerProcessor("pcm16-downsampler", PCM16DownsamplerProcessor);
