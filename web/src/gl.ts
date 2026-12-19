// WebGL2 renderer: one fullscreen pass for the background grid, then every
// circle (pellets, cells, ejected mass, viruses) in ONE instanced draw call.
// Instance data comes straight from wasm memory: 48 bytes per circle
// (x, y, r as f32 + RGB/kind as 4 bytes + a 32-sample soft-body outline).

const BG_VS = `#version 300 es
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const BG_FS = `#version 300 es
precision highp float;
uniform vec3 u_cam;   // world x, y, pixels per unit
uniform vec2 u_view;  // pixels
uniform float u_world;
out vec4 o;
float gridLine(vec2 w, float step, float s) {
  vec2 g = abs(fract(w / step - 0.5) - 0.5) * step * s;
  return 1.0 - smoothstep(0.0, 1.0, min(g.x, g.y));
}
void main() {
  vec2 px = vec2(gl_FragCoord.x, u_view.y - gl_FragCoord.y);
  vec2 w = u_cam.xy + (px - u_view * 0.5) / u_cam.z;
  // The wall, in screen pixels: its edges are placed relative to the camera so
  // there is no large-coordinate rounding, and every edge is anti-aliased
  // (a hard step() here made the border shimmer while the camera moved).
  vec2 lo = (vec2(0.0) - u_cam.xy) * u_cam.z + u_view * 0.5;
  vec2 hi = (vec2(u_world) - u_cam.xy) * u_cam.z + u_view * 0.5;
  vec2 q = min(px - lo, hi - px);           // > 0 inside along each axis
  float sd = min(q.x, q.y);                 // signed distance to the wall, px (inside > 0)
  vec2 qo = max(-q, 0.0);
  float outd = length(qo);                  // true distance outside (round corners)
  float inside = smoothstep(-0.75, 0.75, sd);

  vec2 uv = clamp(w / u_world, 0.0, 1.0);
  vec3 base = mix(vec3(0.030, 0.040, 0.085), vec3(0.045, 0.035, 0.090), uv.x * 0.6 + uv.y * 0.4);
  float fine = gridLine(w, 100.0, u_cam.z) * smoothstep(0.04, 0.18, u_cam.z);
  float coarse = gridLine(w, 1000.0, u_cam.z);
  vec3 c = base + vec3(0.05, 0.07, 0.13) * fine + vec3(0.05, 0.08, 0.15) * coarse;
  // Soft glow just inside the wall.
  c += vec3(0.20, 0.45, 0.85) * exp(-max(sd, 0.0) / 18.0) * 0.35;

  // Outside: darker, with faint diagonal hatching that says "out of bounds".
  float hatch = smoothstep(0.35, 0.5, abs(fract((w.x + w.y) * u_cam.z / 14.0) - 0.5)) * 0.5;
  vec3 outside = vec3(0.010, 0.012, 0.024) + vec3(0.02, 0.03, 0.06) * hatch + vec3(0.05, 0.10, 0.20) * exp(-outd / 40.0);
  vec3 col = mix(outside, c, inside);

  // The wall line itself: 2.5 px, anti-aliased on both sides.
  float line = 1.0 - smoothstep(1.25 - 0.75, 1.25 + 0.75, abs(sd));
  col = mix(col, vec3(0.45, 0.75, 1.0), line * 0.9);
  o = vec4(col, 1.0);
}`;

const C_VS = `#version 300 es
layout(location = 0) in vec2 a_corner;
layout(location = 1) in vec3 a_inst;
layout(location = 2) in vec4 a_col;
layout(location = 3) in vec4 a_s0;   // outline radius factors, 32 angles
layout(location = 4) in vec4 a_s1;
layout(location = 5) in vec4 a_s2;
layout(location = 6) in vec4 a_s3;
layout(location = 7) in vec4 a_s4;
layout(location = 8) in vec4 a_s5;
layout(location = 9) in vec4 a_s6;
layout(location = 10) in vec4 a_s7;
uniform vec3 u_cam;
uniform vec2 u_view;
out vec2 v_local;
out vec3 v_col;
out float v_rpx;
flat out int v_kind;
flat out vec4 v_s[8];
void main() {
  v_s[0] = a_s0; v_s[1] = a_s1; v_s[2] = a_s2; v_s[3] = a_s3;
  v_s[4] = a_s4; v_s[5] = a_s5; v_s[6] = a_s6; v_s[7] = a_s7;
  int kind = int(a_col.a * 255.0 + 0.5);
  float pad = kind == 3 ? 1.15 : (kind == 0 ? 1.8 : 1.04);
  float R = a_inst.z * pad + 2.0 / u_cam.z;
  vec2 w = a_inst.xy + a_corner * R;
  vec2 s = (w - u_cam.xy) * u_cam.z;
  gl_Position = vec4(s.x / (u_view.x * 0.5), -s.y / (u_view.y * 0.5), 0.0, 1.0);
  v_local = a_corner * R / a_inst.z;
  v_col = a_col.rgb;
  v_rpx = a_inst.z * u_cam.z;
  v_kind = kind;
}`;

const C_FS = `#version 300 es
precision highp float;
in vec2 v_local;
in vec3 v_col;
in float v_rpx;
flat in int v_kind;
flat in vec4 v_s[8];
out vec4 o;
float shapeAt(float i) {
  int k = int(mod(i + 32.0, 32.0));
  return v_s[k >> 2][k & 3];
}
void main() {
  float d = length(v_local);
  if (v_kind != 0 && v_kind != 2) {
    // Soft body: scale distance by the outline radius in this direction
    // (smoothly interpolated between the 16 samples).
    // (periodic Catmull-Rom through the 32 samples: smooth, no corners).
    float t = atan(v_local.y, v_local.x) / 6.2831853 * 32.0;
    t = t < 0.0 ? t + 32.0 : t;
    float i0 = floor(t), u = t - i0;
    float p0 = shapeAt(i0 - 1.0), p1 = shapeAt(i0), p2 = shapeAt(i0 + 1.0), p3 = shapeAt(i0 + 2.0);
    float s = p1 + 0.5 * u * (p2 - p0 + u * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + u * (3.0 * (p1 - p2) + p3 - p0)));
    d /= max(s, 0.3);
  }
  float aa = 1.2 / max(v_rpx, 1.0);
  vec3 c = v_col;
  if (v_kind == 0) {             // pellet: dot with soft glow
    float core = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, d);
    float glow = exp(-d * d * 2.2) * 0.12;
    float a = max(core * 0.9, glow);
    o = vec4(c * (core * (0.95 - 0.25 * d) + glow), a);
    return;
  }
  float edge = 1.0;
  if (v_kind == 3) {             // virus: evenly spiked outline
    float ang = atan(v_local.y, v_local.x);
    float spikes = clamp(floor(v_rpx * 0.35), 18.0, 40.0);
    float t = abs(fract(ang * spikes / 6.2831853) - 0.5) * 2.0;  // 0 at a spike tip
    edge = 1.08 - 0.10 * t;
  }
  float alpha = 1.0 - smoothstep(edge - aa, edge + aa, d);
  if (alpha <= 0.001) discard;
  float bw = clamp(5.0 / v_rpx, 0.025, 0.14);
  float rim = smoothstep(edge - bw - aa, edge - bw + aa, d);
  vec3 inner = c * (1.05 - 0.22 * d * d) + vec3(0.10) * pow(max(0.0, 1.0 - length(v_local - vec2(-0.35, -0.35))), 3.0);
  if (v_kind == 3) {
    vec3 g = vec3(0.30, 0.86, 0.42);
    float vbw = clamp(4.0 / v_rpx, 0.04, 0.12);
    float vrim = smoothstep(edge - vbw - aa, edge - vbw + aa, d);
    inner = g * (0.78 + 0.18 * (1.0 - d * d));
    c = mix(inner, g * 0.55, vrim);
    alpha *= 0.88;
  } else {
    c = mix(inner, c * 0.55, rim);
    if (v_kind == 4) c = mix(c, vec3(1.0), rim * 0.7);  // followed player: white rim
  }
  o = vec4(c * alpha, alpha);
}`;

/** Bytes per instance: x, y, r (f32), RGB + kind (u8 x4), 32 outline bytes. */
const STRIDE = 48;

function compile(gl: WebGL2RenderingContext, vs: string, fs: string): WebGLProgram {
  const p = gl.createProgram();
  const stages: [number, string][] = [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]];
  for (const [type, src] of stages) {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? 'shader error');
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) ?? 'link error');
  return p;
}

export class Renderer {
  gl: WebGL2RenderingContext;
  bg: WebGLProgram;
  circ: WebGLProgram;
  u: Record<'bgCam' | 'bgView' | 'bgWorld' | 'cCam' | 'cView', WebGLUniformLocation | null>;
  emptyVao: WebGLVertexArrayObject;
  vao: WebGLVertexArrayObject;
  inst: WebGLBuffer;

  constructor(canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
    if (!gl) throw new Error('WebGL2 is not available in this browser');
    this.gl = gl;
    this.bg = compile(gl, BG_VS, BG_FS);
    this.circ = compile(gl, C_VS, C_FS);
    this.u = {
      bgCam: gl.getUniformLocation(this.bg, 'u_cam'),
      bgView: gl.getUniformLocation(this.bg, 'u_view'),
      bgWorld: gl.getUniformLocation(this.bg, 'u_world'),
      cCam: gl.getUniformLocation(this.circ, 'u_cam'),
      cView: gl.getUniformLocation(this.circ, 'u_view'),
    };
    this.emptyVao = gl.createVertexArray();
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.inst = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.inst);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, STRIDE, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, STRIDE, 12);
    gl.vertexAttribDivisor(2, 1);
    for (let k = 0; k < 8; k++) {
      gl.enableVertexAttribArray(3 + k);
      gl.vertexAttribPointer(3 + k, 4, gl.UNSIGNED_BYTE, true, STRIDE, 16 + 4 * k);
      gl.vertexAttribDivisor(3 + k, 1);
    }
    gl.bindVertexArray(null);
  }

  draw(memory: WebAssembly.Memory, ptr: number, count: number, cam: [number, number, number], w: number, h: number, world: number): void {
    const gl = this.gl;
    gl.viewport(0, 0, w, h);
    gl.disable(gl.BLEND);
    gl.useProgram(this.bg);
    gl.uniform3f(this.u.bgCam, cam[0], cam[1], cam[2]);
    gl.uniform2f(this.u.bgView, w, h);
    gl.uniform1f(this.u.bgWorld, world);
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (count === 0) return;
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.circ);
    gl.uniform3f(this.u.cCam, cam[0], cam[1], cam[2]);
    gl.uniform2f(this.u.cView, w, h);
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.inst);
    gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(memory.buffer, ptr, count * STRIDE), gl.STREAM_DRAW);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
    gl.bindVertexArray(null);
  }
}
