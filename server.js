require('dotenv').config();
const express = require('express');
const cors = require('cors');
const rateLimit = require('express-rate-limit');
const path = require('path');

const app = express();
const PORT = Number(process.env.PORT) || 3000;
const GEMINI_API_KEY = (process.env.GEMINI_API_KEY || '').trim();
const DEFAULT_MODEL = (process.env.GEMINI_MODEL || 'gemini-flash-latest').trim();

// Whitelist allowed models so clients cannot invoke arbitrary/expensive endpoints
const ALLOWED_MODELS = Array.from(new Set([
  DEFAULT_MODEL,
  'gemini-flash-latest',
  'gemini-flash-lite-latest',
  'gemini-3.1-flash-lite',
  'gemini-3.5-flash-lite',
  'gemini-3-flash-preview',
  'gemini-3.1-pro-preview',
  'gemini-2.5-flash-lite',
  'gemini-2.5-pro'
]));

const ALLOWED_IMAGE_MIMES = new Set([
  'image/png',
  'image/jpeg',
  'image/webp',
  'image/gif'
]);

const MAX_MESSAGES = 40;
const MAX_TOTAL_CHARS = 80000;
const MAX_PART_TEXT_CHARS = 20000;
const MAX_SYSTEM_CHARS = 4000;
const MAX_OUTPUT_TOKENS_LIMIT = 4096;

// Important for accurate per-IP rate limiting behind Render / Railway / Nginx / Cloudflare
app.set('trust proxy', 1);
app.disable('x-powered-by');

// Basic security headers
app.use((req, res, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
  next();
});

// CORS: allow same-origin requests + explicitly configured origins
const allowedOrigins = (process.env.ALLOWED_ORIGINS || '')
  .split(',')
  .map(o => o.trim())
  .filter(Boolean);

app.use(cors({
  origin(origin, callback) {
    // Allow same-origin / non-browser requests with no Origin header
    if (!origin) return callback(null, true);
    if (allowedOrigins.length === 0) return callback(null, false);
    return callback(null, allowedOrigins.includes(origin));
  },
  methods: ['GET', 'POST', 'OPTIONS'],
  allowedHeaders: ['Content-Type']
}));

// Support up to 4 MB image attachments encoded as base64
app.use(express.json({ limit: '6mb' }));

// Rate limit for /api/chat: 20 requests per minute per IP
const chatLimiter = rateLimit({
  windowMs: 60 * 1000,
  max: 20,
  standardHeaders: true,
  legacyHeaders: false,
  message: {
    error: 'Too many requests. Please wait 1 minute and try again (limit: 20 requests/min).'
  }
});

// Light general limiter for other API routes
const apiLimiter = rateLimit({
  windowMs: 60 * 1000,
  max: 60,
  standardHeaders: true,
  legacyHeaders: false,
  message: { error: 'Too many requests. Please slow down.' }
});

// Input validation & sanitization helper
function validateAndSanitizePayload(body) {
  if (!body || typeof body !== 'object') {
    return { ok: false, error: 'Invalid JSON request body.' };
  }

  const { contents, systemInstruction, generationConfig, tools, model } = body;

  if (!Array.isArray(contents) || contents.length === 0) {
    return { ok: false, error: 'Request must include a non-empty contents array.' };
  }
  if (contents.length > MAX_MESSAGES) {
    return { ok: false, error: `Conversation limit exceeded (max ${MAX_MESSAGES} messages). Start a new chat.` };
  }

  const selectedModel = typeof model === 'string' && ALLOWED_MODELS.includes(model.trim())
    ? model.trim()
    : DEFAULT_MODEL;

  let totalChars = 0;
  const sanitizedContents = [];

  for (const msg of contents) {
    if (!msg || (msg.role !== 'user' && msg.role !== 'model')) {
      return { ok: false, error: 'Invalid message role.' };
    }
    if (!Array.isArray(msg.parts) || msg.parts.length === 0 || msg.parts.length > 4) {
      return { ok: false, error: 'Each message must have 1 to 4 parts.' };
    }

    const sanitizedParts = [];
    for (const part of msg.parts) {
      if (!part || typeof part !== 'object') {
        return { ok: false, error: 'Invalid message part.' };
      }

      if (typeof part.text === 'string') {
        if (part.text.length > MAX_PART_TEXT_CHARS) {
          return { ok: false, error: `Message text too long (max ${MAX_PART_TEXT_CHARS} chars).` };
        }
        totalChars += part.text.length;
        sanitizedParts.push({ text: part.text });
      } else if (part.inline_data && typeof part.inline_data === 'object') {
        const mime = String(part.inline_data.mime_type || '').toLowerCase();
        const data = String(part.inline_data.data || '');
        if (!ALLOWED_IMAGE_MIMES.has(mime)) {
          return { ok: false, error: 'Unsupported image MIME type. Use PNG, JPEG, WEBP, or GIF.' };
        }
        if (!data || data.length > 5.5 * 1024 * 1024) {
          return { ok: false, error: 'Attached image is empty or exceeds 4 MB limit.' };
        }
        sanitizedParts.push({
          inline_data: { mime_type: mime, data }
        });
      } else {
        return { ok: false, error: 'Unsupported part type.' };
      }
    }

    sanitizedContents.push({ role: msg.role, parts: sanitizedParts });
  }

  if (totalChars > MAX_TOTAL_CHARS) {
    return { ok: false, error: 'Total conversation text is too large. Please start a new chat.' };
  }

  const payload = { contents: sanitizedContents };

  // Optional system instruction (clamped)
  const sysText = systemInstruction?.parts?.[0]?.text;
  if (typeof sysText === 'string' && sysText.trim()) {
    payload.systemInstruction = {
      parts: [{ text: sysText.slice(0, MAX_SYSTEM_CHARS) }]
    };
  }

  // Clamp generationConfig so clients cannot abuse token budgets
  const temp = Number(generationConfig?.temperature);
  const maxTokens = Number(generationConfig?.maxOutputTokens);
  payload.generationConfig = {
    temperature: Number.isFinite(temp) ? Math.min(Math.max(temp, 0), 1.5) : 0.7,
    maxOutputTokens: Number.isFinite(maxTokens)
      ? Math.min(Math.max(Math.floor(maxTokens), 1), MAX_OUTPUT_TOKENS_LIMIT)
      : 4096
  };

  // Optional Google Search grounding tool
  if (Array.isArray(tools) && tools.some(t => t && typeof t.google_search === 'object')) {
    payload.tools = [{ google_search: {} }];
  }

  return { ok: true, model: selectedModel, payload };
}

// Health check endpoint (never leaks API key)
app.get('/api/health', apiLimiter, (req, res) => {
  res.json({
    ok: true,
    configured: Boolean(GEMINI_API_KEY),
    model: DEFAULT_MODEL,
    models: ALLOWED_MODELS
  });
});

// Streaming SSE chat proxy endpoint
app.post('/api/chat', chatLimiter, async (req, res) => {
  if (!GEMINI_API_KEY) {
    return res.status(503).json({
      error: 'Server API key is not configured. Please set GEMINI_API_KEY in .env.'
    });
  }

  const validated = validateAndSanitizePayload(req.body);
  if (!validated.ok) {
    return res.status(400).json({ error: validated.error });
  }

  const abortController = new AbortController();
  const handleClose = () => {
    if (!res.writableEnded) {
      abortController.abort();
    }
  };
  req.on('close', handleClose);

  const geminiUrl =
    `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(validated.model)}` +
    `:streamGenerateContent?alt=sse&key=${encodeURIComponent(GEMINI_API_KEY)}`;

  try {
    const upstreamRes = await fetch(geminiUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(validated.payload),
      signal: abortController.signal
    });

    if (!upstreamRes.ok) {
      const errData = await upstreamRes.json().catch(() => ({}));
      const msg = errData.error?.message || upstreamRes.statusText || 'Upstream Gemini API error';
      const status = upstreamRes.status >= 400 && upstreamRes.status < 600 ? upstreamRes.status : 502;
      return res.status(status).json({ error: msg });
    }

    if (!upstreamRes.body) {
      return res.status(502).json({ error: 'Streaming response unavailable from Gemini API.' });
    }

    // Configure Server-Sent Events (SSE) headers
    res.status(200);
    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    if (typeof res.flushHeaders === 'function') res.flushHeaders();

    const reader = upstreamRes.body.getReader();
    const decoder = new TextDecoder();

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      res.write(decoder.decode(value, { stream: true }));
    }

    const tail = decoder.decode();
    if (tail) res.write(tail);
    res.end();
  } catch (err) {
    if (err.name === 'AbortError') {
      if (!res.writableEnded) res.end();
      return;
    }
    console.error('Gemini proxy error:', err.message);
    if (!res.headersSent) {
      return res.status(502).json({ error: 'Failed to reach Gemini API. Please try again.' });
    }
    res.end();
  } finally {
    req.off('close', handleClose);
  }
});

// Serve static frontend files from /public
const publicDir = path.join(__dirname, 'public');
app.use(express.static(publicDir, {
  index: 'index.html',
  maxAge: '1h'
}));

// Fallback to index.html for unknown non-API GET routes
app.get(/^\/(?!api\/).*/, (req, res) => {
  res.sendFile(path.join(publicDir, 'index.html'));
});

// Handle malformed JSON payloads cleanly
app.use((err, req, res, next) => {
  if (err && err.type === 'entity.parse.failed') {
    return res.status(400).json({ error: 'Invalid JSON payload.' });
  }
  if (err && err.type === 'entity.too.large') {
    return res.status(413).json({ error: 'Payload too large (max 6 MB).' });
  }
  next(err);
});

app.listen(PORT, () => {
  console.log(`Creator Saathi AI server running at http://localhost:${PORT}`);
  if (!GEMINI_API_KEY) {
    console.warn('WARNING: GEMINI_API_KEY is not set in .env!');
  }
});