import 'dotenv/config';
import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = process.env.PORT ? Number(process.env.PORT) : 5173;

app.use(express.json({ limit: '1mb' }));

app.use((req, res, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'no-referrer');
  next();
});

app.use(express.static(__dirname));

function buildAssistantReply(userText) {
  const text = String(userText ?? '').trim();
  if (!text) return 'Say something or type a message, and I’ll reply here.';

  const lower = text.toLowerCase();
  if (/(^|\b)(hi|hello|hey)(\b|$)/.test(lower)) {
    return "Hi! I’m your voice assistant. You can type or use the mic, and I’ll answer in text and voice.";
  }
  if (/(^|\b)(who are you|what are you)(\b|$)/.test(lower)) {
    return "I’m a simple AI voice assistant demo. I can take text or speech input and respond with text plus a Murf-generated voice.";
  }
  if (/(^|\b)(help|how to use)(\b|$)/.test(lower)) {
    return "Type a message or press the mic button to speak. Then hit Send. You’ll get the response as text and you can press Play to hear the voice.";
  }

  return `You said: “${text}”.\n\nIf you want real AI answers (not just a demo), add an LLM key (e.g. OpenAI) on the server and I’ll wire it in.`;
}

async function murfTts({ text, voiceId, locale, format }) {
  const apiKey = process.env.MURF_API_KEY;
  if (!apiKey) {
    return { audioUrl: null, warning: 'MURF_API_KEY not set on server.' };
  }

  const resp = await fetch('https://api.murf.ai/v1/speech/generate', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'api-key': apiKey
    },
    body: JSON.stringify({
      text,
      voiceId: voiceId || 'Natalie',
      locale: locale || 'en-US',
      format: format || 'MP3'
    })
  });

  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const msg = data?.message || data?.error || JSON.stringify(data);
    throw new Error(`Murf TTS failed (${resp.status}): ${msg}`);
  }

  return {
    audioUrl: data?.audioFile ?? null,
    murf: data
  };
}

app.post('/api/assist', async (req, res) => {
  try {
    const { text, voiceId, locale } = req.body ?? {};
    const assistantText = buildAssistantReply(text);

    const tts = await murfTts({
      text: assistantText,
      voiceId,
      locale,
      format: 'MP3'
    }).catch((err) => ({
      audioUrl: null,
      warning: err?.message || String(err)
    }));

    res.json({
      ok: true,
      assistantText,
      audioUrl: tts.audioUrl,
      warning: tts.warning ?? null
    });
  } catch (err) {
    res.status(500).json({
      ok: false,
      error: err?.message || String(err)
    });
  }
});

app.get('/health', (_req, res) => res.json({ ok: true }));

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT}`);
});

