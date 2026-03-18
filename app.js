const $ = (id) => document.getElementById(id);

const micBtn = $('micBtn');
const micLabel = $('micLabel');
const sttHint = $('sttHint');
const textEl = $('text');
const sendBtn = $('sendBtn');
const clearBtn = $('clearBtn');
const outExplanation = $('outExplanation');
const outCode = $('outCode');
const codeBlock = $('codeBlock');
const audio = $('audio');
const statusEl = $('status');
const warnEl = $('warn');
const voiceIdEl = $('voiceId');
const localeEl = $('locale');

function setStatus(msg) {
  statusEl.textContent = msg;
}

function setWarning(msg) {
  if (!msg) {
    warnEl.hidden = true;
    warnEl.textContent = '';
    return;
  }
  warnEl.hidden = false;
  warnEl.textContent = msg;
}

async function send() {
  const text = (textEl.value || '').trim();
  const voiceId = (voiceIdEl.value || '').trim();
  const locale = (localeEl.value || '').trim();

  setWarning(null);
  audio.removeAttribute('src');
  audio.load();

  setStatus('Thinking…');
  sendBtn.disabled = true;

  try {
    const resp = await fetch('/api/assist', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, voiceId, locale })
    });

    const data = await resp.json().catch(() => ({}));
    if (!resp.ok || !data.ok) {
      throw new Error(data?.error || `Request failed (${resp.status})`);
    }

    const explanation = (data.explanationText ?? '').trim();
    const code = (data.codeText ?? '').trim();

    outExplanation.textContent = explanation || (data.assistantText ?? '');

    if (code) {
      codeBlock.hidden = false;
      outCode.textContent = code;
    } else {
      codeBlock.hidden = true;
      outCode.textContent = '';
    }

    if (data.audioUrl) {
      audio.src = data.audioUrl;
      setStatus('Done. Press Play to hear the voice.');
    } else {
      setStatus('Done (no audio).');
    }

    if (data.warning) setWarning(data.warning);
  } catch (err) {
    setStatus('Error.');
    setWarning(err?.message || String(err));
  } finally {
    sendBtn.disabled = false;
  }
}

sendBtn.addEventListener('click', send);
clearBtn.addEventListener('click', () => {
  textEl.value = '';
  outExplanation.textContent = 'Your response will appear here.';
  codeBlock.hidden = true;
  outCode.textContent = '';
  setWarning(null);
  audio.removeAttribute('src');
  audio.load();
  setStatus('Ready.');
});

// Speech-to-text (browser)
let recognition = null;
let isListening = false;

function supportSpeechRecognition() {
  return 'webkitSpeechRecognition' in window || 'SpeechRecognition' in window;
}

function createRecognition() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const r = new SR();
  r.continuous = false;
  r.interimResults = true;
  r.lang = localeEl.value || 'en-US';
  return r;
}

function setMicUI(listening) {
  isListening = listening;
  micBtn.classList.toggle('listening', listening);
  micBtn.setAttribute('aria-pressed', listening ? 'true' : 'false');
  micLabel.textContent = listening ? 'Listening…' : 'Mic';
}

function startListening() {
  if (!supportSpeechRecognition()) {
    sttHint.hidden = false;
    return;
  }

  sttHint.hidden = true;

  recognition = createRecognition();
  recognition.lang = localeEl.value || 'en-US';
  let finalTranscript = '';

  recognition.onresult = (event) => {
    let interim = '';
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const res = event.results[i];
      const txt = res[0]?.transcript ?? '';
      if (res.isFinal) finalTranscript += txt;
      else interim += txt;
    }
    const combined = (finalTranscript + interim).trim();
    if (combined) textEl.value = combined;
  };

  recognition.onerror = () => {
    setMicUI(false);
  };

  recognition.onend = () => {
    setMicUI(false);
  };

  setMicUI(true);
  try {
    recognition.start();
  } catch {
    setMicUI(false);
  }
}

function stopListening() {
  try {
    recognition?.stop?.();
  } finally {
    setMicUI(false);
  }
}

micBtn.addEventListener('click', () => {
  if (isListening) stopListening();
  else startListening();
});

localeEl.addEventListener('change', () => {
  if (recognition) recognition.lang = localeEl.value || 'en-US';
});

