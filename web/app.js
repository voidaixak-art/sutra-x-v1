// ============================================================================
// SUTRA-X: CHATGPT-GRADE SOVEREIGN AI INTERFACE
// Fast, distraction-free daylight mode interface for Founder Akash Ji
// ============================================================================

document.addEventListener('DOMContentLoaded', () => {
    // ------------------------------------------------------------------------
    // DOM ELEMENTS
    // ------------------------------------------------------------------------
    const promptInput = document.getElementById('prompt-input');
    const sendBtn = document.getElementById('send-btn');
    const messagesList = document.getElementById('messages-list');
    const welcomeHero = document.getElementById('welcome-hero');
    const chatContainer = document.getElementById('chat-container');
    const micBtn = document.getElementById('mic-btn');
    const voiceToggle = document.getElementById('voice-toggle');
    const newChatBtn = document.getElementById('new-chat-btn');
    const sidebarToggle = document.getElementById('sidebar-toggle');
    const sidebar = document.getElementById('sidebar');
    const themeToggle = document.getElementById('theme-toggle');
    const telemetryInfo = document.getElementById('telemetry-info');
    const suggestionCards = document.querySelectorAll('.suggestion-card');
    const quickChips = document.querySelectorAll('.quick-chip');

    let speechEnabled = true;
    let isGenerating = false;

    // ------------------------------------------------------------------------
    // THEME & SIDEBAR PREFERENCES
    // ------------------------------------------------------------------------
    const savedTheme = localStorage.getItem('sutra_theme') || 'day';
    if (savedTheme === 'dark') {
        document.body.classList.remove('day-mode');
        document.body.classList.add('dark-mode');
        if (themeToggle) themeToggle.textContent = '☀️ Day';
    } else {
        document.body.classList.remove('dark-mode');
        document.body.classList.add('day-mode');
        if (themeToggle) themeToggle.textContent = '🌙 Dark';
    }

    if (themeToggle) {
        themeToggle.addEventListener('click', () => {
            if (document.body.classList.contains('dark-mode')) {
                document.body.classList.remove('dark-mode');
                document.body.classList.add('day-mode');
                themeToggle.textContent = '🌙 Dark';
                localStorage.setItem('sutra_theme', 'day');
            } else {
                document.body.classList.remove('day-mode');
                document.body.classList.add('dark-mode');
                themeToggle.textContent = '☀️ Day';
                localStorage.setItem('sutra_theme', 'dark');
            }
        });
    }

    if (sidebarToggle && sidebar) {
        sidebarToggle.addEventListener('click', () => {
            sidebar.classList.toggle('collapsed');
        });
    }

    // ------------------------------------------------------------------------
    // AUTO-EXPANDING TEXTAREA
    // ------------------------------------------------------------------------
    function updateSendBtnState() {
        if (!sendBtn || !promptInput) return;
        const hasText = promptInput.value.trim().length > 0;
        sendBtn.disabled = !hasText || isGenerating;
        sendBtn.classList.toggle('active', hasText && !isGenerating);
    }

    if (promptInput) {
        promptInput.addEventListener('input', () => {
            promptInput.style.height = 'auto';
            promptInput.style.height = Math.min(promptInput.scrollHeight, 180) + 'px';
            updateSendBtnState();
        });

        promptInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                if (!sendBtn.disabled) {
                    handleSendMessage();
                }
            }
        });
    }

    // ------------------------------------------------------------------------
    // NEW CHAT BUTTON
    // ------------------------------------------------------------------------
    if (newChatBtn) {
        newChatBtn.addEventListener('click', () => {
            messagesList.innerHTML = '';
            welcomeHero.style.display = 'flex';
            promptInput.value = '';
            promptInput.style.height = 'auto';
            updateSendBtnState();
            promptInput.focus();
        });
    }

    // ------------------------------------------------------------------------
    // SUGGESTIONS & SIDEBAR CLICKS
    // ------------------------------------------------------------------------
    suggestionCards.forEach(card => {
        card.addEventListener('click', () => {
            const query = card.getAttribute('data-q');
            if (query) {
                promptInput.value = query;
                updateSendBtnState();
                handleSendMessage();
            }
        });
    });

    quickChips.forEach(chip => {
        chip.addEventListener('click', () => {
            const query = chip.getAttribute('data-q');
            if (query) {
                promptInput.value = query;
                updateSendBtnState();
                handleSendMessage();
            }
        });
    });

    // ------------------------------------------------------------------------
    // SPEECH SYNTHESIS (MUH / VĀC ENGINE)
    // ------------------------------------------------------------------------
    if (voiceToggle) {
        voiceToggle.addEventListener('click', () => {
            speechEnabled = !speechEnabled;
            voiceToggle.classList.toggle('active', speechEnabled);
            voiceToggle.innerHTML = speechEnabled ? '🔊' : '🔇';
            voiceToggle.title = speechEnabled ? 'Muh: Speak responses aloud' : 'Muh: Muted';
        });
    }

    function speakAloud(text) {
        if (!speechEnabled || !window.speechSynthesis) return;
        window.speechSynthesis.cancel();

        // Strip markdown characters, backticks, emojis for smooth natural speech
        const cleanText = text
            .replace(/[*_#`~>]/g, '')
            .replace(/🛡️|⚡|☀️|🌌|📁|🧠|✨/g, '')
            .replace(/\s+/g, ' ')
            .trim();

        if (!cleanText) return;

        const utterance = new SpeechSynthesisUtterance(cleanText);
        utterance.rate = 1.05;
        utterance.pitch = 1.0;
        
        // Try selecting a good natural Hindi or English voice
        const voices = window.speechSynthesis.getVoices();
        const preferredVoice = voices.find(v => v.lang.startsWith('hi') || v.lang.startsWith('en-IN')) || voices[0];
        if (preferredVoice) {
            utterance.voice = preferredVoice;
        }

        window.speechSynthesis.speak(utterance);
    }

    // ------------------------------------------------------------------------
    // SPEECH RECOGNITION (KAAN / ŚROTRA ENGINE)
    // ------------------------------------------------------------------------
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    let recognition = null;
    let isListening = false;

    if (SpeechRecognition && micBtn) {
        recognition = new SpeechRecognition();
        recognition.continuous = false;
        recognition.interimResults = false;
        recognition.lang = 'hi-IN';

        recognition.onstart = () => {
            isListening = true;
            micBtn.classList.add('recording');
            micBtn.innerHTML = '🔴';
            micBtn.title = 'Listening (Kaan active)...';
        };

        recognition.onresult = (event) => {
            const transcript = event.results[0][0].transcript;
            promptInput.value = transcript;
            updateSendBtnState();
            handleSendMessage();
        };

        recognition.onerror = () => {
            resetMic();
        };

        recognition.onend = () => {
            resetMic();
        };

        function resetMic() {
            isListening = false;
            micBtn.classList.remove('recording');
            micBtn.innerHTML = '🎙️';
            micBtn.title = 'Kaan: Voice input';
        }

        micBtn.addEventListener('click', () => {
            if (isListening) {
                recognition.stop();
            } else {
                try {
                    recognition.start();
                } catch (_) {
                    recognition.stop();
                }
            }
        });
    }

    // ------------------------------------------------------------------------
    // CHAT MESSAGE RENDERING
    // ------------------------------------------------------------------------
    function scrollToBottom() {
        if (chatContainer) {
            chatContainer.scrollTo({
                top: chatContainer.scrollHeight,
                behavior: 'smooth'
            });
        }
    }

    function appendUserMessage(text) {
        if (welcomeHero) welcomeHero.style.display = 'none';

        const row = document.createElement('div');
        row.className = 'message-row user';

        const bubble = document.createElement('div');
        bubble.className = 'message-bubble';
        bubble.textContent = text;

        row.appendChild(bubble);
        messagesList.appendChild(row);
        scrollToBottom();
    }

    function appendThinkingIndicator() {
        const row = document.createElement('div');
        row.className = 'message-row ai thinking-row';
        row.id = 'thinking-indicator';

        row.innerHTML = `
            <div class="message-avatar ai-avatar-tag">⚡</div>
            <div class="message-body">
                <div class="message-sender">
                    <span>SUTRA-X</span>
                    <span class="message-time">Reasoning...</span>
                </div>
                <div class="thinking-dots">
                    <span class="dot"></span>
                    <span class="dot"></span>
                    <span class="dot"></span>
                </div>
            </div>
        `;

        messagesList.appendChild(row);
        scrollToBottom();
    }

    function removeThinkingIndicator() {
        const indicator = document.getElementById('thinking-indicator');
        if (indicator) indicator.remove();
    }

    function formatMarkdown(text) {
        if (!text) return '';
        // Escape HTML
        let html = text
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;');

        // Bold
        html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
        // Italic
        html = html.replace(/\*(.*?)\*/g, '<em>$1</em>');
        // Inline code
        html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
        // Convert linebreaks
        html = html.replace(/\n\n/g, '</p><p>');
        html = html.replace(/\n/g, '<br>');
        return `<p>${html}</p>`;
    }

    function appendAiMessage(data) {
        removeThinkingIndicator();

        const row = document.createElement('div');
        row.className = 'message-row ai';

        const now = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        const spokenText = data.spoken_response || "Samadhan prapt hua.";

        // Proof HTML if available
        let proofHtml = '';
        if (data.proof && (data.proof.pratijna || data.proof.hetu)) {
            proofHtml = `
                <div class="nyaya-proof-section">
                    <button class="nyaya-proof-toggle" onclick="this.nextElementSibling.classList.toggle('hidden');">
                        <span>🛡️ Navya-Nyaya Proof (0% Hallucination)</span>
                        <span class="accordion-arrow">▼</span>
                    </button>
                    <div class="nyaya-proof-box hidden">
                        <div class="proof-row"><span class="proof-label">Pratijñā (Thesis):</span> <span>${data.proof.pratijna}</span></div>
                        <div class="proof-row"><span class="proof-label">Hetu (Cause):</span> <span>${data.proof.hetu}</span></div>
                        <div class="proof-row"><span class="proof-label">Udāharaṇa (Law):</span> <span>${data.proof.udaharana}</span></div>
                        <div class="proof-row"><span class="proof-label">Upanaya (Application):</span> <span>${data.proof.upanaya}</span></div>
                        <div class="proof-row"><span class="proof-label">Nigamana (Conclusion):</span> <span>${data.proof.nigamana}</span></div>
                    </div>
                </div>
            `;
        }

        row.innerHTML = `
            <div class="message-avatar ai-avatar-tag">⚡</div>
            <div class="message-body">
                <div class="message-sender">
                    <span>SUTRA-X</span>
                    <span class="message-time">${now}</span>
                </div>
                <div class="message-bubble">
                    ${formatMarkdown(spokenText)}
                    ${proofHtml}
                </div>
                <div class="message-actions">
                    <button class="action-btn copy-btn" title="Copy response">
                        📋 Copy
                    </button>
                    <button class="action-btn speak-btn" title="Speak aloud">
                        🔊 Read
                    </button>
                </div>
            </div>
        `;

        // Wire copy button
        const copyBtn = row.querySelector('.copy-btn');
        if (copyBtn) {
            copyBtn.addEventListener('click', () => {
                navigator.clipboard.writeText(spokenText).then(() => {
                    copyBtn.textContent = '✓ Copied';
                    setTimeout(() => { copyBtn.textContent = '📋 Copy'; }, 2000);
                });
            });
        }

        // Wire read button
        const speakBtn = row.querySelector('.speak-btn');
        if (speakBtn) {
            speakBtn.addEventListener('click', () => {
                speakAloud(spokenText);
            });
        }

        messagesList.appendChild(row);
        scrollToBottom();

        // Speak response if voice active
        speakAloud(spokenText);
    }

    // ------------------------------------------------------------------------
    // SEND MESSAGE HANDLER
    // ------------------------------------------------------------------------
    async function handleSendMessage() {
        if (isGenerating) return;
        const text = promptInput.value.trim();
        if (!text) return;

        isGenerating = true;
        updateSendBtnState();

        // Render user message
        appendUserMessage(text);

        // Reset input box
        promptInput.value = '';
        promptInput.style.height = 'auto';
        updateSendBtnState();

        // Show thinking animation
        appendThinkingIndicator();

        try {
            const res = await fetch('/api/dialogue', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: text })
            });

            if (res.ok) {
                const data = await res.json();
                appendAiMessage(data);

                // Update memory norm telemetry in header
                if (data.matrix && telemetryInfo) {
                    let norm = 0;
                    for (let i = 0; i < data.matrix.length; i++) {
                        norm += data.matrix[i] * data.matrix[i];
                    }
                    norm = Math.sqrt(norm);
                    telemetryInfo.textContent = `Memory Norm: ${norm.toFixed(4)} | 0% Hallucination`;
                }
            } else {
                removeThinkingIndicator();
                appendAiMessage({
                    spoken_response: "Kshama karein, anuman prakriya me truti aayi. Kripya punah prayas karein."
                });
            }
        } catch (err) {
            console.error('Dialogue error:', err);
            removeThinkingIndicator();
            appendAiMessage({
                spoken_response: "Network / Server se sampark nahi ho paya. Backend chal raha hai ya nahi jaanch karein."
            });
        } finally {
            isGenerating = false;
            updateSendBtnState();
            promptInput.focus();
        }
    }

    if (sendBtn) {
        sendBtn.addEventListener('click', handleSendMessage);
    }

    // ------------------------------------------------------------------------
    // PERIODIC STATUS POLLING (HEADER PILL)
    // ------------------------------------------------------------------------
    async function pollStatus() {
        try {
            const res = await fetch('/api/status');
            if (res.ok) {
                const status = await res.json();
                if (telemetryInfo && status.state_norm !== undefined) {
                    telemetryInfo.textContent = `SUTRA-X v2.0 | Memory Norm: ${status.state_norm.toFixed(4)} | Sutras: ${status.active_sutras || 0}`;
                }
            }
        } catch (_) {}
    }

    setInterval(pollStatus, 4000);
    pollStatus();
    updateSendBtnState();
});
