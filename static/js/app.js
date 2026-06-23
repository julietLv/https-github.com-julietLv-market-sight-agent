// static/js/app.js — AI行业市场分析助手
let currentUserId = 'user_' + Math.random().toString(36).substr(2, 9);
let isDarkTheme = false;
let isProcessing = false;

document.addEventListener('DOMContentLoaded', function() {
    loadApiKey();
    loadSectors();
    loadExampleQuestions();
    loadStats();
    updateQuickQuestions();
    checkHealth();

    setInterval(loadStats, 30000);
});

function autoResize(textarea) {
    textarea.style.height = 'auto';
    textarea.style.height = Math.min(textarea.scrollHeight, 120) + 'px';
}

async function sendQuestion() {
    const input = document.getElementById('question-input');
    const question = input.value.trim();

    if (!question) {
        showToast('请输入问题！', 'error');
        return;
    }

    if (isProcessing) {
        showToast('正在处理中，请稍候...', 'warning');
        return;
    }
    isProcessing = true;

    addMessage('user', question);
    input.value = '';
    input.style.height = 'auto';

    // 创建步骤面板（替代全屏 loading）
    const { panelEl, stepsEl } = addStepPanel();

    const headers = { 'Content-Type': 'application/json' };
    const savedKey = localStorage.getItem('deepseek_api_key');
    if (savedKey) {
        headers['X-API-Key'] = savedKey;
    }

    try {
        const response = await fetch('/api/ask-stream', {
            method: 'POST',
            headers: headers,
            body: JSON.stringify({
                question: question,
                user_id: currentUserId
            })
        });

        if (!response.ok) {
            const errData = await response.json().catch(() => ({ error: '请求失败' }));
            updateStepError(stepsEl, errData.error || '请求失败');
            return;
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        let finalAnswer = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop() || '';

            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                const jsonStr = line.slice(6).trim();
                if (!jsonStr) continue;

                let event;
                try {
                    event = JSON.parse(jsonStr);
                } catch (e) {
                    continue;
                }

                switch (event.event) {
                    case 'node_start':
                        setStepActive(stepsEl, event.node, event.label);
                        scrollToBottom();
                        break;

                    case 'node_progress':
                        setStepProgress(stepsEl, event.node, event.label, event.detail);
                        scrollToBottom();
                        break;

                    case 'node_done':
                        setStepDone(stepsEl, event.node, event.label, event.detail);
                        scrollToBottom();
                        break;

                    case 'answer':
                        finalAnswer = event.content;
                        break;

                    case 'error':
                        updateStepError(stepsEl, event.content);
                        break;

                    case 'done':
                        // 流结束
                        break;
                }
            }
        }

        // 流结束后：在步骤面板下方显示最终回答
        if (finalAnswer) {
            addMessage('assistant', finalAnswer);
            loadStats();
        }

    } catch (error) {
        console.error('请求失败:', error);
        updateStepError(stepsEl, `网络请求失败: ${error.message}`);
        showToast('网络请求失败', 'error');
    } finally {
        isProcessing = false;
    }
}


// ==================== 步骤面板 ====================

function addStepPanel() {
    const chatMessages = document.getElementById('chat-container');

    // 隐藏欢迎卡片
    const welcomeCard = chatMessages.querySelector('.welcome-card');
    if (welcomeCard) welcomeCard.style.display = 'none';

    // 构造 assistant 消息容器（包含步骤面板）
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message assistant-message';

    messageDiv.innerHTML = `
        <div class="message-avatar assistant-avatar">
            <i class="fas fa-chart-line"></i>
        </div>
        <div class="message-content">
            <div class="message-header">
                <span class="sender-name">市场分析助手</span>
                <span class="message-time">${new Date().toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' })}</span>
            </div>
            <div class="agent-steps-panel">
                <div class="steps-title">
                    <i class="fas fa-diagram-project"></i>
                    <span>Agent 协作流程</span>
                </div>
                <div class="steps-list" data-steps>
                    <div class="step-item" data-step="supervisor" data-status="pending">
                        <div class="step-icon">
                            <i class="fas fa-circle"></i>
                        </div>
                        <div class="step-text">
                            <div class="step-label">🧠 Supervisor · 分析问题</div>
                            <div class="step-detail"></div>
                        </div>
                    </div>
                    <div class="step-item" data-step="searcher" data-status="pending">
                        <div class="step-icon">
                            <i class="fas fa-circle"></i>
                        </div>
                        <div class="step-text">
                            <div class="step-label">🔎 Searcher · 检索知识库 + 联网搜索</div>
                            <div class="step-detail"></div>
                        </div>
                    </div>
                    <div class="step-item" data-step="reporter" data-status="pending">
                        <div class="step-icon">
                            <i class="fas fa-circle"></i>
                        </div>
                        <div class="step-text">
                            <div class="step-label">📝 Reporter · 生成报告</div>
                            <div class="step-detail"></div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    `;

    chatMessages.appendChild(messageDiv);
    scrollToBottom();

    const stepsEl = messageDiv.querySelector('[data-steps]');
    return { panelEl: messageDiv, stepsEl };
}

function setStepActive(stepsEl, nodeName, label) {
    const item = stepsEl.querySelector(`[data-step="${nodeName}"]`);
    if (!item) return;
    item.setAttribute('data-status', 'active');
    const iconEl = item.querySelector('.step-icon');
    iconEl.innerHTML = '<i class="fas fa-spinner fa-spin"></i>';
    const labelEl = item.querySelector('.step-label');
    if (label) labelEl.textContent = getStepPrefix(nodeName) + ' ' + label;
    // 清空之前的 detail
    const detailEl = item.querySelector('.step-detail');
    if (detailEl) detailEl.textContent = '';
}

function setStepProgress(stepsEl, nodeName, label, detail) {
    const item = stepsEl.querySelector(`[data-step="${nodeName}"]`);
    if (!item) return;
    // 保持 active 状态
    item.setAttribute('data-status', 'active');
    const labelEl = item.querySelector('.step-label');
    if (label) labelEl.textContent = getStepPrefix(nodeName) + ' ' + label;
    if (detail) {
        const detailEl = item.querySelector('.step-detail');
        detailEl.textContent = detail;
    }
}

function setStepDone(stepsEl, nodeName, label, detail) {
    const item = stepsEl.querySelector(`[data-step="${nodeName}"]`);
    if (!item) return;
    item.setAttribute('data-status', 'done');
    const iconEl = item.querySelector('.step-icon');
    iconEl.innerHTML = '<i class="fas fa-check-circle"></i>';
    const labelEl = item.querySelector('.step-label');
    if (label) labelEl.textContent = '✅ ' + label;
    if (detail) {
        const detailEl = item.querySelector('.step-detail');
        detailEl.textContent = detail;
    }
}

function updateStepError(stepsEl, errorMsg) {
    // 将所有 pending/active 步骤标为错误
    const items = stepsEl.querySelectorAll('.step-item');
    items.forEach(item => {
        const status = item.getAttribute('data-status');
        if (status === 'pending' || status === 'active') {
            item.setAttribute('data-status', 'error');
            const iconEl = item.querySelector('.step-icon');
            iconEl.innerHTML = '<i class="fas fa-exclamation-circle"></i>';
        }
    });
    // 在面板底部添加错误信息
    const errDiv = document.createElement('div');
    errDiv.className = 'step-error-msg';
    errDiv.textContent = '⚠️ ' + errorMsg;
    stepsEl.closest('.agent-steps-panel').appendChild(errDiv);
}

function getStepPrefix(nodeName) {
    const prefixes = {
        'supervisor': '🧠',
        'searcher': '🔎',
        'reporter': '📝'
    };
    return prefixes[nodeName] || '';
}

function addMessage(sender, content) {
    const chatMessages = document.getElementById('chat-container');

    const welcomeCard = chatMessages.querySelector('.welcome-card');
    if (welcomeCard) {
        welcomeCard.style.display = 'none';
    }

    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${sender}-message`;

    const avatarIcon = sender === 'user' ? 'user' : 'chart-line';

    messageDiv.innerHTML = `
        <div class="message-avatar ${sender}-avatar">
            <i class="fas fa-${avatarIcon}"></i>
        </div>
        <div class="message-content">
            <div class="message-header">
                <span class="sender-name">${sender === 'user' ? '您' : '市场分析助手'}</span>
                <span class="message-time">${new Date().toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' })}</span>
            </div>
            <div class="message-bubble">${formatMessage(content)}</div>
        </div>
    `;

    chatMessages.appendChild(messageDiv);
    scrollToBottom();
}

function formatMessage(content) {
    // 使用 marked.js 渲染 Markdown
    if (typeof marked !== 'undefined') {
        marked.setOptions({
            breaks: true,
            gfm: true,
            sanitize: false
        });
        return marked.parse(content);
    }

    // 降级处理：简易 Markdown 渲染
    let formatted = content;
    formatted = formatted.replace(/```(\w*)\n([\s\S]*?)```/g, '<pre class="code-block"><code>$2</code></pre>');
    formatted = formatted.replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');
    formatted = formatted.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    formatted = formatted.replace(/\*(.+?)\*/g, '<em>$1</em>');
    formatted = formatted.replace(/^### (.+)$/gm, '<h4 class="md-h4">$1</h4>');
    formatted = formatted.replace(/^## (.+)$/gm, '<h3 class="md-h3">$1</h3>');
    formatted = formatted.replace(/^[\-\*] (.+)$/gm, '<li class="md-li">$1</li>');
    formatted = formatted.replace(/(<li class="md-li">.*<\/li>\n?)+/g, '<ul class="md-ul">$&</ul>');
    formatted = formatted.replace(/^---+$/gm, '<hr class="md-hr">');
    formatted = formatted.replace(/\n\n/g, '</p><p>');
    formatted = formatted.replace(/\n/g, '<br>');
    if (!formatted.startsWith('<')) {
        formatted = '<p>' + formatted + '</p>';
    }
    return formatted;
}

function handleKeydown(event) {
    if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        sendQuestion();
    }
}

function scrollToBottom() {
    const chatArea = document.querySelector('.chat-area');
    chatArea.scrollTop = chatArea.scrollHeight;
}

function showToast(message, type = 'info') {
    const container = document.getElementById('toastContainer');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);

    setTimeout(() => {
        toast.remove();
    }, 3000);
}

function showLoading(show) {
    const loading = document.getElementById('loading');
    loading.classList.toggle('active', show);
}

function toggleTheme() {
    isDarkTheme = !isDarkTheme;
    document.body.setAttribute('data-theme', isDarkTheme ? 'dark' : 'light');
    localStorage.setItem('theme', isDarkTheme ? 'dark' : 'light');

    const icon = document.getElementById('themeIcon');
    icon.className = isDarkTheme ? 'fas fa-sun' : 'fas fa-moon';
}

function saveApiKey() {
    const apiKeyInput = document.getElementById('api-key');
    const apiKey = apiKeyInput.value.trim();

    if (apiKey) {
        localStorage.setItem('deepseek_api_key', apiKey);
        apiKeyInput.value = '';
        showToast('API 密钥已保存！', 'success');
    } else {
        showToast('请输入 API 密钥！', 'error');
    }
}

function loadApiKey() {
    const savedKey = localStorage.getItem('deepseek_api_key');
    if (savedKey) {
        document.getElementById('api-key').value = savedKey;
    }
}

async function clearHistory() {
    if (confirm('确定要清除当前对话历史吗？')) {
        try {
            const response = await fetch('/api/clear', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ user_id: currentUserId })
            });

            const data = await response.json();
            if (data.success) {
                const chatMessages = document.getElementById('chat-container');
                const welcomeCard = chatMessages.querySelector('.welcome-card');
                chatMessages.innerHTML = '';
                if (welcomeCard) {
                    chatMessages.appendChild(welcomeCard);
                    welcomeCard.style.display = 'block';
                }
                loadStats();
                showToast('对话历史已清除！', 'success');
            }
        } catch (error) {
            showToast('清除失败', 'error');
        }
    }
}

function showExamples() {
    document.getElementById('example-modal').classList.add('active');
}

function closeModal() {
    document.getElementById('example-modal').classList.remove('active');
}

// ==================== 行业赛道 ====================
async function loadSectors() {
    try {
        const response = await fetch('/api/sectors');
        const data = await response.json();
        if (data.success) {
            const container = document.getElementById('categories');
            container.innerHTML = '';
            const entries = Object.entries(data.sectors);
            for (const [key, info] of entries) {
                const btn = document.createElement('button');
                btn.className = 'category-btn';
                btn.innerHTML = `<i class="fas fa-${getSectorIcon(key)}"></i> ${info[0]}`;
                btn.onclick = () => askAboutSector(info);
                container.appendChild(btn);
            }
        }
    } catch (error) {
        console.error('加载赛道失败:', error);
    }
}

function getSectorIcon(sector) {
    const icons = {
        'ai_chip': 'microchip',
        'llm': 'brain',
        'cloud_ai': 'cloud',
        'open_source_ai': 'code',
        'device_ai': 'mobile-screen',
        'embodied_ai': 'robot',
        'semiconductor': 'industry',
        'ai_app': 'mobile-button'
    };
    return icons[sector] || 'chart-line';
}

function askAboutSector(info) {
    const keywords = info.slice(1).join('、');
    const questions = [
        `${info[0]}领域有哪些核心玩家？它们各自的优劣势是什么？`,
        `关于${info[0]}的最新趋势和竞争格局是怎样的？`
    ];
    const q = questions[Math.floor(Math.random() * questions.length)];
    document.getElementById('question-input').value = q;
    document.getElementById('question-input').focus();
}

// ==================== 示例问题 ====================
async function loadExampleQuestions() {
    try {
        const response = await fetch('/api/example-questions');
        const data = await response.json();
        if (data.success) {
            const container = document.getElementById('example-list');
            container.innerHTML = '';
            data.examples.forEach((example) => {
                const div = document.createElement('div');
                div.className = 'example-item';
                div.textContent = example;
                div.onclick = () => {
                    document.getElementById('question-input').value = example;
                    closeModal();
                };
                container.appendChild(div);
            });
            updateQuickQuestions(data.examples.slice(0, 5));
        }
    } catch (error) {
        console.error('加载示例问题失败:', error);
    }
}

function updateQuickQuestions(questions) {
    const container = document.getElementById('quick-questions');
    if (!questions) {
        questions = [
            'NVIDIA的护城河是什么？',
            'OpenAI和Anthropic各有什么优势？',
            'DeepSeek的竞争力在哪？'
        ];
    }
    container.innerHTML = '';
    questions.forEach(question => {
        const btn = document.createElement('button');
        btn.className = 'quick-question';
        btn.textContent = question;
        btn.onclick = () => {
            document.getElementById('question-input').value = question;
            document.getElementById('question-input').focus();
        };
        container.appendChild(btn);
    });
}

// ==================== 统计 & 健康检查 ====================
async function loadStats() {
    try {
        const response = await fetch('/api/stats');
        const data = await response.json();
        if (data.success) {
            document.getElementById('active-users').textContent = data.stats.active_users;
            document.getElementById('total-questions').textContent = data.stats.total_questions;
        }
    } catch (error) {
        console.error('加载统计信息失败:', error);
    }
}

async function checkHealth() {
    try {
        const response = await fetch('/api/health');
        const data = await response.json();
        const statusEl = document.getElementById('status');
        if (data.status === 'healthy') {
            statusEl.textContent = '正常';
            statusEl.className = 'stat-number healthy';
        }
    } catch (error) {
        document.getElementById('status').textContent = '异常';
        document.getElementById('status').className = 'stat-number';
    }
}

// ==================== 主题恢复 ====================
const savedTheme = localStorage.getItem('theme');
if (savedTheme === 'dark') {
    isDarkTheme = true;
    document.body.setAttribute('data-theme', 'dark');
    const themeIcon = document.getElementById('themeIcon');
    if (themeIcon) themeIcon.className = 'fas fa-sun';
}
