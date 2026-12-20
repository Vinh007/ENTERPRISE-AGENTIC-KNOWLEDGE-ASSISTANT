/**
 * ==============================================================================
 * TỆP TIN: app/frontend/app.js
 * MỤC ĐÍCH: Logic điều khiển giao diện người dùng SPA Tối giản (Minimalist UI)
 * ------------------------------------------------------------------------------
 * CHỨC NĂNG CHÍNH:
 * 1. Quản lý 2 Tab: [Trò chuyện] & [Kho tài liệu].
 * 2. Điều khiển đóng/mở Sidebar & Chuyển đổi Theme Sáng/Tối (Light/Dark).
 * 3. Quản lý phiên hội thoại trên RAM (Session Storage).
 * 4. Kết nối API `/api/chat` hỗ trợ cả SSE Streaming và Non-streaming JSON.
 * 5. Hiệu ứng Typing Indicator (Bouncing Dots) và Accordion Quá trình xử lý (Thought).
 * 6. Hiển thị trích dẫn nguồn 2 lớp (Two-Tier Citation) với số [1], [2] siêu gọn.
 * 7. Bảng Dashboard quản lý tài liệu tri thức (CRUD & Real-time Reindexing).
 * 8. Giám sát hệ thống và đo lường hiệu năng thời gian thực (P50, P95, TTFT).
 * ==============================================================================
 */

// Khóa lưu trữ trên sessionStorage (RAM của tab trình duyệt)
const SESSIONS_STORAGE_KEY = "enterprise_assistant_sessions";
const THEME_STORAGE_KEY = "enterprise_assistant_theme";

// Trạng thái ứng dụng
const state = {
  sessionId: null,
  sessions: {},
  isStreaming: true,
  isProcessing: false,
  documents: []
};

// Các phần tử DOM chính
const elements = {
  // Navigation & Tabs
  tabBtnChat: document.getElementById("tab-btn-chat"),
  tabBtnDocs: document.getElementById("tab-btn-docs"),
  viewChat: document.getElementById("view-chat"),
  viewDocs: document.getElementById("view-docs"),
  btnToggleSidebar: document.getElementById("btn-toggle-sidebar"),
  sidebar: document.getElementById("sidebar"),
  btnThemeToggle: document.getElementById("btn-theme-toggle"),

  // Chat Area
  messagesContainer: document.getElementById("messages-container"),
  chatForm: document.getElementById("chat-form"),
  userInput: document.getElementById("user-input"),
  btnSend: document.getElementById("btn-send"),
  chkStreaming: document.getElementById("chk-streaming"),

  // Sessions Management
  btnNewChat: document.getElementById("btn-new-chat"),
  btnClearSessions: document.getElementById("btn-clear-sessions"),
  sessionList: document.getElementById("session-list"),
  sessionCount: document.getElementById("session-count"),

  // Documents Management (Tab 2)
  docSearchInput: document.getElementById("doc-search-input"),
  uploadDropzone: document.getElementById("upload-dropzone"),
  fileInput: document.getElementById("file-input"),
  documentList: document.getElementById("document-list"),
  docCount: document.getElementById("doc-count"),
  totalChunksCount: document.getElementById("total-chunks-count"),
  btnReindex: document.getElementById("btn-reindex"),

  // System Status & Metrics
  systemStatusText: document.getElementById("system-status-text"),
  statusDot: document.querySelector(".status-dot"),
  btnViewMetrics: document.getElementById("btn-view-metrics"),
  metricsModal: document.getElementById("metrics-modal"),
  btnCloseModal: document.getElementById("btn-close-modal"),
  metricsContent: document.getElementById("metrics-modal-content")
};

// Khởi tạo marked.js nếu có
if (typeof marked !== "undefined") {
  marked.setOptions({
    gfm: true,
    breaks: true
  });
}

/**
 * Khởi động ứng dụng khi DOM sẵn sàng
 */
document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  setupEventListeners();
  initSessionManager();
  fetchHealthStatus();
  fetchDocuments();
  setInterval(fetchHealthStatus, 15000);
});

/**
 * ==============================================================================
 * THEME & NAVIGATION CONTROLLERS
 * ==============================================================================
 */

/**
 * Khởi tạo theme từ bộ nhớ (mặc định là Light Mode chuẩn ảnh positive)
 */
function initTheme() {
  const saved = localStorage.getItem(THEME_STORAGE_KEY) || "light";
  if (saved === "dark") {
    document.body.classList.add("dark-theme");
    if (elements.btnThemeToggle) elements.btnThemeToggle.textContent = "☀️";
  } else {
    document.body.classList.remove("dark-theme");
    if (elements.btnThemeToggle) elements.btnThemeToggle.textContent = "🌙";
  }
}

/**
 * Đổi qua lại giữa giao diện Sáng / Tối
 */
function toggleTheme() {
  const isDark = document.body.classList.toggle("dark-theme");
  if (elements.btnThemeToggle) {
    elements.btnThemeToggle.textContent = isDark ? "☀️" : "🌙";
  }
  localStorage.setItem(THEME_STORAGE_KEY, isDark ? "dark" : "light");
}

/**
 * Chuyển đổi giữa 2 Tab: [Trò chuyện] và [Kho tài liệu]
 */
function switchTab(target) {
  if (target === "chat") {
    if (elements.tabBtnChat) elements.tabBtnChat.classList.add("active");
    if (elements.tabBtnDocs) elements.tabBtnDocs.classList.remove("active");
    if (elements.viewChat) elements.viewChat.style.display = "flex";
    if (elements.viewDocs) elements.viewDocs.style.display = "none";
  } else if (target === "docs") {
    if (elements.tabBtnDocs) elements.tabBtnDocs.classList.add("active");
    if (elements.tabBtnChat) elements.tabBtnChat.classList.remove("active");
    if (elements.viewDocs) elements.viewDocs.style.display = "block";
    if (elements.viewChat) elements.viewChat.style.display = "none";
    fetchDocuments();
  }
}

/**
 * Thu gọn / Mở rộng Sidebar bên trái
 */
function toggleSidebar() {
  if (elements.sidebar) {
    elements.sidebar.classList.toggle("collapsed");
  }
}

/**
 * Đăng ký toàn bộ các bộ lắng nghe sự kiện UI
 */
function setupEventListeners() {
  // 1. Chuyển Tab
  if (elements.tabBtnChat) {
    elements.tabBtnChat.addEventListener("click", () => switchTab("chat"));
  }
  if (elements.tabBtnDocs) {
    elements.tabBtnDocs.addEventListener("click", () => switchTab("docs"));
  }

  // 2. Thu gọn Sidebar & Đổi Theme
  if (elements.btnToggleSidebar) {
    elements.btnToggleSidebar.addEventListener("click", toggleSidebar);
  }
  if (elements.btnThemeToggle) {
    elements.btnThemeToggle.addEventListener("click", toggleTheme);
  }

  // 3. Form gửi tin nhắn
  if (elements.chatForm) {
    elements.chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      handleSendMessage();
    });
  }

  // 4. Phím tắt Enter / Shift+Enter và auto-resize textarea
  if (elements.userInput) {
    elements.userInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        handleSendMessage();
      }
    });

    elements.userInput.addEventListener("input", () => {
      elements.userInput.style.height = "auto";
      elements.userInput.style.height = Math.min(elements.userInput.scrollHeight, 140) + "px";
    });
  }

  // 5. Tạo phiên mới & Xóa tất cả phiên
  if (elements.btnNewChat) {
    elements.btnNewChat.addEventListener("click", () => createNewSession(true));
  }
  if (elements.btnClearSessions) {
    elements.btnClearSessions.addEventListener("click", clearAllSessions);
  }

  // 6. Cờ bật tắt SSE Streaming
  if (elements.chkStreaming) {
    elements.chkStreaming.addEventListener("change", (e) => {
      state.isStreaming = e.target.checked;
    });
  }

  // 7. Tải lên tệp tài liệu
  if (elements.fileInput) {
    elements.fileInput.addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (file) uploadDocument(file);
    });
  }

  // 8. Kéo thả tệp vào dropzone lớn
  if (elements.uploadDropzone) {
    elements.uploadDropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      elements.uploadDropzone.classList.add("dragover");
    });
    elements.uploadDropzone.addEventListener("dragleave", () => {
      elements.uploadDropzone.classList.remove("dragover");
    });
    elements.uploadDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      elements.uploadDropzone.classList.remove("dragover");
      const files = e.dataTransfer.files;
      if (files && files.length > 0) {
        uploadDocument(files[0]);
      }
    });
  }

  // 9. Tái lập chỉ mục (Reindex)
  if (elements.btnReindex) {
    elements.btnReindex.addEventListener("click", reindexDocuments);
  }

  // 10. Tìm kiếm nhanh tài liệu trong Tab 2
  if (elements.docSearchInput) {
    elements.docSearchInput.addEventListener("input", (e) => {
      const q = e.target.value.toLowerCase().trim();
      filterDocuments(q);
    });
  }

  // 10. Metrics Modal
  if (elements.btnViewMetrics) {
    elements.btnViewMetrics.addEventListener("click", openMetricsModal);
  }
  if (elements.btnCloseModal) {
    elements.btnCloseModal.addEventListener("click", () => {
      if (elements.metricsModal) elements.metricsModal.style.display = "none";
    });
  }
  window.addEventListener("click", (e) => {
    if (elements.metricsModal && e.target === elements.metricsModal) {
      elements.metricsModal.style.display = "none";
    }
  });

  // 11. Các nút câu hỏi mẫu
  setupQuickPromptButtons();

  // 12. Điều hướng tương tác trích dẫn nguồn: Click [1], [2] tự động cuộn mượt và highlight khối nguồn (Scoped theo message + Glow)
  document.addEventListener("click", (e) => {
    const badge = e.target.closest(".inline-cite-badge");
    if (!badge) return;
    const rank = badge.getAttribute("data-cite-rank");
    if (!rank) return;
    // Phân lập phạm vi: chỉ tìm kiếm khối nguồn nằm bên trong đúng dòng tin nhắn hiện tại
    const messageRow = badge.closest(".message-row") || badge.closest(".assistant-content");
    const targetSource = messageRow
      ? (messageRow.querySelector(`.source-group-card[data-rank="${rank}"]`) || messageRow.querySelector(`.source-item-block[data-rank="${rank}"]`))
      : (document.getElementById(`source-card-${rank}`) || document.getElementById(`source-item-${rank}`));
    if (targetSource) {
      targetSource.scrollIntoView({ behavior: "smooth", block: "center" });
      targetSource.classList.remove("highlight-pulse");
      targetSource.classList.remove("source-card-glow");
      void targetSource.offsetWidth; // Kích hoạt CSS reflow animation
      targetSource.classList.add("source-card-glow");
      setTimeout(() => {
        targetSource.classList.remove("source-card-glow");
      }, 2000);
    }
  });
}

/**
 * Đăng ký sự kiện click cho các nút câu hỏi mẫu (Quick Prompts)
 */
function setupQuickPromptButtons() {
  document.querySelectorAll(".quick-prompt-btn, .quick-btn").forEach((btn) => {
    btn.onclick = () => {
      const q = btn.getAttribute("data-query");
      if (q && elements.userInput) {
        elements.userInput.value = q;
        handleSendMessage();
      }
    };
  });
}

/**
 * ==============================================================================
 * QUẢN LÝ PHIÊN HỘI THOẠI ĐA LƯỢT TRÊN RAM (SESSION STORAGE MANAGEMENT)
 * ==============================================================================
 */

/**
 * Khởi tạo hệ thống phiên hội thoại từ sessionStorage khi tải trang (F5)
 */
function initSessionManager() {
  try {
    const raw = sessionStorage.getItem(SESSIONS_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && parsed.sessions && Object.keys(parsed.sessions).length > 0) {
        state.sessions = parsed.sessions;
        state.sessionId = (parsed.activeId && state.sessions[parsed.activeId])
          ? parsed.activeId
          : Object.keys(state.sessions)[0];
        renderSessionList();
        renderActiveSessionMessages();
        return;
      }
    }
  } catch (err) {
    console.warn("Lỗi khi đọc sessionStorage:", err);
  }

  createNewSession(false);
}

/**
 * Lưu trạng thái các phiên vào sessionStorage
 */
function saveStoredSessions() {
  try {
    const payload = {
      activeId: state.sessionId,
      sessions: state.sessions
    };
    sessionStorage.setItem(SESSIONS_STORAGE_KEY, JSON.stringify(payload));
  } catch (err) {
    console.warn("Lỗi khi ghi sessionStorage:", err);
  }
}

/**
 * Tạo một phiên hội thoại mới (+ Đoạn chat mới)
 */
function createNewSession(showGreeting = true) {
  const newId = "session-" + Math.random().toString(36).substring(2, 9);
  const now = Date.now();

  state.sessions[newId] = {
    id: newId,
    title: "Cuộc trò chuyện mới",
    createdAt: now,
    updatedAt: now,
    messages: []
  };
  state.sessionId = newId;

  saveStoredSessions();
  renderSessionList();
  renderActiveSessionMessages();

  // Tự động chuyển về Tab chat
  switchTab("chat");

  if (elements.userInput) {
    elements.userInput.focus();
  }
  if (showGreeting) {
    showToast("Đã tạo phiên hội thoại mới", "info");
  }
}

/**
 * Chuyển sang phiên hội thoại khác khi click vào sidebar
 */
function switchSession(sessionId) {
  if (sessionId === state.sessionId) return;
  if (state.isProcessing) {
    showToast("Đang xử lý câu hỏi, vui lòng đợi phản hồi hoàn tất trước khi đổi phiên", "warning");
    return;
  }
  if (!state.sessions[sessionId]) return;

  state.sessionId = sessionId;
  saveStoredSessions();
  renderSessionList();
  renderActiveSessionMessages();
  switchTab("chat");
}

/**
 * Xóa một phiên hội thoại cụ thể (Đồng bộ 2 chiều với Server RAM)
 */
async function deleteSession(sessionId, event) {
  if (event) {
    event.stopPropagation();
  }
  if (state.isProcessing && sessionId === state.sessionId) {
    showToast("Vui lòng đợi câu trả lời hoàn tất trước khi xóa phiên.", "warning");
    return;
  }

  const s = state.sessions[sessionId];
  const title = s ? s.title : "phiên này";

  const confirmed = await showConfirm(
    `Bạn có chắc chắn muốn xóa "${title}" không? Toàn bộ dữ liệu của phiên này trên RAM sẽ bị xóa vĩnh viễn.`,
    "Xác nhận xóa phiên"
  );
  if (!confirmed) return;

  // 1. Đồng bộ giải phóng RAM trên máy chủ
  fetch(`/api/chat/session/${encodeURIComponent(sessionId)}`, { method: "DELETE" }).catch(console.error);

  // 2. Dọn dẹp cục bộ trên client
  delete state.sessions[sessionId];

  const remainingIds = Object.keys(state.sessions);
  if (remainingIds.length === 0) {
    createNewSession(false);
    showToast("Đã xóa phiên hội thoại", "success");
    return;
  }

  // 3. Tự động chuyển active sang phiên gần nhất liền kề
  if (sessionId === state.sessionId) {
    state.sessionId = remainingIds[remainingIds.length - 1];
    renderActiveSessionMessages();
  }

  saveStoredSessions();
  renderSessionList();
  showToast("Đã xóa phiên hội thoại", "success");
}

/**
 * Xóa toàn bộ lịch sử các phiên trên RAM
 */
async function clearAllSessions() {
  if (state.isProcessing) {
    showToast("Vui lòng đợi câu trả lời hoàn tất trước khi xóa phiên.", "warning");
    return;
  }

  const confirmed = await showConfirm(
    "Bạn có chắc chắn muốn xóa toàn bộ lịch sử các cuộc trò chuyện trên RAM không? Tất cả tin nhắn sẽ được giải phóng hoàn toàn.",
    "Xác nhận xóa tất cả"
  );
  if (!confirmed) return;

  fetch("/api/chat/sessions", { method: "DELETE" }).catch(console.error);

  state.sessions = {};
  createNewSession(false);
  showToast("Đã dọn dẹp sạch toàn bộ các phiên hội thoại", "success");
}

/**
 * Render danh sách các phiên trong sidebar
 */
function renderSessionList() {
  const sessionIds = Object.keys(state.sessions);
  if (elements.sessionCount) {
    elements.sessionCount.textContent = sessionIds.length;
  }

  if (sessionIds.length === 0) {
    elements.sessionList.innerHTML = `<div class="empty-state">Chưa có phiên nào</div>`;
    return;
  }

  const sortedSessions = Object.values(state.sessions).sort(
    (a, b) => (b.createdAt || 0) - (a.createdAt || 0)
  );

  elements.sessionList.innerHTML = sortedSessions.map((s) => {
    const isActive = s.id === state.sessionId;
    const titleEscaped = escapeHtml(s.title || "Cuộc trò chuyện mới");
    return `
      <div class="session-item ${isActive ? 'active' : ''}" data-id="${s.id}" onclick="switchSession('${s.id}')">
        <div class="session-main">
          <span class="session-icon">💬</span>
          <span class="session-label" title="${titleEscaped}">${titleEscaped}</span>
        </div>
        <button class="session-del-btn" title="Xóa phiên này" onclick="deleteSession('${s.id}', event)">✕</button>
      </div>
    `;
  }).join("");
}

/**
 * Hiển thị toàn bộ tin nhắn của phiên đang chọn lên màn hình chat
 */
function renderActiveSessionMessages() {
  elements.messagesContainer.innerHTML = "";
  const current = state.sessions[state.sessionId];

  if (!current || !current.messages || current.messages.length === 0) {
    elements.messagesContainer.innerHTML = `
      <div class="welcome-container" id="welcome-banner">
        <div class="welcome-icon-box">🏢</div>
        <h2 class="welcome-heading">Enterprise Assistant</h2>
        <p class="welcome-subtext">Hỏi đáp kiến trúc hệ thống, tài liệu dự án và cẩm nang xử lý lỗi doanh nghiệp.</p>
      </div>
    `;
    return;
  }

  for (const msg of current.messages) {
    if (msg.role === "user") {
      appendUserMessageToDOM(msg.text);
    } else if (msg.role === "assistant") {
      appendAssistantMessageToDOM(msg);
    }
  }
  scrollToBottom();
}

window.switchSession = switchSession;
window.deleteSession = deleteSession;
window.clearAllSessions = clearAllSessions;

/**
 * ==============================================================================
 * CHAT INTERACTION & RENDERING
 * ==============================================================================
 */

/**
 * Xử lý gửi câu hỏi người dùng
 */
async function handleSendMessage() {
  const query = elements.userInput.value.trim();
  if (!query || state.isProcessing) return;

  // 1. Thêm bong bóng tin nhắn của User
  appendUserMessage(query);
  elements.userInput.value = "";
  elements.userInput.style.height = "auto";
  state.isProcessing = true;
  elements.btnSend.disabled = true;

  // 2. Chuẩn bị khung tin nhắn của Assistant có Typing Indicator
  const assistantBubble = createAssistantMessageHolder();

  try {
    if (state.isStreaming) {
      await handleStreamingChat(query, assistantBubble);
    } else {
      await handleNonStreamingChat(query, assistantBubble);
    }
  } catch (err) {
    assistantBubble.textElem.innerHTML = `<span style="color: var(--accent-red)">❌ Lỗi kết nối: ${escapeHtml(err.message)}</span>`;
  } finally {
    state.isProcessing = false;
    elements.btnSend.disabled = false;
    scrollToBottom();
  }
}

/**
 * Render tin nhắn của User lên giao diện và lưu trữ vào session
 */
function appendUserMessage(text) {
  // Xóa banner chào mừng nếu có
  const banner = document.getElementById("welcome-banner");
  if (banner) banner.remove();

  appendUserMessageToDOM(text);

  if (state.sessions[state.sessionId]) {
    const currentSession = state.sessions[state.sessionId];
    currentSession.messages.push({
      role: "user",
      text: text,
      timestamp: Date.now()
    });

    if (currentSession.title === "Cuộc trò chuyện mới") {
      const cleanText = text.replace(/[\n\r]+/g, " ").trim();
      currentSession.title = cleanText.length > 26 ? cleanText.substring(0, 26) + "..." : cleanText;
    }

    currentSession.updatedAt = Date.now();
    saveStoredSessions();
    renderSessionList();
  }
}

/**
 * Vẽ phần tử bong bóng tin nhắn User vào DOM (Tối giản, không avatar rườm rà)
 */
function appendUserMessageToDOM(text) {
  const row = document.createElement("div");
  row.className = "message-row user";
  row.innerHTML = `
    <div class="user-bubble">${escapeHtml(text)}</div>
  `;
  elements.messagesContainer.appendChild(row);
  scrollToBottom();
}

/**
 * Vẽ tin nhắn phản hồi của Assistant từ lịch sử vào DOM
 */
function appendAssistantMessageToDOM(msg) {
  const holder = createAssistantMessageHolder();
  if (msg.traces && msg.traces.length > 0) {
    for (const tr of msg.traces) {
      if (tr.type === "thought") appendThoughtBadge(holder.thoughtContent, holder.thoughtAccordion, tr.data);
      else if (tr.type === "action") appendActionBadge(holder.thoughtContent, holder.thoughtAccordion, tr.data);
      else if (tr.type === "observation") appendObservationBadge(holder.thoughtContent, holder.thoughtAccordion, tr.data);
    }
  }
  renderMarkdown(holder.textElem, msg.text || "");
  if (msg.sources && msg.sources.length > 0) {
    renderSources(holder, msg.sources);
  }
}

/**
 * Tạo khung phản hồi của Assistant với Accordion suy luận và Typing Indicator
 */
function createAssistantMessageHolder() {
  const row = document.createElement("div");
  row.className = "message-row assistant";
  row.innerHTML = `
    <div class="ai-avatar-badge">AI</div>
    <div class="assistant-content">
      <details class="thought-accordion" style="display: none;">
        <summary class="thought-summary">
          <span class="thought-summary-left">
            <span class="thought-icon">⚡</span>
            <span>Quá trình xử lý &amp; tra cứu ▾</span>
          </span>
        </summary>
        <div class="thought-content"></div>
      </details>
      <div class="assistant-bubble markdown-body">
        <div class="typing-bubble">
          <span class="typing-dot"></span>
          <span class="typing-dot"></span>
          <span class="typing-dot"></span>
        </div>
      </div>
      <div class="sources-footer-box" style="display: none;">
        <div class="sources-footer-title">Referenced Sources:</div>
        <div class="sources-grid"></div>
      </div>
    </div>
  `;
  elements.messagesContainer.appendChild(row);
  scrollToBottom();

  return {
    rowElem: row,
    thoughtAccordion: row.querySelector(".thought-accordion"),
    thoughtContent: row.querySelector(".thought-content"),
    textElem: row.querySelector(".assistant-bubble"),
    sourcesContainer: row.querySelector(".sources-footer-box"),
    sourcesGrid: row.querySelector(".sources-grid")
  };
}

/**
 * Chuyển tên tool kỹ thuật thành tiếng Việt thân thiện, không lộ code
 */
function getFriendlyToolName(toolName) {
  const map = {
    "search_by_project": "Tra cứu tài liệu dự án",
    "search_knowledge_base": "Tra cứu tri thức nội bộ",
    "get_document": "Đọc toàn văn tài liệu",
    "list_documents": "Kiểm kê danh mục tài liệu",
    "calculator": "Thực hiện phép tính số học",
    "document_summary": "Tóm tắt cấu trúc tài liệu",
    "search_general_documents": "Tra cứu cẩm nang & quy trình",
    "get_system_architecture": "Tra cứu sơ đồ kiến trúc hệ thống",
    "get_error_solutions": "Tra cứu giải pháp & cẩm nang mã lỗi",
    "get_kpi_metrics": "Tra cứu chỉ số KPI & SLA",
    "python_interpreter": "Thực hiện phép tính số học"
  };
  return map[toolName] || toolName;
}

/**
 * Làm sạch chuỗi suy nghĩ Thought, loại bỏ JSON và mã code thô
 */
function cleanThoughtText(str) {
  if (!str) return "";
  let clean = str.replace(/^Thought:\s*/i, "").trim();
  clean = clean.replace(/\\n/g, " ").replace(/\\"/g, '"');
  clean = clean.replace(/```json[\s\S]*?```/gi, "");
  clean = clean.replace(/```[\s\S]*?```/gi, "");
  clean = clean.replace(/\{"action":[\s\S]*?\}/gi, "");
  return clean.trim();
}

/**
 * Hiển thị dòng Suy luận (Thought Step) trong Accordion
 */
function appendThoughtBadge(container, accordion, thoughtText) {
  const clean = cleanThoughtText(thoughtText);
  if (!clean) return;
  if (accordion) accordion.style.display = "block";
  const line = document.createElement("div");
  line.className = "thought-step-line";
  line.innerHTML = `<span class="thought-step-icon"></span><span>${escapeHtml(clean)}</span>`;
  container.appendChild(line);
}

/**
 * Hiển thị dòng Hành động (Action Step) trong Accordion
 */
function appendActionBadge(container, accordion, actionData) {
  if (accordion) accordion.style.display = "block";
  const toolName = actionData.tool || "Công cụ";
  const isCalc = toolName === "python_interpreter";
  const friendly = getFriendlyToolName(toolName);
  const line = document.createElement("div");
  line.className = `thought-step-line ${isCalc ? 'calc' : 'search'}`;
  line.innerHTML = `<span class="thought-step-icon"></span><span><strong>Kích hoạt:</strong> ${escapeHtml(friendly)}</span>`;
  container.appendChild(line);
}

/**
 * Hiển thị dòng Kết quả Quan sát (Observation Step) tóm tắt, không hiển thị code JSON thô
 */
function appendObservationBadge(container, accordion, obsText) {
  if (accordion) accordion.style.display = "block";
  let summary = "Đã thu thập dữ liệu tra cứu thành công.";
  if (typeof obsText === "string") {
    try {
      const parsed = JSON.parse(obsText);
      if (Array.isArray(parsed)) {
        summary = `Thu thập được ${parsed.length} đoạn trích tài liệu phù hợp.`;
      } else if (parsed && parsed.sources && Array.isArray(parsed.sources)) {
        summary = `Thu thập được ${parsed.sources.length} đoạn trích tài liệu phù hợp.`;
      } else if (parsed && parsed.status === "no_match") {
        summary = "Không tìm thấy thông tin phù hợp trong kho tài liệu.";
      }
    } catch {
      summary = obsText.length > 120 ? obsText.substring(0, 120) + "..." : obsText;
    }
  }
  const line = document.createElement("div");
  line.className = "thought-step-line done";
  line.innerHTML = `<span class="thought-step-icon"></span><span><strong>Kết quả:</strong> ${escapeHtml(summary)}</span>`;
  container.appendChild(line);
}

/**
 * Xử lý Server-Sent Events (SSE) Streaming
 */
async function handleStreamingChat(query, holder) {
  let fullAnswerText = "";
  let hasReceivedFirstToken = false;
  const traces = [];
  let sources = [];

  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message: query,
      session_id: state.sessionId,
      stream: true
    })
  });

  if (!response.ok) {
    throw new Error(`HTTP ${response.status}: ${response.statusText}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let hasReceivedError = false;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n\n");
    buffer = lines.pop();

    for (const line of lines) {
      if (line.startsWith("data: ")) {
        const jsonStr = line.substring(6).trim();
        if (!jsonStr) continue;

        try {
          const payload = JSON.parse(jsonStr);
          const evType = payload.event;
          const data = payload.data;

          if (evType === "thought") {
            traces.push({ type: "thought", data });
            appendThoughtBadge(holder.thoughtContent, holder.thoughtAccordion, data);
          } else if (evType === "action") {
            traces.push({ type: "action", data });
            appendActionBadge(holder.thoughtContent, holder.thoughtAccordion, data);
          } else if (evType === "observation") {
            traces.push({ type: "observation", data });
            appendObservationBadge(holder.thoughtContent, holder.thoughtAccordion, data);
          } else if (evType === "token") {
            if (!hasReceivedFirstToken) {
              holder.textElem.innerHTML = "";
              hasReceivedFirstToken = true;
            }
            fullAnswerText += data;
            renderMarkdown(holder.textElem, fullAnswerText);
          } else if (evType === "sources") {
            sources = data;
            renderSources(holder, data);
          } else if (evType === "done") {
            if (data && data.final_answer) {
              fullAnswerText = data.final_answer;
              renderMarkdown(holder.textElem, fullAnswerText);
            }
          } else if (evType === "error") {
            const errMsg = data || payload.message || "Đã xảy ra lỗi khi xử lý phản hồi.";
            if (!hasReceivedFirstToken) {
              holder.textElem.innerHTML = "";
              hasReceivedFirstToken = true;
            }
            hasReceivedError = true;
            holder.textElem.innerHTML += `<div style="color: var(--accent-red); margin-top: 8px;">⚠️ ${escapeHtml(errMsg)}</div>`;
            fullAnswerText = fullAnswerText || `⚠️ ${errMsg}`;
          }
        } catch (e) {
          console.error("Lỗi parse SSE JSON:", e, line);
        }
      }
    }
    scrollToBottom();
  }

  if (!fullAnswerText && !hasReceivedFirstToken && !hasReceivedError) {
    fullAnswerText = "I can't find any reliable sources.";
    holder.textElem.innerHTML = fullAnswerText;
  }

  // Lưu tin nhắn phản hồi của Assistant vào lịch sử session
  if (state.sessions[state.sessionId]) {
    state.sessions[state.sessionId].messages.push({
      role: "assistant",
      text: fullAnswerText,
      traces: traces,
      sources: sources,
      timestamp: Date.now()
    });
    state.sessions[state.sessionId].updatedAt = Date.now();
    saveStoredSessions();
  }
}

/**
 * Xử lý phản hồi JSON Non-Streaming
 */
async function handleNonStreamingChat(query, holder) {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message: query,
      session_id: state.sessionId,
      stream: false
    })
  });

  if (!response.ok) {
    throw new Error(`HTTP ${response.status}: ${response.statusText}`);
  }

  const data = await response.json();
  renderMarkdown(holder.textElem, data.response);

  // Render Trace logs nếu có
  const traces = [];
  if (data.trace_logs && data.trace_logs.length > 0) {
    for (const step of data.trace_logs) {
      if (step.thought) {
        traces.push({ type: "thought", data: step.thought });
        appendThoughtBadge(holder.thoughtContent, holder.thoughtAccordion, step.thought);
      }
      if (step.action && step.action !== "FINISH") {
        const actData = { tool: step.action, action_input: step.action_input };
        traces.push({ type: "action", data: actData });
        appendActionBadge(holder.thoughtContent, holder.thoughtAccordion, actData);
      }
      if (step.observation) {
        traces.push({ type: "observation", data: step.observation });
        appendObservationBadge(holder.thoughtContent, holder.thoughtAccordion, step.observation);
      }
    }
  }

  // Render Sources Footer
  const sources = data.sources || [];
  if (sources.length > 0) {
    renderSources(holder, sources);
  }

  // Lưu tin nhắn phản hồi của Assistant vào lịch sử session
  if (state.sessions[state.sessionId]) {
    state.sessions[state.sessionId].messages.push({
      role: "assistant",
      text: data.response,
      traces: traces,
      sources: sources,
      timestamp: Date.now()
    });
    state.sessions[state.sessionId].updatedAt = Date.now();
    saveStoredSessions();
  }
}

/**
 * Hiển thị Hệ thống Nguồn Cấp độ Tài liệu (Document-Level Citation UI):
 * - Gom nhóm theo từng tệp (Unique Document), tối đa 3 tệp.
 * - Với mỗi tệp, chỉ giữ lại đúng 1 đoạn trích có điểm match cao nhất.
 * - Nếu là đọc toàn văn (get_document), gắn nhãn 'Toàn văn tài liệu'.
 */
function renderSources(holder, sources) {
  if (!sources || sources.length === 0) {
    if (holder && holder.sourcesContainer) {
      holder.sourcesContainer.style.display = "none";
    }
    return;
  }

  const fileGroups = new Map();
  sources.forEach((s) => {
    const fn = (s.file_name || "Unknown Document").trim();
    if (!fileGroups.has(fn)) {
      if (fileGroups.size >= 3) return; // Cố định tối đa 3 tài liệu duy nhất
      const groupRank = fileGroups.size + 1;
      fileGroups.set(fn, {
        fileName: fn,
        fileType: s.file_type || "",
        project: s.project || "",
        rank: groupRank,
        isFullDocument: Boolean(s.is_full_document),
        topConfidence: Number(s.confidence || s.score || 0),
        topConfidencePct: s.confidence_pct || (s.score ? `${(s.score * 100).toFixed(1)}%` : (s.confidence ? `${(s.confidence * 100).toFixed(1)}%` : "N/A")),
        items: []
      });
    }
    const group = fileGroups.get(fn);
    const scoreVal = Number(s.confidence || s.score || 0);
    if (scoreVal > group.topConfidence) {
      group.topConfidence = scoreVal;
      group.topConfidencePct = s.confidence_pct || `${(scoreVal * 100).toFixed(1)}%`;
    }
    if (s.is_full_document) {
      group.isFullDocument = true;
    }

    let cleanLoc = s.location || (s.page ? `Page ${s.page}` : "");
    if (cleanLoc.startsWith("Section:") || cleanLoc.startsWith("Chunk")) {
      cleanLoc = "";
    }
    group.items.push({
      rank: group.rank,
      location: cleanLoc,
      anchorQuote: s.anchor_quote || '""',
      parentText: s.parent_text || s.content || "",
      confidence: scoreVal,
      confidencePct: s.confidence_pct
    });
  });

  if (fileGroups.size === 0) {
    if (holder && holder.sourcesContainer) {
      holder.sourcesContainer.style.display = "none";
    }
    return;
  }

  holder.sourcesGrid.innerHTML = "";
  // Tự động sắp xếp các thẻ nguồn theo thứ tự % Match từ cao xuống thấp (Lớn đến bé)
  const sortedGroups = Array.from(fileGroups.values()).sort((a, b) => (b.topConfidence || 0) - (a.topConfidence || 0));
  sortedGroups.forEach((group, idx) => {
    group.rank = idx + 1;
    // Chỉ giữ lại duy nhất 1 đoạn trích có điểm match cao nhất của tệp đó
    if (group.items.length > 1) {
      group.items.sort((a, b) => (b.confidence || 0) - (a.confidence || 0));
      group.items = [group.items[0]];
    }

    const item = group.items[0] || {};
    const card = document.createElement("div");
    card.className = "source-card source-group-card";
    card.setAttribute("data-rank", String(group.rank));
    card.id = `source-card-${group.rank}`;

    const itemHtml = `
      <div class="source-item-block" id="source-item-${group.rank}" data-rank="${group.rank}">
        <div class="source-item-line">
          <span class="source-num-pill">[${group.rank}]</span>
          ${item.location ? `<span class="source-loc">${escapeHtml(item.location)}</span>` : ''}
        </div>
        <div class="anchor-quote-box" title="Dùng Ctrl+F trong tệp nguồn để tìm chính xác đoạn này">
           <em>Câu neo Ctrl+F:</em> ${escapeHtml(item.anchorQuote)}
        </div>
        ${item.parentText ? `
        <details class="source-context-details">
          <summary> Xem đoạn văn bản gốc (Parent Context)</summary>
          <div class="parent-context-box">${escapeHtml(item.parentText)}</div>
        </details>` : ''}
      </div>
    `;

    const countPill = group.isFullDocument
      ? `<span class="source-count-pill">Toàn văn</span>`
      : `<span class="source-count-pill">1 đoạn trích</span>`;

    const matchBadge = group.isFullDocument
      ? `<span class="confidence-pill full-doc-pill">Toàn văn tài liệu</span>`
      : `<span class="confidence-pill">${group.topConfidencePct} match</span>`;

    card.innerHTML = `
      <div class="source-top-line">
        <div class="source-title">
          <span class="source-file-icon"></span>
          <span class="source-file-name">${escapeHtml(group.fileName)}</span>
          ${countPill}
        </div>
        ${matchBadge}
      </div>
      <div class="source-items-list">
        ${itemHtml}
      </div>
    `;
    holder.sourcesGrid.appendChild(card);
  });

  holder.sourcesContainer.style.display = "block";
}

/**
 * Render Markdown an toàn kèm chuẩn hóa huy hiệu trích dẫn Inline Citation [1], [2]
 */
function renderMarkdown(element, text) {
  let cleanText = text || "";
  cleanText = cleanText.replace(/[\(\[]+\s*Source\s*(\d+)\b.*?(?:\]|\)){1,4}/gi, "[$1]");
  cleanText = cleanText.replace(/[\(\[]+\s*(\d+)\s*[\)\]]+/g, "[$1]");
  cleanText = cleanText.replace(/\[(\d+)\](?:\s*\[\1\])+/g, "[$1]");

  // Khử trùng lặp tiêu đề "References:" hoặc "Tài liệu tham khảo:" nếu vô tình xuất hiện liên tiếp
  cleanText = cleanText.replace(/(?:(?:\*\*|\#\#\#?|\b)\s*(?:References?|Tài liệu tham khảo)\:?(?:\*\*|\b)\s*){2,}/gi, "**References:**\n");

  if (typeof marked !== "undefined") {
    let parsed = marked.parse(cleanText);
    parsed = parsed.replace(/\[(\d+)\]/g, '<span class="inline-cite-badge" data-cite-rank="$1" title="Nguồn [$1]">[$1]</span>');
    element.innerHTML = parsed;
  } else {
    element.innerText = cleanText;
  }
}

/**
 * ==============================================================================
 * QUẢN LÝ KHO TÀI LIỆU (TAB 2 - DASHBOARD)
 * ==============================================================================
 */

/**
 * Tải danh sách tài liệu và hiển thị dạng bảng trong Tab 2
 */
async function fetchDocuments() {
  try {
    const res = await fetch("/api/documents");
    if (!res.ok) return;
    const data = await res.json();
    state.documents = data.documents || [];

    if (elements.docCount) {
      elements.docCount.innerText = data.total_documents || 0;
    }
    if (elements.totalChunksCount) {
      elements.totalChunksCount.innerText = data.total_chunks || 0;
    }

    if (!elements.documentList) return;
    elements.documentList.innerHTML = "";

    if (!data.documents || data.documents.length === 0) {
      elements.documentList.innerHTML = `
        <tr>
          <td colspan="6" style="text-align: center; padding: 36px 20px; color: var(--text-muted); font-size: 13px;">
            Kho tài liệu hiện đang trống. Hãy kéo thả hoặc tải lên tài liệu (.pdf, .docx, .md, .txt) để bắt đầu.
          </td>
        </tr>
      `;
      return;
    }

    data.documents.forEach((doc) => {
      const ext = (doc.file_type || doc.file_name.split('.').pop() || "txt").toLowerCase();
      let icon = "📄";
      if (ext === "pdf") icon = "📕";
      else if (ext === "docx" || ext === "doc") icon = "📘";
      else if (ext === "md") icon = "📝";

      const tr = document.createElement("tr");
      tr.setAttribute("data-file", doc.file_name);
      tr.innerHTML = `
        <td style="text-align: center; font-size: 16px;">${icon}</td>
        <td style="font-weight: 500; color: var(--text-main);" title="${escapeHtml(doc.file_name)}">
          ${escapeHtml(doc.file_name)}
        </td>
        <td><span class="doc-type-pill doc-type-${ext}">${ext.toUpperCase()}</span></td>
        <td style="color: var(--text-secondary);">${doc.size_human || "N/A"}</td>
        <td><span class="doc-chunks-badge">${doc.chunk_count || 0}</span> chunks</td>
        <td style="text-align: right;">
          <button class="btn-del-tab btn-del-doc" data-file="${escapeHtml(doc.file_name)}" title="Xóa tài liệu khỏi kho">
            🗑️ Xóa
          </button>
        </td>
      `;
      elements.documentList.appendChild(tr);
    });

    // Áp dụng bộ lọc tìm kiếm nếu đang có từ khóa
    if (elements.docSearchInput && elements.docSearchInput.value.trim()) {
      filterDocuments(elements.docSearchInput.value.toLowerCase().trim());
    }

    // Bắt sự kiện xóa tài liệu
    elements.documentList.querySelectorAll(".btn-del-doc").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        const fname = e.currentTarget.getAttribute("data-file");
        const confirmed = await showConfirm(
          `Bạn có chắc chắn muốn xóa vĩnh viễn tệp '${fname}' khỏi kho tài liệu và dọn sạch các vector liên quan?`,
          "Xác nhận xóa tài liệu"
        );
        if (confirmed) {
          await deleteDocument(fname);
        }
      });
    });
  } catch (e) {
    console.error("Lỗi khi tải danh sách tài liệu:", e);
  }
}

/**
 * Lọc danh sách tài liệu theo từ khóa tìm kiếm trong Tab 2
 */
function filterDocuments(keyword) {
  if (!elements.documentList) return;
  const rows = elements.documentList.querySelectorAll("tr[data-file]");
  let matchCount = 0;

  rows.forEach((row) => {
    const fname = (row.getAttribute("data-file") || "").toLowerCase();
    if (!keyword || fname.includes(keyword)) {
      row.style.display = "";
      matchCount++;
    } else {
      row.style.display = "none";
    }
  });

  const emptyRow = elements.documentList.querySelector(".no-search-match");
  if (matchCount === 0 && rows.length > 0) {
    if (!emptyRow) {
      const tr = document.createElement("tr");
      tr.className = "no-search-match";
      tr.innerHTML = `<td colspan="6" style="text-align: center; padding: 24px; color: var(--text-muted); font-size: 13px;">Không tìm thấy tài liệu phù hợp với "${escapeHtml(keyword)}"</td>`;
      elements.documentList.appendChild(tr);
    }
  } else if (emptyRow) {
    emptyRow.remove();
  }
}

/**
 * Tải tài liệu mới lên kèm thanh tiến trình phần trăm (%) thời gian thực
 */
async function uploadDocument(file) {
  const tempId = "upload-temp-" + Date.now();
  const tempRow = document.createElement("tr");
  tempRow.id = tempId;
  tempRow.className = "uploading-row";
  tempRow.innerHTML = `
    <td style="text-align: center; font-size: 16px;">⏳</td>
    <td colspan="5">
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
        <span style="font-weight: 600; color: var(--text-main); font-size: 12.5px;">${escapeHtml(file.name)}</span>
        <span id="${tempId}-pct" style="font-size: 11px; color: var(--accent-red); font-weight: 700;">15%</span>
      </div>
      <div style="width: 100%; height: 4px; background: var(--border-color); border-radius: 2px; overflow: hidden; margin-bottom: 4px;">
        <div id="${tempId}-bar" style="width: 15%; height: 100%; background: var(--accent-red); transition: width 0.3s ease;"></div>
      </div>
      <div id="${tempId}-msg" style="font-size: 11px; color: var(--text-muted); display: flex; align-items: center; gap: 4px;">
        <span class="spinner-small"></span> Đang nạp và phân tích cấu trúc...
      </div>
    </td>
  `;
  elements.documentList.prepend(tempRow);

  showToast(`Bắt đầu nạp '${file.name}'...`, "info");
  if (elements.systemStatusText) {
    elements.systemStatusText.innerText = `Đang nạp ${file.name}...`;
  }

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/api/documents/upload?async_mode=true", {
      method: "POST",
      body: formData
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      if (res.status === 409) {
        showToast(err.detail || `⚠️ Tệp bị từ chối do trùng lặp nội dung hoàn toàn với tài liệu đã có.`, "warning");
      } else {
        showToast(`Lỗi khi nạp tài liệu: ${err.detail || 'Không thể tải lên'}`, "error");
      }
      return;
    }

    const data = await res.json();
    const taskId = data.task_id;

    if (!taskId) {
      showToast(`Đã nạp thành công '${file.name}' (${data.chunks_indexed || 0} chunks)!`, "success");
      await fetchDocuments();
      return;
    }

    let isDone = false;
    let pollCount = 0;
    while (!isDone && pollCount < 120) {
      pollCount++;
      await new Promise(r => setTimeout(r, 400));
      const statusRes = await fetch(`/api/documents/upload-status/${encodeURIComponent(taskId)}`).catch(() => null);
      if (!statusRes || !statusRes.ok) continue;

      const task = await statusRes.json();
      const pctEl = document.getElementById(`${tempId}-pct`);
      const barEl = document.getElementById(`${tempId}-bar`);
      const msgEl = document.getElementById(`${tempId}-msg`);

      if (pctEl) pctEl.innerText = `${task.progress || 0}%`;
      if (barEl) barEl.style.width = `${task.progress || 0}%`;
      if (msgEl) msgEl.innerHTML = `<span class="spinner-small"></span> ${escapeHtml(task.message || 'Đang xử lý...')}`;

      if (task.status === "completed") {
        isDone = true;
        if (pctEl) pctEl.innerText = "100%";
        if (barEl) barEl.style.width = "100%";
        showToast(task.message || `Đã nạp thành công '${file.name}'!`, "success");
        await fetchDocuments();
        break;
      } else if (task.status === "error") {
        isDone = true;
        showToast(task.message || "Lỗi khi lập chỉ mục tài liệu", "error");
        break;
      }
    }
  } catch (e) {
    showToast(`Lỗi tải lên: ${e.message}`, "error");
  } finally {
    const existingTemp = document.getElementById(tempId);
    if (existingTemp) existingTemp.remove();
    fetchHealthStatus();
    if (elements.fileInput) elements.fileInput.value = "";
  }
}

/**
 * Xóa một tài liệu khỏi kho (hỗ trợ Optimistic UI Update)
 */
async function deleteDocument(fileName) {
  const targetBtn = Array.from(document.querySelectorAll(".btn-del-doc")).find(b => b.getAttribute("data-file") === fileName);
  const targetRow = targetBtn ? targetBtn.closest("tr") : null;
  if (targetRow) {
    targetRow.style.opacity = "0.3";
    targetRow.style.pointerEvents = "none";
  }

  try {
    const res = await fetch(`/api/documents/${encodeURIComponent(fileName)}`, {
      method: "DELETE"
    });
    if (res.ok) {
      if (targetRow) targetRow.remove();
      await fetchDocuments();
      showToast(`Đã xóa vĩnh viễn tệp '${fileName}' và làm sạch chỉ mục.`, "success");
    } else {
      if (targetRow) {
        targetRow.style.opacity = "1";
        targetRow.style.pointerEvents = "auto";
      }
      const err = await res.json().catch(() => ({}));
      showToast(`Không thể xóa tài liệu: ${err.detail || 'Lỗi server'}`, "error");
    }
  } catch (e) {
    if (targetRow) {
      targetRow.style.opacity = "1";
      targetRow.style.pointerEvents = "auto";
    }
    showToast(`Lỗi khi xóa: ${e.message}`, "error");
  }
}

/**
 * Tái lập chỉ mục toàn bộ tài liệu (Reindex)
 */
async function reindexDocuments() {
  const confirmed = await showConfirm(
    "Bạn có chắc chắn muốn quét và tái lập chỉ mục toàn bộ kho tài liệu vào ChromaDB không?",
    "Xác nhận tái lập chỉ mục"
  );
  if (!confirmed) return;

  try {
    if (elements.systemStatusText) elements.systemStatusText.innerText = "Đang tái lập chỉ mục...";
    showToast("Đang tái lập chỉ mục toàn bộ kho tài liệu...", "info");
    const res = await fetch("/api/documents/reindex", { method: "POST" });
    if (res.ok) {
      const data = await res.json();
      showToast(data.message, "success");
      await fetchDocuments();
    } else {
      const err = await res.json().catch(() => ({}));
      showToast(`Lỗi tái nạp: ${err.detail || 'Lỗi máy chủ'}`, "error");
    }
  } catch (e) {
    showToast(`Lỗi: ${e.message}`, "error");
  } finally {
    fetchHealthStatus();
  }
}

/**
 * ==============================================================================
 * SYSTEM HEALTH & METRICS
 * ==============================================================================
 */

/**
 * Trạng thái sức khỏe hệ thống (Health Check)
 */
async function fetchHealthStatus() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error("API degraded");
    const h = await res.json();

    if (h.status === "healthy") {
      if (elements.statusDot) elements.statusDot.className = "status-dot online";
      if (elements.systemStatusText) {
        elements.systemStatusText.innerText = "Ollama Sẵn sàng";
      }
    } else {
      if (elements.statusDot) elements.statusDot.className = "status-dot";
      if (elements.systemStatusText) elements.systemStatusText.innerText = "Đang kết nối LLM...";
    }
  } catch (e) {
    if (elements.statusDot) elements.statusDot.className = "status-dot";
    if (elements.systemStatusText) elements.systemStatusText.innerText = "Mất kết nối máy chủ";
  }
}

/**
 * Hiển thị Dashboard Chỉ số Giám sát (Metrics Modal - Dạng bảng 2 cột kẻ sọc thanh lịch)
 */
async function openMetricsModal() {
  if (!elements.metricsModal) return;
  elements.metricsModal.style.display = "flex";
  elements.metricsContent.innerHTML = "<p>Đang tải dữ liệu đo lường...</p>";

  try {
    const res = await fetch("/api/metrics");
    const m = await res.json();

    let toolsHtml = "";
    if (m.tool_usage_counts && Object.keys(m.tool_usage_counts).length > 0) {
      toolsHtml = Object.entries(m.tool_usage_counts).map(([t, count]) => `
        <div class="tool-usage-row">
          <span class="tool-usage-name">⚡ ${escapeHtml(getFriendlyToolName(t))}</span>
          <span class="tool-usage-count">${count} lượt</span>
        </div>
      `).join("");
    } else {
      toolsHtml = "<p style='color: var(--text-muted); font-size: 12px; padding: 6px 0;'>Chưa có lượt gọi công cụ nào.</p>";
    }

    elements.metricsContent.innerHTML = `
      <div class="metrics-table-wrapper">
        <table class="metrics-table">
          <tbody>
            <tr>
              <td class="metric-col-label"><span></span> <span>Độ trễ Trung vị (P50)</span></td>
              <td class="metric-col-val">${m.latency_metrics.p50_ms} ms</td>
            </tr>
            <tr>
              <td class="metric-col-label"><span></span> <span>Độ trễ Phân vị (P95)</span></td>
              <td class="metric-col-val">${m.latency_metrics.p95_ms} ms</td>
            </tr>
            <tr>
              <td class="metric-col-label"><span></span> <span>Time-To-First-Token (TTFT)</span></td>
              <td class="metric-col-val">${m.streaming_metrics.avg_ttft_ms} ms</td>
            </tr>
            <tr>
              <td class="metric-col-label"><span></span> <span>Tỷ lệ Thành công</span></td>
              <td class="metric-col-val">${m.success_rate_pct}%</td>
            </tr>
            <tr>
              <td class="metric-col-label"><span></span> <span>Tổng số Yêu cầu</span></td>
              <td class="metric-col-val">${m.total_requests}</td>
            </tr>
            <tr>
              <td class="metric-col-label"><span></span> <span>Thời gian Hoạt động (Uptime)</span></td>
              <td class="metric-col-val">${m.uptime_human}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="metrics-tools-section">
        <div class="metrics-tools-title">Tần suất sử dụng Bộ 6 Tools:</div>
        ${toolsHtml}
      </div>
    `;
  } catch (e) {
    elements.metricsContent.innerHTML = `<p style="color: var(--accent-red)">Lỗi: ${escapeHtml(e.message)}</p>`;
  }
}

/**
 * ==============================================================================
 * UTILITIES: CONFIRM MODAL, TOAST, SCROLL & ESCAPE
 * ==============================================================================
 */

/**
 * Hộp thoại xác nhận an toàn thay cho window.confirm, tuyệt đối không in code thô
 */
function showConfirm(message, title = "Xác nhận thao tác") {
  let modalTitle = typeof title === "string" ? title : "Xác nhận thao tác";
  let modalMessage = typeof message === "string" ? message : "Bạn có chắc chắn muốn thực hiện thao tác này?";

  return new Promise((resolve) => {
    const modal = document.getElementById("confirm-modal");
    const titleEl = document.getElementById("confirm-modal-title");
    const msgEl = document.getElementById("confirm-modal-message");
    const btnOk = document.getElementById("btn-ok-confirm");
    const btnCancel = document.getElementById("btn-cancel-confirm");
    const btnClose = document.getElementById("btn-close-confirm");

    if (!modal) {
      resolve(confirm(modalMessage));
      return;
    }

    titleEl.textContent = modalTitle;
    msgEl.textContent = modalMessage;
    modal.style.display = "flex";

    const cleanup = () => {
      modal.style.display = "none";
      btnOk.onclick = null;
      btnCancel.onclick = null;
      btnClose.onclick = null;
    };

    btnOk.onclick = () => {
      cleanup();
      resolve(true);
    };

    btnCancel.onclick = () => {
      cleanup();
      resolve(false);
    };

    btnClose.onclick = () => {
      cleanup();
      resolve(false);
    };
  });
}

/**
 * Hiển thị thông báo Toast góc màn hình tự tắt
 */
function showToast(message, type = "success") {
  const container = document.getElementById("toast-container") || document.body;
  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;
  const icon = type === "success" ? "✅" : (type === "error" ? "❌" : (type === "warning" ? "⚠️" : "ℹ️"));
  toast.innerHTML = `<span>${icon}</span><span>${escapeHtml(message)}</span>`;
  container.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transform = "translateX(50px)";
    setTimeout(() => toast.remove(), 300);
  }, 3500);
}

function scrollToBottom() {
  if (elements.messagesContainer) {
    elements.messagesContainer.scrollTop = elements.messagesContainer.scrollHeight;
  }
}

function escapeHtml(str) {
  if (!str) return "";
  return str.replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}
