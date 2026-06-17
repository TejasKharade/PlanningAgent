const API_BASE = "http://127.0.0.1:8000";

const topicEl = document.getElementById("topic");
const generateBtn = document.getElementById("generateBtn");
const clearBtn = document.getElementById("clearBtn");
const copyBtn = document.getElementById("copyBtn");
const blogEl = document.getElementById("blog");
const emptyStateEl = document.getElementById("emptyState");
const loadingEl = document.getElementById("loading");
const errorBox = document.getElementById("errorBox");
const outputMeta = document.getElementById("outputMeta");
const wordCountEl = document.getElementById("wordCount");
const apiStatus = document.getElementById("apiStatus");

const sampleButtons = document.querySelectorAll("[data-sample]");

let lastBlog = "";

function escapeHtml(text) {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function markdownToHtml(md) {
  if (!md) return "";

  let html = escapeHtml(md);

  // code fences
  html = html.replace(/```([a-zA-Z0-9]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    return `<pre><code class="language-${lang || "text"}">${code}</code></pre>`;
  });

  // headings
  html = html.replace(/^### (.*)$/gm, "<h3>$1</h3>");
  html = html.replace(/^## (.*)$/gm, "<h2>$1</h2>");
  html = html.replace(/^# (.*)$/gm, "<h1>$1</h1>");

  // blockquotes
  html = html.replace(/^> (.*)$/gm, "<blockquote>$1</blockquote>");

  // bold/italic/code
  html = html.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/(?<!`)\*(.*?)\*(?!`)/g, "<em>$1</em>");
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");

  // lists
  html = html.replace(/(?:^|\n)(- .+(?:\n- .+)*)/g, (match) => {
    const items = match
      .trim()
      .split("\n")
      .map((line) => line.replace(/^[-•]\s+/, ""))
      .map((item) => `<li>${item}</li>`)
      .join("");
    return `<ul>${items}</ul>`;
  });

  // paragraphs
  const lines = html.split(/\n{2,}/).map((block) => block.trim()).filter(Boolean);
  const withParagraphs = lines
    .map((block) => {
      if (
        block.startsWith("<h1>") ||
        block.startsWith("<h2>") ||
        block.startsWith("<h3>") ||
        block.startsWith("<pre>") ||
        block.startsWith("<blockquote>") ||
        block.startsWith("<ul>")
      ) {
        return block;
      }
      return `<p>${block.replace(/\n/g, "<br>")}</p>`;
    })
    .join("");

  return withParagraphs;
}

function setLoading(isLoading) {
  loadingEl.classList.toggle("hidden", !isLoading);
  generateBtn.disabled = isLoading;
  copyBtn.disabled = isLoading || !lastBlog;
}

function showError(message) {
  if (!message) {
    errorBox.classList.add("hidden");
    errorBox.textContent = "";
    return;
  }
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function updateWordCount(blog) {
  const count = blog.trim() ? blog.trim().split(/\s+/).length : 0;
  wordCountEl.textContent = `${count} words`;
}

async function checkApi() {
  try {
    const response = await fetch(`${API_BASE}/docs`, { method: "GET" });
    apiStatus.textContent = response.ok ? "API: online" : "API: offline";
  } catch {
    apiStatus.textContent = "API: offline";
  }
}

async function generateBlog() {
  const topic = topicEl.value.trim();

  if (!topic) {
    showError("Please enter a topic.");
    return;
  }

  showError("");
  setLoading(true);
  outputMeta.textContent = "Generating...";

  try {
    const response = await fetch(`${API_BASE}/generate-blog`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ topic }),
    });

    if (!response.ok) {
      const text = await response.text();
      throw new Error(text || `Request failed with status ${response.status}`);
    }

    const data = await response.json();
    lastBlog = data.blog || "";
    updateWordCount(lastBlog);

    blogEl.innerHTML = markdownToHtml(lastBlog);
    blogEl.classList.remove("hidden");
    emptyStateEl.classList.add("hidden");

    outputMeta.textContent = data.topic ? `Generated for: ${data.topic}` : "Generated successfully";
    copyBtn.disabled = !lastBlog;
  } catch (err) {
    showError(err?.message || "Something went wrong.");
    outputMeta.textContent = "Generation failed";
  } finally {
    setLoading(false);
  }
}

async function copyBlog() {
  if (!lastBlog) return;
  await navigator.clipboard.writeText(lastBlog);
  copyBtn.textContent = "Copied!";
  setTimeout(() => (copyBtn.textContent = "Copy markdown"), 1400);
}

generateBtn.addEventListener("click", generateBlog);
clearBtn.addEventListener("click", () => {
  topicEl.value = "";
  blogEl.innerHTML = "";
  blogEl.classList.add("hidden");
  emptyStateEl.classList.remove("hidden");
  lastBlog = "";
  wordCountEl.textContent = "0 words";
  outputMeta.textContent = "Waiting for your first request";
  copyBtn.disabled = true;
  copyBtn.textContent = "Copy markdown";
  showError("");
});

copyBtn.addEventListener("click", copyBlog);

sampleButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    topicEl.value = btn.dataset.sample;
    topicEl.focus();
  });
});

checkApi();
