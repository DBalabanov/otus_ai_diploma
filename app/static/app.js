const ASK_URL = "/ask";
const SOURCES_TITLE = "Источники:";
const MAX_INPUT_HEIGHT = 144;
const ERROR_TEXT =
  "Не удалось получить ответ. Проверьте подключение и попробуйте снова.";

const chat = document.querySelector("#chat");
const feed = document.querySelector("#feed");
const empty = document.querySelector("#empty");
const form = document.querySelector("#composer");
const input = document.querySelector("#question");
const sendButton = document.querySelector("#send");
const clearButton = document.querySelector("#clear");

let pending = false;
let attempt = 0;
let controller = null;
let composing = false;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function scrollToEnd() {
  chat.scrollTop = chat.scrollHeight;
}

function syncEmpty() {
  empty.hidden = feed.childElementCount > 0;
}

function autoGrow() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, MAX_INPUT_HEIGHT)}px`;
}

function questionNode(text) {
  const node = element("div", "msg msg--question");
  node.append(element("p", "bubble", text));
  return node;
}

function splitSources(text) {
  const separator = /\r?\n\r?\n/g;
  let body = "";
  let block = "";
  let match = separator.exec(text);

  while (match !== null) {
    body = text.slice(0, match.index);
    block = text.slice(match.index + match[0].length);
    match = separator.exec(text);
  }

  if (!body.trim()) return { body: text, sources: [] };

  const lines = block.replace(/(\r?\n)+$/, "").split(/\r?\n/);
  const paths = lines.slice(1).map((line) => line.trim());
  const valid =
    lines[0].trim() === SOURCES_TITLE &&
    paths.length > 0 &&
    paths.every((path) => path !== "");

  if (!valid) return { body: text, sources: [] };
  return { body, sources: paths };
}

function answerNode(text) {
  const node = element("div", "msg msg--answer");
  const { body, sources } = splitSources(text);

  if (body) node.append(element("p", "answer", body));
  if (sources.length === 0) return node;

  const box = element("div", "sources");
  box.append(element("p", "sources__title", SOURCES_TITLE));
  const list = element("ul", "sources__list");
  for (const path of sources) list.append(element("li", "sources__item", path));
  box.append(list);
  node.append(box);
  return node;
}

function errorNode(text) {
  const node = element("div", "msg msg--answer");
  node.append(element("p", "error", text));
  return node;
}

function pendingNode() {
  const node = element("div", "msg msg--answer");
  const box = element("div", "pending");
  for (let index = 0; index < 3; index += 1) {
    box.append(element("span", "pending__dot"));
  }
  box.append(element("span", "sr-only", "Ожидаем ответ"));
  node.append(box);
  return node;
}

function append(node) {
  feed.append(node);
  syncEmpty();
  scrollToEnd();
}

function setPending(value) {
  pending = value;
  input.readOnly = value;
  sendButton.disabled = value;
  feed.setAttribute("aria-busy", String(value));
}

async function askQuestion(text) {
  const response = await fetch(ASK_URL, {
    method: "POST",
    headers: { "Content-Type": "text/plain; charset=utf-8" },
    body: text,
    cache: "no-store",
    signal: controller.signal,
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const answer = (await response.text()).trim();
  if (!answer) throw new Error("empty response");
  return answer;
}

async function sendQuestion() {
  if (pending) return;
  const text = input.value;
  if (!text.trim()) return;

  const current = attempt + 1;
  attempt = current;
  controller = new AbortController();
  setPending(true);

  const question = questionNode(text);
  append(question);
  input.value = "";
  autoGrow();
  const waiter = pendingNode();
  append(waiter);

  let answer = null;
  try {
    answer = await askQuestion(text);
  } catch {
    answer = null;
  }

  if (current !== attempt) return;

  controller = null;
  waiter.remove();
  if (answer === null) {
    input.value = text;
    autoGrow();
    append(errorNode(ERROR_TEXT));
  } else {
    append(answerNode(answer));
  }
  setPending(false);
  input.focus();
}

function clearChat() {
  attempt += 1;
  if (controller) {
    controller.abort();
    controller = null;
  }
  feed.replaceChildren();
  syncEmpty();
  setPending(false);
  input.focus();
}

input.addEventListener("compositionstart", () => {
  composing = true;
});

input.addEventListener("compositionend", () => {
  composing = false;
});

input.addEventListener("input", autoGrow);

input.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey) return;
  if (event.isComposing || composing) return;
  event.preventDefault();
  void sendQuestion();
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  void sendQuestion();
});

clearButton.addEventListener("click", clearChat);

autoGrow();
syncEmpty();
