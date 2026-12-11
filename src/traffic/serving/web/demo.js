const form = document.querySelector("#image-form");
const imageInput = document.querySelector("#image-input");
const preview = document.querySelector("#preview");
const previewEmpty = document.querySelector("#preview-empty");
const uploadError = document.querySelector("#upload-error");
const button = document.querySelector("#predict-button");
const status = document.querySelector("#prediction-status");
const table = document.querySelector("#result-table");
const results = document.querySelector("#results");
const rowTemplate = document.querySelector("#result-row");
const models = document.querySelector("#models");
let previewUrl;

function setStatus(message, tone = "neutral") {
  status.textContent = message;
  status.dataset.tone = tone;
  status.hidden = !message;
}

function percent(score) {
  return `${(score * 100).toFixed(1)}%`;
}

function showUploadError(message) {
  uploadError.textContent = message;
  uploadError.hidden = false;
}

async function previewImage() {
  table.hidden = true;
  results.replaceChildren();
  setStatus("等待识别");
  button.disabled = true;
  uploadError.hidden = true;
  preview.hidden = true;
  previewEmpty.hidden = false;
  preview.removeAttribute("src");
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;

  const file = imageInput.files[0];
  if (!file) return;
  if (file.size > 10 * 1024 * 1024) {
    showUploadError("图片大小不能超过 10 MB。");
    return;
  }

  const url = URL.createObjectURL(file);
  previewUrl = url;
  preview.src = url;
  try {
    await preview.decode();
  } catch {
    if (previewUrl === url) showUploadError("无法预览这张图片，请选择有效的 JPG、PNG 或 WebP 文件。");
    return;
  }
  if (previewUrl !== url) return;
  previewEmpty.hidden = true;
  preview.hidden = false;
  button.disabled = false;
}

imageInput.addEventListener("change", previewImage);

document.addEventListener("paste", (event) => {
  if (imageInput.disabled) return;
  const file = Array.from(event.clipboardData?.files ?? []).find((item) => item.type.startsWith("image/"));
  if (!file) return;

  event.preventDefault();
  const selection = new DataTransfer();
  selection.items.add(file);
  imageInput.files = selection.files;
  previewImage();
});

function renderResults(data) {
  const rows = data.map(({ name, predictions }) => {
    const [first, ...candidates] = predictions;
    const row = rowTemplate.content.cloneNode(true);
    const summary = row.querySelector("summary");
    summary.setAttribute("aria-label", `${name} 的第 2、3 名候选类别`);
    row.querySelector(".model-name").textContent = name;
    row.querySelector(".class-name").textContent = first.zh;
    row.querySelector(".class-caption").textContent = `${first.en} · 类别 ${first.classId}`;
    row.querySelector(".score").textContent = percent(first.score);
    row.querySelector(".score-fill").style.width = `${first.score * 100}%`;
    const list = row.querySelector("ol");
    for (const candidate of candidates) {
      const item = document.createElement("li");
      item.textContent = `${candidate.zh}（${candidate.en} · 类别 ${candidate.classId}） · ${percent(candidate.score)}`;
      list.append(item);
    }
    return row;
  });
  results.replaceChildren(...rows);
  table.hidden = false;
  setStatus("");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (button.disabled) return;
  button.disabled = true;
  imageInput.disabled = true;
  table.hidden = true;
  button.textContent = "识别中…";
  setStatus("正在运行三个模型…");
  try {
    const response = await fetch("/api/predict", { method: "POST", body: imageInput.files[0] });
    const data = await response.json();
    if (!response.ok) {
      setStatus(data.error, "error");
      return;
    }
    renderResults(data);
  } catch {
    setStatus("识别失败，请检查本地服务后重试。", "error");
  } finally {
    imageInput.disabled = false;
    button.disabled = false;
    button.textContent = "开始识别";
  }
});

async function loadModels() {
  try {
    const response = await fetch("/api/models");
    if (!response.ok) throw new Error();
    const data = await response.json();
    const list = document.createElement("dl");
    for (const model of data) {
      const name = document.createElement("dt");
      name.textContent = `${model.name} · ${model.experiment}`;
      const config = document.createElement("dd");
      config.textContent = `参数量 ${model.params.toLocaleString("zh-CN")} · ${model.optimizer} · 学习率 ${model.learningRate}`;
      list.append(name, config);
    }
    models.replaceChildren(list);
  } catch {
    models.textContent = "模型信息读取失败，请检查本地服务。";
  }
}

async function loadClassCatalog() {
  const grid = document.querySelector("#class-grid");
  const message = document.querySelector("#class-catalog-status");
  const template = document.querySelector("#class-card");
  try {
    const response = await fetch("/api/classes");
    if (!response.ok) throw new Error();
    const classes = await response.json();
    const cards = classes.map(({ id, zh, en, image }) => {
      const card = template.content.cloneNode(true);
      card.querySelector("img").src = image;
      card.querySelector(".class-id").textContent = `类别 ${id}`;
      card.querySelector("strong").textContent = zh;
      card.querySelector(".class-en").textContent = en;
      return card;
    });
    grid.replaceChildren(...cards);
    grid.hidden = false;
    message.hidden = true;
  } catch {
    message.textContent = "无法读取类别图鉴，请检查本地服务。";
  }
}

loadModels();
loadClassCatalog();
