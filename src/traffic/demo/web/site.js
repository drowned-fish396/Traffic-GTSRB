const pages = {"/":"模型演示", "/dataset":"数据集", "/experiments":"网络结构与超参数实验",
  "/training":"模型训练", "/comparison":"结果对比"};
const colors = {SimpleCNN:"#2563eb", ResNet18:"#0f9d87", "VGG11-BN":"#f59e0b"};
const title = pages[location.pathname];
document.title = `${title} · GTSRB 交通标志识别`;
document.body.insertAdjacentHTML("afterbegin", `<header><div class="container">
  <b><svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">
    <path d="M14 5Q17 0 20 5L32 26Q34 31 29 31H5Q0 31 2 26Z" fill="#2563eb"/>
    <path d="M15 11h4l1 10h-6zM14 24h6v3h-6z" fill="white"/></svg>交通标志识别</b>
  <nav>${Object.entries(pages).map(([url, text]) => `<a href="${url}" ${text === title ? 'aria-current="page"' : ''}>${text}</a>`).join("")}</nav>
  </div></header>`);

const number = n => n.toLocaleString("zh-CN");
const sum = values => values.reduce((a, b) => a + b, 0);
async function loadClassCatalog(counts) {
  const message = document.querySelector("#class-catalog-status");
  try {
    const classes = await (await fetch("/api/classes")).json();
    const grid = document.querySelector("#class-grid");
    grid.innerHTML = classes.map(({ id, zh, en, image }) => `<li>
      <img src="${image}" width="88" height="80" alt="">
      <small>类别 ${id}</small><strong>${zh}</strong>
      <small>${counts ? `共 ${number(sum(counts[id]))} 张` : en}</small></li>`).join("");
    grid.hidden = false;
    message.hidden = true;
    return classes;
  } catch {
    message.textContent = "无法读取类别图鉴，请检查本地服务。";
  }
}
