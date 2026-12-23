const main = document.querySelector("main");
const brand = name => `<b class="model-name" style="--model:${colors[name]}">${name}</b>`;
const optimizer = key => ({adam:"Adam", adamw:"AdamW", sgd:"SGD"})[key];
function table(headers, rows) {
  return `<div class="scroll"><table><thead><tr>${headers.map(h => `<th scope="col">${h}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(row => `<tr>${row.map(cell => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}

function tabs(selector, labels, onChange) {
  const bar = document.querySelector(selector);
  labels.forEach((label, i) => {
    const button = document.createElement("button");
    button.textContent = label;
    button.setAttribute("aria-pressed", String(!i));
    button.onclick = () => {
      for (const b of bar.children) b.setAttribute("aria-pressed", String(b === button));
      onChange(i);
    };
    bar.append(button);
  });
}

function sections(parts) {
  main.innerHTML = `<h1>${title}</h1><nav class="subnav">` +
    parts.map(([id, name]) => `<a href="#${id}">${name}</a>`).join("") + "</nav>" +
    parts.map(([id, name, html]) => `<section id="${id}"><h2>${name}</h2>${html}</section>`).join("");
  const links = [...main.querySelectorAll("nav a")];
  const targets = links.map(link => document.querySelector(link.hash));
  function highlight() {
    const bottom = scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
    const anchor = links.findIndex(link => link.hash === location.hash);
    let current = 0;
    targets.forEach((section,i) => {if (bottom || section.getBoundingClientRect().top <= 165) current = i;});
    if (bottom && anchor >= 0 && targets[anchor].getBoundingClientRect().top >= 114) current = anchor;
    links.forEach((a,i) => a.classList.toggle("active", i === current));
  }
  window.addEventListener("scroll", highlight, {passive:true});
  window.addEventListener("hashchange", highlight);
  targets.find(el => `#${el.id}` === location.hash)?.scrollIntoView();
  highlight();
}

async function dataset({counts, protocol}) {
  const {n_train:train, n_val:val, n_test:test, seed} = protocol.split;
  const total = train+val+test;
  const labels = ["训练集", "验证集", "测试集"];
  const scale = [total, counts.length, train, val, test].map((n,i) =>
    `<div>${["样本总数", "类别总数", ...labels][i]}<strong>${number(n)}</strong></div>`).join("");
  const node = (x,y,label,n) => `<rect x="${x-132}" y="${y}" width="264" height="74" rx="4" fill="white" stroke="#8291a4"/>
    ${text(x,y+28,label)}${text(x,y+55,number(n)+" 张")}`;
  const tree = svg(1120, 328, `<path d="M560 78V100 M390 128V100H900V128 M390 190V222 M200 246V222H580V246 M900 190V246"
    fill="none" stroke="#45546a" stroke-width="2"/>` + node(560,2,"GTSRB",total) +
    node(390,122,"官方训练集",train+val)+node(900,122,"官方测试集",test) +
    [train,val,test].map((n,i) => node([200,580,900][i],246,`${labels[i]} · ${(100*n/total).toFixed(1)}%`,n)).join(""), "官方划分与项目划分");
  sections([
    ["split", "GTSRB 数据集划分", `<div class="stats">${scale}</div><div class="tree">${tree}</div>
      <p>项目在官方训练集内按类别和轨迹分组，以随机种子 ${seed} 按约 8 : 2 划分训练集与验证集。同一交通标志的连续帧不跨集合，官方测试集保持独立。</p>`],
    ["samples", "各类别样本量分布", `<div class="keys">${labels.map((label,i) => `<span style="--model:${Object.values(colors)[i]}">${label}</span>`).join("")}</div><div id="distribution"></div>`],
    ["catalog", "43 类交通标志图鉴", '<p id="class-catalog-status">正在读取图鉴…</p><ul id="class-grid" class="class-grid"></ul>']
  ]);
  const classes = await loadClassCatalog(counts);
  if (classes) distribution(counts, classes);
}

// Both the drawing and table use spatial dimensions first (H × W × C).
function networkLayers(name) {
  const layers = [{stage:"输入", size:"32×32×3", op:"RGB", detail:"交通标志图像"}];
  const conv = (stage, side, channels) => layers.push({
    stage, side, channels, op:`Conv · ${channels} 个滤波器`, detail:"3×3 · s=1 · p=1 · BN + ReLU"
  });
  let side = 32;
  if (name === "ResNet18") {
    conv("conv1", side, 64);
    [64,128,256,512].forEach((channels, i) => {
      for (let block = 1; block <= 2; block++) {
        const stride = i && block === 1 ? 2 : 1;
        side /= stride;
        layers.push({stage:`conv${i+2}_${block}`, side, channels, stride,
          op:`BasicBlock · 两层各 ${channels} 个滤波器`, detail:`3×3 · s=${stride} / 1 · p=1`});
      }
    });
    layers.push({stage:"avgpool", side:1, channels:512, op:"全局平均池化", detail:"4×4 → 1×1"});
  } else {
    const blocks = name === "SimpleCNN" ? [32,64,128] : [64,128,256,512,512];
    blocks.forEach((channels,i) => {
      conv(`conv${i+1}_1`, side, channels);
      if (i >= 2 && name === "VGG11-BN") conv(`conv${i+1}_2`, side, channels);
      side /= 2;
      layers.push({stage:`pool${i+1}`, side, channels, op:"MaxPool", detail:"2×2 · s=2 · p=0"});
    });
  }
  const last = layers.at(-1);
  const features = last.side ** 2 * last.channels;
  layers.push({stage:"flatten", size:features, op:"Flatten", detail:"展平特征图"});
  if (name !== "ResNet18") {
    layers.push({stage:"fc1", size:256, op:`FC · ${features} → 256`, detail:"ReLU · Dropout 0.5"});
  }
  layers.push({stage:"输出", size:43, op:`FC · ${layers.at(-1).size} → 43`, detail:"43 类 logits"});
  for (const layer of layers) {
    if (layer.side) layer.size = `${layer.side}×${layer.side}×${layer.channels}`;
  }
  return layers;
}

function featureShape(layer, color) {
  if (layer.stage === "输入") return '<image href="/images/resize.png" x="-24" y="-24" width="48" height="48"/>';
  if (!layer.side) {
    return `<rect x="-48" y="-11" width="96" height="22" rx="8" fill="white" stroke="${color}" stroke-width="2"/>
      ${sequence(7, i => `<circle cx="${(i-3)*12}" cy="0" r="${i === 3 ? 2 : 4}" fill="${color}"/>`)}`;
  }
  // Log-scaled feature maps: face size encodes resolution, depth encodes channels.
  const r = 5 + 2.6*Math.log2(layer.side);
  const d = 8 + 5*Math.log2(layer.channels/32);
  return `<g transform="translate(${-r-d/2},${-r+4})" stroke="white" fill="${color}">
    <path d="M0 0l${d} -8h${2*r}l${-d} 8Z" fill-opacity=".55"/>
    <path d="M${2*r} 0l${d} -8v${2*r}l${-d} 8Z"/>
    <rect width="${2*r}" height="${2*r}" fill-opacity=".83"/></g>`;
}

// A convolution stage and its pooling layer share a color across all three networks.
function stageColor(stage) {
  const index = stage.match(/^(?:conv|pool)(\d)/)?.[1];
  if (index) return ["#245fbe", "#0b806d", "#8051b0", "#b14d1a", "#007896"][index-1];
  return {输入:"#475569", avgpool:"#007896", flatten:"#586781", fc1:"#a33f73", 输出:"#b44b12"}[stage];
}

function resnetDiagram(layers) {
  // Expand each BasicBlock into two convolutions, with a shortcut between junctions.
  let y = 16;
  const drawing = layers.map(layer => {
    const color = stageColor(layer.stage);
    const start = y;
    const projection = layer.stride === 2;
    const labels = layer.stride ? [
      `3×3 conv, ${layer.channels}${projection ? ", /2" : ""}`, `3×3 conv, ${layer.channels}`
    ] : [{输入:"输入 · RGB", conv1:"3×3 conv, 64", avgpool:"avg pool", flatten:"flatten", 输出:"fc, 43"}[layer.stage]];
    const boxes = labels.map(label => {
      const top = y + 13;
      y += 46;
      return `<path d="M278 ${top-13}v13" stroke="#273345"/>
        <rect x="178" y="${top}" width="200" height="32" fill="${color}" fill-opacity=".14" stroke="${color}"/>
        ${text(278,top+22,label)}`;
    }).join("");
    y += 11;
    const middle = (start+y)/2;
    const shortcut = layer.stride ? `<path d="M278 ${start} C496 ${start} 496 ${y} 286 ${y}" fill="none"
      stroke="#273345" stroke-width="1.8" ${projection ? 'stroke-dasharray="6 4"' : ''} marker-end="url(#skip)"/>
      <circle cx="278" cy="${y}" r="7" fill="white" stroke="#273345"/>
      ${text(278,y+5,"+")}` : "";
    return `<g><path d="M278 ${y-12}v12" stroke="#273345"/>${shortcut}
      ${boxes}<g fill="${color}">${text(152,middle+6,layer.size,"end")}${text(440,middle+6,layer.stage,"start")}</g></g>`;
  }).join("");
  return svg(570,y+8,`<defs><marker id="skip" markerWidth="5" markerHeight="5" refX="5" refY="2.5" orient="auto"><path d="M0 0L5 2.5L0 5Z"/></marker></defs>${drawing}`,"ResNet18 主路径与八条残差捷径") +
    '<p class="note">实线弧：恒等捷径。虚线弧：1×1 投影 + BN。/2 表示步长 2；主路径 3×3 卷积均填充 1。</p>';
}

function networkDiagram(layers, name) {
  if (name === "ResNet18") return resnetDiagram(layers);
  const drawing = layers.map((layer,i) => {
    const y = 30 + 76*i;
    const color = stageColor(layer.stage);
    const arrow = i ? `<path d="M182 ${y-49}v19" stroke="#263448" stroke-width="2"/>
      <path d="M176 ${y-34}h12l-6 8Z" fill="#263448"/>
      <g transform="translate(251,${y-40})">${text(0,-4,layer.op,"start")}
      <g class="spec">${text(0,18,layer.detail,"start")}</g></g>` : "";
    return `${arrow}<g transform="translate(182,${y})">${featureShape(layer,color)}
      <g fill="${color}">${text(-68,17,layer.size,"end")}</g><g fill="${color}">${text(-68,-6,layer.stage,"end")}</g></g>`;
  }).join("");
  return svg(570, 60 + (layers.length-1)*76, drawing, `${name} 网络结构与逐层输出`);
}

function residualDiagram() {
  const steps = ["3×3 Conv + BN", "ReLU", "3×3 Conv + BN", "⊕", "ReLU"];
  const nodes = steps.map((step,i) => {
    const y = 60 + i*58;
    const shape = i === 3 ? `<circle cx="205" cy="${y}" r="19" fill="#ffe3dc" stroke="#ac3425"/>` :
      `<rect x="104" y="${y-18}" width="202" height="36" rx="5" fill="${step === 'ReLU' ? '#d9f6ec' : '#eee5ff'}"/>`;
    return `<path d="M205 ${y-39}v19" marker-end="url(#down)"/>${shape}${text(205,y+6,i === 3 ? '+' : step)}`;
  }).join("");
  return svg(710,365,`<defs><marker id="down" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z"/></marker></defs>
    <g class="residual">${nodes}<path d="M205 30H369V234H226" marker-end="url(#down)"/>
    <path d="M205 310V338" marker-end="url(#down)"/></g>
    ${text(205,16,"x")}${text(205,357,"y")}${text(396,136,"S(x)")}${text(57,125,"F(x)")}
    <path d="M92 42H80V194H92" fill="none" stroke="#693bb0" stroke-width="2"/>
    ${text(457,95,"H(x) = F(x) + S(x)","start")}${text(457,134,"y = ReLU(H(x))","start")}
    ${text(457,202,"恒等捷径：S(x) = x","start")}${text(457,243,"下采样：1×1 Conv + BN","start")}
    ${text(457,272,"步长 2，填充 0","start")}`, "BasicBlock 主路径和捷径逐元素相加，再经 ReLU 输出");
}

function architecture(model) {
  const layers = networkLayers(model.name);
  const residual = model.name === "ResNet18";
  const notes = {
    SimpleCNN:"3 层卷积、3 层最大池化和 2 层全连接。宽度与卷积块数量分别参与调参。",
    ResNet18:"主路径 17 层卷积和 1 层全连接。首层由 7×7、步长 2 改为 3×3、步长 1，移除最大池化。",
    "VGG11-BN":"8 层卷积、5 层最大池化。移除自适应池化，原分类头 25088 → 4096 → 4096 → 1000 改为 512 → 256 → 43。"
  };
  const rows = layers.filter(l => !l.stride || l.stage.endsWith("_1")).map(l => {
    const label = `<b style="color:${stageColor(l.stage)}">${l.stride ? l.stage.replace("_1","_x") : l.stage}</b>`;
    if (!l.stride) return [label, l.size, `${l.op} · ${l.detail}`];
    const conv = `3×3, ${l.channels}`;
    return [label, l.size,
      `<span class="matrix">${conv}<br>${conv}</span> × 2　${l.stride === 2 ? `首块投影 1×1, ${l.channels}` : "恒等捷径"}`];
  });
  return `<h2>${brand(model.name)} · ${model.best}　${number(model.params)} 个可训练参数</h2>
    <div class="network"><div class="diagram">${networkDiagram(layers, model.name)}</div>
      <div class="config">${table(["层名", "输出尺寸", `${model.name} 结构配置`],rows)}
        <p class="note">尺寸：长 × 宽 × 通道数。s 表示步长，p 表示填充。损失函数为交叉熵。</p>
        <p>${notes[model.name]}</p>
        ${residual ? `<h3>残差模块 · BasicBlock</h3><p class="note">每个阶段包含两个残差块。conv3_x 至 conv5_x 的首块使用投影捷径，主路径第一层卷积步长为 2，其余均为 1。</p>${residualDiagram()}` : ""}
      </div></div>`;
}

function trials(model, index) {
  const names = {optimizer:"优化器",lr:"学习率",weight_decay:"权重衰减",momentum:"动量",activation:"激活函数",width_mult:"宽度倍数",blocks:"卷积块数",stem:"首层"};
  const rows = model.trials.filter(([id]) => id !== "S11").map(([id, changes, accuracy]) => {
    const params = Object.keys(changes);
    const direction = params.length ? (params.includes("optimizer") ? "优化器及配套参数" : names[params[0]]) : "基准实验";
    const details = params.map(k => `${names[k]}：${optimizer(changes[k]) || (k === 'stem' ? '原始 7×7 + 最大池化' : changes[k])}`).join("，");
    return [id === model.best ? `<b>${id} · 最终选用</b>` : id, direction, details || "与基准一致", `${(accuracy*100).toFixed(2)}%`];
  });
  return `<h2>超参数实验 · ${rows.length} 组配置</h2><p>基准 ${model.baseline}　Adam，学习率 0.001，权重衰减 0，ReLU${["，宽度倍数 1，3 个卷积块","，改造首层",""][index]}</p>
    ${table(["配置","实验方向","相对基准的变化","验证准确率"],rows)}
    <p class="note">${index === 0 ? "按首次调参的种子 0 展示。仅最终选用配置补跑其余两个种子。" : "每组配置展示三个随机种子的验证准确率均值。"}</p>`;
}

function experiments({models}) {
  main.innerHTML = `<h1>${title}</h1><div id="model-tabs" class="subnav"></div><section></section><section></section>`;
  function show(i) {
    const [structure, grid] = main.querySelectorAll("section");
    structure.innerHTML = architecture(models[i]);
    grid.innerHTML = trials(models[i], i);
  }
  tabs("#model-tabs", models.map(m => m.name), i => {show(i); window.scrollTo(0,0);});
  show(0);
}

function training({models, protocol}) {
  const {augmentation:aug, normalize, epochs, batch_size} = protocol;
  const steps = ["原始图像", "ROI 裁剪", "双线性缩放 · 32×32", "训练集增强示例"];
  const images = ["original","crop","resize","augment"].map((file,i) => `<figure>
    <img src="/images/${file}.png" alt="${steps[i]}"><figcaption>${steps[i]}</figcaption></figure>`).join("");
  const prep = `<div class="images">${images}</div><div class="pair"><div><h3>数据增强 · 仅训练集</h3>
    ${table(["操作","范围"], [["随机平移 / 旋转",`±${aug.translate_px} px / ±${aug.rotate_deg}°`],
      ["亮度 / 对比度",`${aug.brightness.join("–")} / ${aug.contrast.join("–")} 倍`],["水平翻转","不使用"]])}</div>
    <div><h3>通道标准化</h3><p>像素缩放至 [0, 1]，使用训练集统计量： <i>x′<sub>c</sub> = (x<sub>c</sub> − μ<sub>c</sub>) / σ<sub>c</sub></i></p>
    ${table(["参数","R","G","B"],["mean","std"].map(k => [k,...normalize[k].map(v => v.toFixed(4))]))}</div></div>`;
  const flow = ["初始化网络 · 从头训练", "读取训练批次并增强", "前向传播 → 交叉熵损失", "反向传播 → 参数更新 → 调整学习率", "每轮验证 → 保留最佳权重", "按验证表现选定配置 → 测试集评估"];
  const diagram = svg(640,430, flow.map((step,i) => `<rect x="110" y="${i*74+4}" width="390" height="45" fill="white" stroke="#7e8ca1" rx="4"/>` +
    text(305,i*74+33,step) + (i ? text(305,i*74-6,"↓") : "")).join("") +
    `<path d="M500 249H568V101H500l9 -5m-9 5l9 5 M110 323H58V101H110l-9 -5m9 5l-9 5" fill="none" stroke="black" stroke-width="1.5"/>` +
    text(565,274,"下一批") + text(58,348,"下一轮"), "批次与轮次循环");
  const rules = table(["固定参数","训练协议"], [["输入尺寸", "32×32×3"],["批大小",batch_size],["训练轮数",epochs],
    ["损失函数","交叉熵，不加类别权重"],["学习率调度","逐批余弦退火至 0，无预热"],["混合精度","AMP，优先 BF16"],
    ["最佳配置随机种子","0、1、2"],["权重选择","验证准确率最高，平局取最早一轮"],["预训练权重","不使用"]]);
  sections([
    ["prep","数据预处理",prep],
    ["protocol","训练流程与冻结协议",`<div class="pair">${diagram}${rules}</div>`],
    ["loss","损失曲线",`<div class="controls"><div id="loss-model"></div><div id="loss-split"></div></div>
      <div class="pair" id="plots"></div><div id="legend"></div><p class="note">各模型最佳配置在三个随机种子下的逐轮平均损失。点击图例显示或隐藏曲线。</p>`],
    ["time","训练时长",`<p>最佳配置完成 ${epochs} 轮训练的平均耗时（三个随机种子，单位：秒）。</p><div class="times">${timePlot(models)}</div>`]
  ]);
  setupLoss(models);
}

function comparison({models}) {
  const configs = models.map(({name,best,params,config}) => [brand(name),best,optimizer(config.optimizer),config.lr,"ReLU",number(params)]);
  const results = models.map(({name,metrics}) => [brand(name), ...metrics.map(metric)]);
  const formulas = `<details><summary>评价指标说明</summary>
    <p>Accuracy（准确率）= 正确分类样本数 / 总样本数</p>
    <p>对每个类别分别计算，TP、FP、FN 表示真正例、假正例和假负例数。</p>
    <p>Precision（精确率）= TP / (TP + FP)　　Recall（召回率）= TP / (TP + FN)</p>
    <p>F1 = 2 × Precision × Recall / (Precision + Recall)</p>
    <p>Macro Average（宏平均）= 43 个类别各自指标之和 / 43，每类权重相同。</p></details>`;
  sections([
    ["configs","最佳模型配置",table(["模型","配置","优化器","学习率","激活函数","可训练参数量"],configs)],
    ["metrics","模型评价指标",table(["模型","验证 Accuracy","测试 Accuracy","Precision","Recall","F1-score"],results) +
      `<p class="note">单位：%。最佳配置在三个随机种子下的均值 ± 样本标准差。Precision、Recall 和 F1-score 为测试集宏平均。</p>${formulas}`],
    ["accuracy","准确率对比",`<div class="pair">${accuracyPlot(models,0)}${accuracyPlot(models,1)}</div>
      <p class="note">圆点表示平均准确率，横线表示均值上下各一个样本标准差。</p>`]
  ]);
}

const render = {"/dataset":dataset, "/training":training, "/experiments":experiments, "/comparison":comparison};
fetch("/report.json").then(response => response.json()).then(render[location.pathname]).catch(error => {
  console.error(error);
  main.textContent = "实验数据读取失败，请检查本地展示文件。";
});
