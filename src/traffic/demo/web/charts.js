// All coordinates are in the SVG viewBox, independent of the projector resolution.
const svg = (width, height, body, label) => `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${label}">${body}</svg>`;
const text = (x, y, value, anchor = "middle") => `<text x="${x}" y="${y}" text-anchor="${anchor}">${value}</text>`;
const line = (x, y, x2, y2, color = "#dce1e8", width = 1) =>
  `<line x1="${x}" y1="${y}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="${width}"/>`;
const dot = (x, y, color) => `<circle cx="${x}" cy="${y}" r="6" fill="${color}" stroke="white"/>`;
const sequence = (n, fn) => Array.from({length:n}, (_, i) => fn(i)).join("");
const metric = ([avg, std]) => `${(avg * 100).toFixed(2)} ± ${(std * 100).toFixed(2)}`;

function distribution(counts, classes) {
  const palette = Object.values(colors);
  const unit = 320 / 3000;
  const grid = sequence(7, i => line(72, 345-i*500*unit, 1448, 345-i*500*unit) +
    text(60, 351-i*500*unit, i*500, "end"));
  const bars = counts.map((values, i) => {
    const x = 78 + 32*i;
    let y = 345;
    const rects = values.map((v, j) => {
      y -= v*unit;
      return `<rect x="${x}" y="${y}" width="20" height="${v*unit}" fill="${palette[j]}"/>`;
    }).join("");
    const label = `${i} · ${classes[i].zh}（共 ${sum(values)} 张）\n训练 ${values[0]}　验证 ${values[1]}　测试 ${values[2]}`;
    return `<g tabindex="0" aria-label="${label}">${rects}${text(x+10, 373, i)}
      <rect x="${x-5}" y="0" width="30" height="380" fill="transparent"/></g>`;
  }).join("");
  const chart = document.querySelector("#distribution");
  chart.innerHTML = svg(1480, 420, grid + bars + text(760, 410, "类别 ID"), "各类别样本数") + '<output hidden></output>';
  const tip = chart.querySelector("output");
  const sign = new Image(64, 64);
  sign.alt = "";
  chart.querySelectorAll("g").forEach((bar, i) => {
    bar.onmouseenter = bar.onfocus = () => {
      sign.src = classes[i].image;
      tip.replaceChildren(sign, bar.getAttribute("aria-label"));
      tip.hidden = false;
      const x = bar.getBoundingClientRect().left - chart.getBoundingClientRect().left;
      const left = x < chart.clientWidth/2 ? x + 36 : x - tip.offsetWidth - 8;
      tip.style.left = `${chart.scrollLeft + Math.max(0, Math.min(left, chart.clientWidth-tip.offsetWidth))}px`;
    };
    bar.onmouseleave = bar.onblur = () => tip.hidden = true;
  });
}

function accuracyPlot(models, index) {
  const label = index ? "测试集准确率" : "验证集准确率";
  const x = value => 128 + (value*100 - 98) * 216;
  const grid = sequence(5, i => line(128+i*108, 18, 128+i*108, 218) + text(128+i*108, 244, 98+i/2 + "%"));
  const points = models.map(({name, metrics}, i) => {
    const [avg, std] = metrics[index];
    const y = 50 + i * 68, color = colors[name];
    const a = x(avg-std), b = x(avg+std);
    return `<g><title>${name}：${metric(metrics[index])}%</title>` + text(4, y+6, name, "start") +
      line(a,y,b,y,color,3) + line(a,y-9,a,y+9,color,2) + line(b,y-9,b,y+9,color,2) + dot(x(avg),y,color) +
      text(713, y+6, metric(metrics[index])+"%", "end") + "</g>";
  }).join("");
  return `<figure><figcaption>${label}</figcaption>${svg(720, 260, grid+points, label)}</figure>`;
}

function timePlot(models) {
  const grid = sequence(5, i => line(160+i*225, 12, 160+i*225, 197) + text(160+i*225, 223, i*50+" s"));
  const bars = models.map(({name, seconds}, i) => {
    const y = 30+i*65, w = seconds*4.5;
    return `<g><title>${name}：${seconds.toFixed(3)} 秒</title>${text(8, y+19, name, "start")}
      <rect x="160" y="${y}" width="${w}" height="26" fill="${colors[name]}"/>
      ${text(175+w, y+19, seconds.toFixed(2)+" s", "start")}</g>`;
  }).join("");
  return svg(1180, 240, grid + bars, "平均训练时长（秒）");
}

function lossPlot(series, log) {
  const label = log ? "Loss · 对数坐标" : "Loss · 线性坐标";
  const values = series.flatMap(s => s.data);
  const top = Math.max(...values);
  const lo = log ? Math.floor(Math.log10(Math.min(...values))) : 0;
  const hi = log ? Math.ceil(Math.log10(top)) : Math.ceil(top*10)/10;
  const steps = log ? hi-lo : 5;
  const x = i => 82 + i * 608 / (series[0].data.length-1);
  const y = v => 314 - 284 * ((log ? Math.log10(v) : v)-lo)/(hi-lo);
  const grid = sequence(steps+1, i => {
    const tick = lo + i*(hi-lo)/steps;
    const value = log ? 10**tick : tick;
    return line(82,y(value),690,y(value)) + text(71,y(value)+6,+value.toPrecision(5),"end");
  }) + sequence(series[0].data.length, i => text(x(i), 340, i+1)) + text(386, 376, "Epoch");
  const paths = series.map(({color, data, dashed}, j) => `<polyline data-curve="${j}" fill="none"
    stroke="${color}" stroke-width="3" stroke-linejoin="round" ${dashed ? 'stroke-dasharray="8 5"' : ''}
    points="${data.map((v,i) => `${x(i)},${y(v)}`).join(" ")}"/>`).join("");
  const figure = document.createElement("figure");
  figure.innerHTML = `<figcaption>${label}</figcaption>${svg(720,390,grid+paths+'<g class="cursor"></g>',label)}<output hidden></output>`;
  const tip = figure.querySelector("output");
  const cursor = figure.querySelector(".cursor");
  figure.showEpoch = i => {
    tip.hidden = i === null;
    cursor.replaceChildren();
    if (tip.hidden) return;
    tip.style.left = i < 10 ? "78%" : "31%";
    const active = series.filter(s => !s.hidden);
    tip.textContent = [`Epoch ${i+1}`, ...active.map(s => `${s.label}　${s.data[i].toFixed(6)}`)].join("\n");
    cursor.innerHTML = line(x(i),30,x(i),314,"#444") + active.map(s => dot(x(i),y(s.data[i]),s.color)).join("");
  };
  return figure;
}

function setupLoss(models) {
  const plots = document.querySelector("#plots");
  const legend = document.querySelector("#legend");
  const split = document.querySelector("#loss-split");
  let selected = 0, validation = 0;
  function draw() {
    split.hidden = !!selected;
    const series = selected ? ["train", "val"].map((key,i) => {
      const model = models[selected-1];
      return {label:i ? "验证损失" : "训练损失", data:model.loss[key], color:colors[model.name], dashed:i};
    }) : models.map(m => ({label:m.name, data:m.loss[validation ? "val" : "train"], color:colors[m.name]}));
    const figures = [lossPlot(series,false), lossPlot(series,true)];
    plots.replaceChildren(...figures);
    for (const figure of figures) {
      const plot = figure.querySelector("svg");
      plot.onpointermove = event => {
        const box = plot.getBoundingClientRect();
        const ratio = ((event.clientX-box.left)*720/box.width-82)/608;
        const epoch = Math.round(Math.max(0,Math.min(1,ratio))*(series[0].data.length-1));
        figures.forEach(f => f.showEpoch(epoch));
      };
      plot.onpointerleave = () => figures.forEach(f => f.showEpoch(null));
    }
    legend.replaceChildren(...series.map((s,i) => {
      const button = document.createElement("button");
      button.innerHTML = `<i style="border-color:${s.color};border-top-style:${s.dashed ? 'dashed' : 'solid'}"></i>${s.label}`;
      button.setAttribute("aria-pressed", "true");
      button.onclick = () => {
        s.hidden = !s.hidden;
        button.setAttribute("aria-pressed", String(!s.hidden));
        plots.querySelectorAll(`[data-curve="${i}"]`).forEach(p => p.style.display = s.hidden ? "none" : "");
      };
      return button;
    }));
  }
  tabs("#loss-model", ["全部模型", ...models.map(m => m.name)], i => {selected = i; draw();});
  tabs("#loss-split", ["训练损失", "验证损失"], i => {validation = i; draw();});
  draw();
}
