"use strict";

const gapThresholdMs = 25000;
const csvUrl = "../data/week8-atlas-history.csv";
const csvHeader = "timestamp,temperature_c,humidity_pct";
const number = new Intl.NumberFormat("zh-CN", {maximumFractionDigits: 1});
const dateLabel = new Intl.DateTimeFormat("zh-CN", {year: "numeric", month: "2-digit", day: "2-digit"});
const labelOptions = {hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23"};
const timeLabel = new Intl.DateTimeFormat("zh-CN", labelOptions);
const timeMinute = new Intl.DateTimeFormat("zh-CN", {hour: "2-digit", minute: "2-digit", hourCycle: "h23"});
const find = (id) => document.getElementById(id);

const limitSelect = find("limit");
const newer = find("newer");
const older = find("older");
const status = find("status");
const history = find("history");
const tableNote = find("table-note");
const temperature = find("temperature");
const humidity = find("humidity");
const sampleTime = find("sample-time");
const sampleDate = find("sample-date");

const plots = [
  {canvas: find("temperature-chart"), field: "temperature_c", color: "#a04020"},
  {canvas: find("humidity-chart"), field: "humidity_pct", color: "#236747"},
];
let allRows = [];
let rows = [];
let offset = 0;

function loadReadings(csv) {
  const [header, ...records] = csv.trim().split(/\r?\n/);
  if (header !== csvHeader) throw new Error("CSV 列名与记录格式不一致");

  return records.map((record, index) => {
    const fields = record.split(",");
    const [timestamp, temp, rh] = fields;
    const time = Date.parse(timestamp.replace(/(\.\d{3})\d*(?=Z|[+-])/, "$1"));
    const temperature_c = Number(temp);
    const humidity_pct = Number(rh);
    if (fields.length !== 3 || !temp || !rh ||
        ![time, temperature_c, humidity_pct].every(Number.isFinite)) {
      throw new Error("无法读取 CSV 第 " + (index + 2) + " 行");
    }
    return {time, temperature_c, humidity_pct};
  }).sort((left, right) => right.time - left.time);
}

function setStatus(state, label) {
  status.dataset.state = state;
  status.textContent = label;
}

function updateTable() {
  const entries = document.createDocumentFragment();
  if (rows.length) {
    for (const row of rows) {
      const entry = document.createElement("tr");
      entry.insertCell().textContent = dateLabel.format(row.time) + " " + timeLabel.format(row.time);
      entry.insertCell().textContent = number.format(row.temperature_c);
      entry.insertCell().textContent = number.format(row.humidity_pct);
      entries.append(entry);
    }
  } else {
    const entry = document.createElement("tr");
    const cell = entry.insertCell();
    cell.colSpan = 3;
    cell.textContent = "暂无采样数据";
    entries.append(entry);
  }
  history.replaceChildren(entries);
  const first = number.format(offset + 1);
  const last = number.format(offset + rows.length);
  tableNote.textContent = rows.length ? "第 " + first + "–" + last + " 条 · 本地时区" : "";
}

function updatePage() {
  const limit = Number(limitSelect.value);
  rows = allRows.slice(offset, offset + limit);
  newer.disabled = offset === 0;
  older.disabled = offset + limit >= allRows.length;
  updateTable();
  drawPlots();
}

async function main() {
  try {
    const response = await fetch(csvUrl);
    if (!response.ok) throw new Error("无法读取历史 CSV");
    allRows = loadReadings(await response.text());
    const latest = allRows[0];
    if (latest) {
      temperature.textContent = number.format(latest.temperature_c);
      humidity.textContent = number.format(latest.humidity_pct);
      sampleTime.textContent = timeLabel.format(latest.time);
      sampleDate.textContent = dateLabel.format(latest.time);
      limitSelect.disabled = false;
    }
    setStatus("archive", "历史归档 · " + number.format(allRows.length) + " 条");
    updatePage();
  } catch (error) {
    setStatus("error", "无法加载历史记录");
    updateTable();
    history.rows[0].cells[0].textContent = error.message;
    drawPlots();
  }
}

function drawPlot({canvas, field, color}, points) {
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const resolution = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * resolution);
  canvas.height = Math.round(height * resolution);
  const ctx = canvas.getContext("2d");
  ctx.scale(resolution, resolution);
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = "#5b6054";
  if (!points.length) {
    ctx.textAlign = "center";
    ctx.fillText("暂无记录", width / 2, height / 2);
    return;
  }

  const chart = {left: 34, right: width - 11, top: 10, bottom: height - 27};
  const firstTime = points[0].time;
  const lastTime = points[points.length - 1].time;
  const span = lastTime - firstTime;
  const values = points.map((point) => point[field]);
  const lower = Math.floor(Math.min(...values)) - 1;
  const upper = Math.ceil(Math.max(...values)) + 1;
  const x = (time) => span
    ? chart.left + (chart.right - chart.left) * (time - firstTime) / span
    : (chart.right + chart.left) / 2;
  const y = (value) => chart.bottom - (chart.bottom - chart.top) * (value - lower) / (upper - lower);

  ctx.lineWidth = 1;
  ctx.strokeStyle = "#e2e2d9";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let position = 0; position <= 4; position++) {
    const value = lower + (upper - lower) * position / 4;
    const gridY = y(value);
    ctx.beginPath();
    ctx.moveTo(chart.left, gridY);
    ctx.lineTo(chart.right, gridY);
    ctx.stroke();
    ctx.fillText(number.format(value), chart.left - 6, gridY);
  }

  const formatter = span < 120000 ? timeLabel : timeMinute;
  ctx.textBaseline = "top";
  if (span === 0) {
    ctx.textAlign = "center";
    ctx.fillText(formatter.format(firstTime), x(firstTime), chart.bottom + 8);
  } else {
    ctx.textAlign = "left";
    ctx.fillText(formatter.format(firstTime), chart.left, chart.bottom + 8);
    ctx.textAlign = "right";
    ctx.fillText(formatter.format(lastTime), chart.right, chart.bottom + 8);
  }

  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2;
  ctx.lineJoin = "round";
  ctx.beginPath();
  let previous = null;
  for (const point of points) {
    const pointX = x(point.time);
    const pointY = y(point[field]);
    if (!previous || point.time - previous.time > gapThresholdMs) {
      ctx.moveTo(pointX, pointY);
    } else {
      ctx.lineTo(pointX, pointY);
    }
    previous = point;
  }
  ctx.stroke();
  for (const point of points) {
    ctx.beginPath();
    ctx.arc(x(point.time), y(point[field]), points.length > 120 ? 1.2 : 2.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawPlots() {
  const points = rows.slice().reverse();
  for (const plot of plots) drawPlot(plot, points);
}

limitSelect.addEventListener("change", () => {
  offset = 0;
  updatePage();
});
newer.addEventListener("click", () => {
  offset -= Number(limitSelect.value);
  updatePage();
});
older.addEventListener("click", () => {
  offset += Number(limitSelect.value);
  updatePage();
});
window.addEventListener("resize", drawPlots);
main();
