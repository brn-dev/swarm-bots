"use strict";

const byId = id => document.getElementById(id);

function setupDemo() {
  const video = document.querySelector("video");
  const taskButtons = Array.from(byId("tasks").children);
  const examples = byId("examples");
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const tasks = {
    wall: { title: "PO Wall", model: "TMASAC", trainingClips: [4, 5], variants: ["", "-b", "-c"] },
    opening: { title: "FindOpening", model: "TMASAC + sLSTM", trainingClips: [4], variants: ["", "-b"] },
  };
  const zeroShotSizes = [2, 6, 8, 10];
  let task = "wall";
  let units = 4;
  let index = 0;

  function showClip() {
    const { title, model, variants } = tasks[task];
    const total = units === 10 ? variants.length : 1;
    const filename = "media/" + task + "-" + units + variants[index];
    const steps = units === 5 ? "150M" : "100M";
    for (const button of taskButtons) {
      button.setAttribute("aria-pressed", button.dataset.task === task);
    }
    for (const button of byId("counts").querySelectorAll("button")) {
      button.setAttribute("aria-pressed", Number(button.textContent) === units);
    }
    byId("episode").textContent = title + " · " + model + " · " + steps + " training steps";
    examples.hidden = total === 1;
    byId("number").textContent = (index + 1) + " / " + total;
    video.setAttribute("aria-label", title + ", " + units + " robots, example " + (index + 1));
    if (video.getAttribute("src") !== filename + ".mp4") {
      byId("failure").hidden = true;
      video.poster = filename + ".webp";
      video.src = filename + ".mp4";
    }
    if (!reducedMotion.matches) {
      // Autoplay may be blocked or superseded by a faster selection.
      video.play().catch(() => {});
    }
  }

  function countButton(size) {
    const button = document.createElement("button");
    button.textContent = size;
    button.setAttribute("aria-label", size + " robots, " + (zeroShotSizes.includes(size) ? "zero-shot" : "training size"));
    button.addEventListener("click", () => {
      units = size;
      index = 0;
      showClip();
    });
    return button;
  }

  function setTask(nextTask) {
    task = nextTask;
    index = 0;
    const { trainingClips } = tasks[task];
    if (!trainingClips.includes(units) && !zeroShotSizes.includes(units)) units = trainingClips[0];
    byId("training-counts").replaceChildren(...trainingClips.map(countButton));
    showClip();
  }

  byId("zero-shot-counts").replaceChildren(...zeroShotSizes.map(countButton));
  for (const button of taskButtons) {
    button.addEventListener("click", () => setTask(button.dataset.task));
  }
  for (const [i, button] of examples.querySelectorAll("button").entries()) {
    button.addEventListener("click", () => {
      const total = tasks[task].variants.length;
      index = (index + (i ? 1 : -1) + total) % total;
      showClip();
    });
  }
  video.addEventListener("error", () => { byId("failure").hidden = false; });
  if (video.error) byId("failure").hidden = false;
  reducedMotion.addEventListener("change", () => {
    if (reducedMotion.matches) video.pause();
  });
  document.querySelector(".toolbar").hidden = false;
  setTask(task);
}

// The table remains the single source of the plotted means, including trailing zeros.
function setupChart() {
  const samples = Array.from(document.querySelectorAll("#protocol tbody tr"), row => ({
    units: Number(row.cells[0].textContent),
    wall: row.cells[1].textContent.split(" ")[0],
    opening: row.cells[2].textContent.split(" ")[0],
    trained: row.classList.contains("trained"),
  }));
  const chart = byId("chart");
  const buttons = [];
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("aria-hidden", "true");
  chart.append(svg);
  byId("plot").hidden = false;
  let selected = samples.length - 1;
  let points = [];
  let guide;

  function shape(tag, attributes, label) {
    const element = document.createElementNS(svg.namespaceURI, tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    if (label) element.textContent = label;
    svg.append(element);
    return element;
  }

  function select(index) {
    selected = index;
    const sample = samples[index];
    byId("size").textContent = sample.units + " robots";
    byId("wall-rate").textContent = sample.wall + "%";
    byId("opening-rate").textContent = sample.opening + "%";
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", i === index));
    points.forEach((pair, i) => pair.forEach(p => p.classList.toggle("active", i === index)));
    guide.setAttribute("x1", buttons[index].dataset.x);
    guide.setAttribute("x2", buttons[index].dataset.x);
  }

  samples.forEach(({units, wall, opening, trained}, index) => {
    const button = document.createElement("button");
    const description = units + " robots" + (trained ? " (training size)" : "");
    button.setAttribute("aria-label", description + ", PO Wall " + wall + "%, FindOpening " + opening + "%");
    button.addEventListener("pointermove", event => {
      if (event.pointerType === "mouse" && selected !== index) select(index);
    });
    button.addEventListener("click", () => select(index));
    button.addEventListener("focus", () => select(index));
    button.addEventListener("keydown", event => {
      if (["ArrowLeft", "ArrowRight"].includes(event.key)) {
        event.preventDefault();
        buttons[index + (event.key === "ArrowRight" ? 1 : -1)]?.focus();
      }
    });
    buttons.push(button);
    chart.append(button);
  });

  function render() {
    const width = chart.clientWidth;
    const bottom = chart.clientHeight - 33;
    const left = width < 440 ? 36 : 45;
    const step = (width - left) / samples.length;
    const x = i => left + (i + .5) * step;
    const y = value => 14 + (100 - value) / 30 * (bottom - 14);
    svg.replaceChildren();
    samples.forEach((row, i) => {
      const start = x(i) - step / 2;
      if (row.trained) shape("rect", { x: start, y: 7, width: step, height: bottom - 7, fill: "#e9efec" });
      shape("text", {x: x(i), y: bottom + 22, "text-anchor": "middle"}, row.units);
      const button = buttons[i];
      button.dataset.x = x(i);
      button.style.left = start + "px";
      button.style.width = step + "px";
    });
    for (const value of [70, 80, 90, 100]) {
      shape("text", {x: left - 6, y: y(value) + 4, "text-anchor": "end"}, value + "%");
      shape("line", {x1: left, x2: width, y1: y(value), y2: y(value)});
    }
    guide = shape("line", {y1: 7, y2: bottom, class: "guide"});
    points = samples.map(() => []);
    for (const key of ["wall", "opening"]) {
      const coords = samples.map((row, i) => x(i) + "," + y(row[key]));
      shape("polyline", {points: coords.join(" "), class: "series " + key});
      samples.forEach((row, i) => {
        const marker = key === "wall"
          ? shape("circle", {cx: x(i), cy: y(row[key]), r: 4.7})
          : shape("rect", {x: x(i) - 4, y: y(row[key]) - 4, width: 8, height: 8, rx: 1});
        marker.classList.add("point", key);
        points[i].push(marker);
      });
    }
    select(selected);
  }

  render();
  new ResizeObserver(render).observe(chart);
}

const resultsUrl = "https://brn-dev.github.io/swarmbots-results/";

async function setupPairs() {
  const response = await fetch(resultsUrl + "transfer.json");
  if (!response.ok) return;
  const study = await response.json();
  const tasks = ["SwarmBots-POWallMedium-v0", "SwarmBots-FindOpening-v0"];
  const total = study.episodes_per_seed * study.seeds.length;
  const buttons = byId("robots");

  function show(size) {
    const records = tasks.map(task => study.transfer[task].points.find(point => point.units === size));
    const rows = [
      ["Success rate, deterministic", p => p.deterministic.success_rate],
      ["Success rate, stochastic", p => p.stochastic.success_rate],
    ];
    byId("pair-size").textContent = size + " robots";
    byId("paired-scores").replaceChildren(...rows.map(([label, rate]) => {
      const row = document.createElement("tr");
      const heading = document.createElement("th");
      heading.scope = "row";
      heading.textContent = label;
      row.append(heading);
      for (const record of records) row.insertCell().textContent = (100 * rate(record)).toFixed(2) + "%";
      return row;
    }));
    for (const button of buttons.children) {
      button.setAttribute("aria-pressed", Number(button.textContent) === size);
    }
  }

  for (const size of study.sizes) {
    const button = document.createElement("button");
    button.textContent = size;
    button.addEventListener("click", () => show(size));
    buttons.append(button);
  }
  byId("matched").textContent = "For each task and swarm size, the evaluation comprised " + total.toLocaleString("en-US") +
    " paired trials. All three policies used the same " + study.episodes_per_seed + " initial conditions in both modes.";
  show(10);
  byId("pairs").hidden = false;
}

async function setupTimeline() {
  const date = new Intl.DateTimeFormat("en-GB", {day:"numeric", month:"short", year:"numeric", timeZone:"UTC"});
  const response = await fetch(resultsUrl + "timeline.json");
  if (!response.ok) return;
  const feed = await response.json();
  if (feed.version !== 1) return;
  const events = feed.events.filter(item => item.featured).slice(0, 3);
  for (const item of events) {
    const url = new URL(item.url);
    if (!["https://github.com", "https://brn-dev.github.io"].includes(url.origin)) continue;
    const entry = document.createElement("li");
    entry.innerHTML = '<a><time></time><small></small><div><h3></h3><p></p></div><svg><use href="#external"/></svg></a>';
    entry.querySelector("a").href = url.href;
    const time = entry.querySelector("time");
    time.dateTime = item.date;
    time.textContent = date.format(new Date(item.date));
    entry.querySelector("small").textContent = item.kind;
    entry.querySelector("h3").textContent = item.title;
    entry.querySelector("p").textContent = item.detail;
    byId("news").append(entry);
  }
  byId("fallback").hidden = byId("news").childElementCount > 0;
}

function setupExamples() {
  const copy = byId("copy");
  const buttons = document.querySelectorAll(".examples button");
  let active = byId("commands");
  let reset;
  for (const button of buttons) {
    button.hidden = false;
    button.addEventListener("click", () => {
      active.hidden = true;
      active = byId(button.getAttribute("aria-controls"));
      active.hidden = false;
      for (const item of buttons) item.setAttribute("aria-pressed", item === button);
      copy.textContent = "Copy";
    });
  }
  if (!navigator.clipboard) return;
  copy.hidden = false;
  copy.addEventListener("click", async () => {
    const example = active;
    clearTimeout(reset);
    try {
      await navigator.clipboard.writeText(example.textContent);
      if (example.hidden) return;
      copy.textContent = "Copied";
    } catch {
      if (example.hidden) return;
      const range = document.createRange();
      range.selectNodeContents(example);
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(range);
      copy.textContent = "Selected for copying";
    }
    reset = setTimeout(() => { copy.textContent = "Copy"; }, 2400);
  });
}

setupDemo();
setupExamples();
setupChart();
setupPairs().catch(() => { byId("pairs").hidden = true; });
setupTimeline().catch(() => { byId("fallback").hidden = false; });
