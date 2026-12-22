"use strict";
const $ = (id) => document.getElementById(id),
  paths = {
    plus: "M12 5v14M5 12h14",
    down: "m6 9 6 6 6-6",
    album: "M3 7h18v14H3zM6 3h12M3 17l5-5 4 4 3-3 6 6M16 10h.1",
    refresh: "M20 5v5h-5M4 19v-5h5M20 10a8.3 8.3 0 0 0-15-3M4 14a8.3 8.3 0 0 0 15 3",
    undo: "M9 5 4 10l5 5M4 10h10q6 0 6 6v3",
    download: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
    grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
    list: "M4 5h1m4 0h12M4 12h1m4 0h12M4 19h1m4 0h12",
    star: "m12 3 2.8 5.8 6.5.9-4.7 4.6 1.1 6.4-5.7-3-5.7 3 1.1-6.4-4.7-4.6 6.5-.9z",
    move: "M12 2v20M2 12h20M9 5l3-3 3 3M5 9l-3 3 3 3M9 19l3 3 3-3M19 9l3 3-3 3",
    spark: "M10 4Q11 12 19 13 11 14 10 22 9 14 1 13 9 12 10 4ZM19 2v6m-3-3h6",
    edit: "M12 4H5a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h13a2 2 0 0 0 2-2v-7M9 15l1-4 9-9 3 3-9 9z",
    eye: "M2 12Q12-4 22 12 12 28 2 12ZM15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
    up: "M12 20V4M5 11l7-7 7 7",
    quote: "M4 12Q4 5 10 5M4 12h6v7H4zM14 12Q14 5 20 5M14 12h6v7h-6z",
    copy: "M8 8h12v13H8zM4 16H3V3h12v1",
    close: "M6 6l12 12M18 6 6 18",
    lock: "M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3M12 14v3",
    change: "M3 7h17l-4-4M21 17H4l4 4",
  };
function icon(name, size = 17) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  for (const [k, v] of Object.entries({
    viewBox: "0 0 24 24",
    width: size,
    height: size,
    fill: "none",
    stroke: "currentColor",
    "stroke-width": 1.8,
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
    "aria-hidden": "true",
  }))
    svg.setAttribute(k, v);
  const p = document.createElementNS(svg.namespaceURI, "path");
  p.setAttribute("d", paths[name]);
  svg.append(p);
  return svg;
}
document
  .querySelectorAll("[data-icon]")
  .forEach((e) => e.append(icon(e.dataset.icon, e.classList.contains("spark") ? 21 : 17)));
function el(tag, cls = "", text = "") {
  const e = document.createElement(tag);
  e.className = cls;
  e.textContent = text;
  return e;
}
function button(text, fn, cls = "", symbol = "") {
  const e = el("button", cls, text);
  if (symbol) e.prepend(icon(symbol));
  e.onclick = (ev) => {
    ev.stopPropagation();
    fn();
  };
  return e;
}
const linkAlbum = new URLSearchParams(location.search).get("album");
let key = /^dir_[a-f0-9]{16}$/.test(linkAlbum) ? linkAlbum : localStorage.getItem("pcAlbum") || "main",
  tab = "work",
  galleryView = localStorage.getItem("pcGalleryView") || "grid",
  data,
  record,
  photos,
  busy = false,
  online = false,
  fresh = false,
  drag,
  toastId;
const token = document.querySelector("meta[name=token]").content;
async function api(path, body) {
  const r = await fetch(
    "/" + path,
    body
      ? {
          method: "POST",
          headers: { "X-Token": token },
          body: body instanceof File ? body : JSON.stringify(body),
        }
      : {},
  );
  const result = await r.json();
  if (!r.ok) throw Error(result.error || "请求失败，请刷新页面");
  return result;
}
function toast(msg) {
  $("toast").textContent = msg;
  $("toast").hidden = false;
  clearTimeout(toastId);
  toastId = setTimeout(() => ($("toast").hidden = true), 3200);
}
function notice(msg = "", loading = false) {
  $("notice").textContent = msg;
  $("notice").hidden = !msg;
  $("notice").classList.toggle("busy", loading);
  busy = loading;
  for (const id of [
    "album",
    "send",
    "preview",
    "refresh",
    "import",
    "mode",
    "reset",
    "rewrite",
    "undo",
    "export",
  ])
    $(id).disabled = busy;
  if (!busy) {
    $("undo").disabled = !record?.parent;
    $("export").disabled = !record;
    $("rewrite").disabled = !record;
  }
}
function error(e) {
  notice(e.message || String(e));
}
function modal(title, ...nodes) {
  $("modalTitle").textContent = title;
  $("content").replaceChildren(...nodes);
  if (!$("modal").open) $("modal").showModal();
}
$("close").onclick = () => $("modal").close();
$("modal").onclick = (e) => {
  if (e.target === $("modal") && e.clientX < $("modal").getBoundingClientRect().left) $("modal").close();
};
function image(uid, large = false) {
  const im = el("img", large ? "large" : "");
  im.src = "/" + (large ? "large" : "thumb") + "/" + key + "/" + uid;
  im.alt = photos.get(uid)?.name || "照片已变更";
  im.loading = "lazy";
  return im;
}
function fmtVersion(v) {
  return (
    v.slice(4, 6) +
    " 月 " +
    v.slice(6, 8) +
    " 日  " +
    v.slice(9, 11) +
    ":" +
    v.slice(11, 13) +
    ":" +
    v.slice(13, 15)
  );
}
function photoModal(uid, i = -1, r = record) {
  const p = photos.get(uid);
  if (!p) return toast("请先更新相册索引");
  const nodes = [
    image(uid, true),
    el("p", "", p.name + "   ·   AP " + p.score.toFixed(2) + "   ·   " + p.w + " × " + p.h),
    el("small", "", p.time?.slice(0, 19).replace("T", " ") || "拍摄时间未知"),
  ];
  if (p.desc) nodes.push(el("p", "", p.desc));
  if (p.critique) nodes.push(el("p", "", p.critique));
  if (i >= 0 && r?.reasons[uid]) nodes.push(el("p", "", r.reasons[uid]));
  if (i >= 0 && r === record) {
    const actions = el("div", "line"),
      locked = r.locked.includes(uid);
    actions.append(
      button(
        locked ? "解除全部锁定" : "锁定这张",
        () => run(locked ? "解除锁定" : "锁定第" + (i + 1) + "张"),
        "plain",
        "lock",
      ),
    );
    if (!locked)
      actions.append(button("换掉这张", () => run("换掉第" + (i + 1) + "张"), "strong", "change"));
    nodes.push(actions);
  }
  modal(i >= 0 ? "第 " + (i + 1) + " 张 · 照片详情" : "照片详情", ...nodes);
}
function tile(uid, i = -1, r = record) {
  const p = photos.get(uid),
    e = el("article", "tile");
  e.tabIndex = 0;
  e.setAttribute("aria-label", "查看 " + (p?.name || "照片"));
  if (p?.preserve) e.classList.add("preserve");
  e.append(image(uid));
  const score = el("span", "score", p?.score.toFixed(2) || "—");
  score.prepend(icon("star", 13));
  e.append(score);
  if (i >= 0) e.append(el("span", "number", String(i + 1).padStart(2, "0")));
  if (i >= 0 && r === record) {
    const tools = el("div", "tools"),
      locked = r.locked.includes(uid);
    const pin = button(
      "",
      () => run(locked ? "解除锁定" : "锁定第" + (i + 1) + "张"),
      "icon" + (locked ? " pinned" : ""),
      "lock",
    );
    pin.title = locked ? "解除全部锁定" : "锁定这张";
    pin.setAttribute("aria-label", pin.title);
    tools.append(pin);
    if (!locked) {
      const change = button("", () => run("换掉第" + (i + 1) + "张"), "icon", "change");
      change.title = "换掉这张";
      change.setAttribute("aria-label", change.title);
      tools.append(change);
    }
    e.append(tools);
    e.draggable = true;
    e.ondragstart = (ev) => {
      drag = i;
      ev.dataTransfer.setData("text/plain", String(i));
    };
    e.ondragover = (ev) => {
      ev.preventDefault();
      e.classList.add("over");
    };
    e.ondragleave = () => e.classList.remove("over");
    e.ondrop = (ev) => {
      ev.preventDefault();
      e.classList.remove("over");
      if (Number.isInteger(drag) && drag !== i)
        run("第" + (drag + 1) + "张和第" + (i + 1) + "张交换位置");
      drag = null;
    };
    e.ondragend = () => {
      drag = null;
      document.querySelectorAll(".over").forEach((t) => t.classList.remove("over"));
    };
  }
  e.append(el("div", "meta", p?.desc || p?.name || "请更新相册"));
  e.onclick = () => photoModal(uid, i, r);
  e.onkeydown = (ev) => {
    if (ev.target === e && ev.key === "Enter") e.click();
  };
  return e;
}
function drawGalleryView() {
  const preview = galleryView === "moments";
  $("photos").hidden = preview;
  $("galleryHint").hidden = preview;
  $("moments").hidden = !preview;
  $("photos").classList.toggle("list", galleryView === "list");
  $("scores").hidden = preview;
  for (const [id, mode] of [
    ["gridBtn", "grid"],
    ["listBtn", "list"],
    ["momentsBtn", "moments"],
  ]) {
    $(id).classList.toggle("selected", galleryView === mode);
    $(id).setAttribute("aria-pressed", String(galleryView === mode));
  }
  const panel = $("moments");
  panel.replaceChildren();
  if (!preview) return;
  if (!record?.ids.length) {
    panel.append(el("p", "empty", "选片后可在这里预览朋友圈。"));
    return;
  }

  const post = el("article", "moments-post");
  const avatar = el("div", "moments-avatar", "我");
  avatar.setAttribute("aria-hidden", "true");
  const content = el("div", "moments-content");
  content.append(el("p", "moments-name", "我"));
  if (record.caption) content.append(el("p", "moments-caption", record.caption));
  const cells = el("div", "moments-grid");
  const ids = record.ids.slice(0, 9);
  cells.dataset.count = String(ids.length);
  ids.forEach((uid, i) => {
    const photo = button("", () => photoModal(uid, i), "moments-photo");
    photo.setAttribute("aria-label", "查看第 " + (i + 1) + " 张照片");
    photo.append(image(uid));
    cells.append(photo);
  });
  content.append(cells);
  const footer = el("div", "moments-footer");
  footer.append(el("span", "", "刚刚"), el("span", "moments-more", "··"));
  footer.lastChild.setAttribute("aria-hidden", "true");
  content.append(footer);
  if (record.ids.length > ids.length)
    content.append(
      el(
        "p",
        "moments-extra",
        "单条预览展示前 9 张，另有 " + (record.ids.length - 9) + " 张可在网格中查看。",
      ),
    );
  post.append(avatar, content);
  panel.append(post);
}

function draw() {
  photos = new Map(data.photos.map((p) => [p.id, p]));
  record = data.current;
  $("album").replaceChildren(
    ...data.albums.map(
      (k) =>
        new Option(
          k === "main"
            ? "本地相册"
            : data.folderNames?.[k] ||
                "导入 · " + k.slice(4, 8) + " " + k.slice(9, 11) + ":" + k.slice(11, 13),
          k,
          false,
          k === key,
        ),
    ),
  );
  $("count").textContent = data.photos.length + " 张";
  $("chosen").textContent = (record?.ids.length || 0) + " 张";
  $("photos").replaceChildren(
    ...(record?.ids.map((id, i) => tile(id, i)) || [
      el(
        "div",
        "empty",
        data.photos.length ? "在右侧输入要求，开始选片。" : "导入照片，创建你的第一组作品。",
      ),
    ]),
  );
  drawGalleryView();
  drawConversation(data.status);
  $("caption").textContent = record?.caption || "选好照片后，可以在这里生成配文。";
  $("source").textContent = record?.caption
    ? (record.source === "writer" ? "模型配文" : "本地短句") + " · " + record.caption.length + " 字"
    : "尚未生成";
  $("copy").disabled = !record?.caption;
  $("rewrite").lastChild.textContent = record?.caption ? "换一版" : "生成配文";
  $("suggestions").replaceChildren(
    ...["换一组", "按评分排序", "为什么选这几张"].map((q) => button(q, () => run(q))),
  );
  view(tab);
}
const activityLabels = {
  plan: "理解需求",
  scan: "按元数据预筛",
  assess: "读取缓存与分析照片",
  select: "校验约束并选片",
  reuse: "核对上轮入选照片",
  arrange: "整理顺序与描述",
  write: "准备配文",
  render: "导出成品",
};
function drawConversation(status = {}) {
  const box = $("dialogue");
  const open = new Set([...box.querySelectorAll("details[open]")].map((node) => node.dataset.id));
  const top = box.scrollTop;
  const nearEnd = box.scrollHeight - top - box.clientHeight < 48;
  box.replaceChildren();
  const turns = fresh ? [] : data?.conversation || [];
  const indexed = data?.album_activity;
  if (indexed?.assistant) appendTurn({ ...indexed, id: "album", user: "" });
  for (const turn of turns) appendTurn(turn);
  if (status.busy || status.error) {
    const steps = status.steps || [];
    appendTurn({
      id: "running",
      user: status.query,
      status: status.error ? "blocked" : "running",
      assistant: status.msg,
      activity: steps,
      trace: [],
      context: status.context,
    });
  }
  if (!box.children.length && record && !fresh) {
    appendTurn({
      id: record.version,
      user: record.query,
      assistant: "当前作品含 " + record.ids.length + " 张照片。",
      preferences: record.preferences,
      notes: record.notes,
      status: "ok",
    });
  }
  if (fresh || !box.children.length)
    box.append(
      el(
        "p",
        "conversation-hint",
        fresh ? "下一条会开始新对话。" : "描述你希望看到的照片，或从已有作品继续调整。",
      ),
    );
  box.scrollTop = nearEnd ? box.scrollHeight : top;

  function appendTurn(turn) {
    const article = el("article", "conversation-turn");
    if (turn.user) article.append(el("div", "bubble", turn.user));
    const reply = el(
      "div",
      "reply " + (["blocked", "clarify"].includes(turn.status) ? "reply-attention" : ""),
    );
    reply.append(icon("spark", 19), el("div", "reply-text", turn.assistant));
    article.append(reply);
    for (const pref of turn.preferences || [])
      article.append(
        el(
          "p",
          "details",
          (pref.met ? "✓ " : "○ ") + pref.term + " · " + pref.hits + " 张，" + pref.explanation,
        ),
      );
    const trace = turn.trace || [];
    const elapsed = new Map(trace.map((step) => [activityLabels[step.node] || step.node, step.seconds]));
    const steps = [...new Set([...(turn.activity || []), ...elapsed.keys()])];
    if (steps.length || turn.notes?.length || turn.plan) {
      const details = el("details", "details");
      details.dataset.id = turn.id;
      details.open = turn.status === "running" || turn.status === "preview" || open.has(turn.id);
      details.append(el("summary", "", turn.plan ? "查看计划与运行步骤" : "查看运行步骤"));
      const ordered = el("ol", "activity");
      for (const step of steps) {
        const seconds = elapsed.get(step);
        ordered.append(
          el("li", "", seconds === undefined ? step : step + " · " + seconds.toFixed(2) + " 秒"),
        );
      }
      details.append(ordered);
      for (const note of turn.notes || []) details.append(el("p", "", note));
      if (turn.plan) details.append(el("pre", "", JSON.stringify(turn.plan, null, 2)));
      article.append(details);
    }
    if (turn.context?.query) {
      const details = el("details", "details");
      details.dataset.id = turn.id + "-context";
      details.open = open.has(details.dataset.id);
      details.append(
        el("summary", "", "查看规划上下文"),
        el("pre", "", JSON.stringify(turn.context, null, 2)),
      );
      article.append(details);
    }
    box.append(article);
  }
}
function view(name) {
  tab = name;
  document
    .querySelectorAll("[data-tab]")
    .forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  $("work").hidden = tab !== "work";
  $("other").hidden = tab === "work";
  $("other").replaceChildren();
  $("undo").hidden = $("export").hidden = tab !== "work";
  if (tab === "album") {
    $("other").append(el("h1", "", "全部照片"));
    const grid = el("div", "grid");
    grid.append(...data.photos.map((p) => tile(p.id)));
    $("other").append(grid);
  } else if (tab === "history") {
    $("other").append(el("h1", "", "历史记录"));
    if (!data.history.length) $("other").append(el("div", "empty", "暂无记录"));
    for (const h of data.history) {
      const item = el("article", "history"),
        desc = el("div");
      desc.append(
        el("small", "", fmtVersion(h.version) + " · " + h.count + " 张"),
        el("p", "", h.query),
      );
      item.onclick = async () => {
        try {
          showResult(await api("history/" + key + "/" + h.version));
        } catch (e) {
          error(e);
        }
      };
      item.append(
        image(h.cover),
        desc,
        el("div", "push"),
        button("查看版本", () => item.click(), "plain", "eye"),
      );
      $("other").append(item);
    }
  }
}
function showResult(r) {
  const nodes = [];
  if (r.post) {
    const url = "/post/" + key + "/" + r.version,
      im = el("img", "large");
    im.src = url;
    im.alt = "成品";
    const a = el("a", "btn", "保存 PNG");
    a.download = "PhotoCurator-" + r.version + ".png";
    a.href = url;
    a.prepend(icon("download"));
    nodes.push(im, el("p", "", r.caption), el("p"));
    nodes.at(-1).append(a);
  } else {
    const g = el("div", "grid");
    g.append(...r.ids.map((id, i) => tile(id, i, r)));
    nodes.push(g);
    if (r === record) nodes.push(button("生成配文并排版", () => run("生成配文"), "strong"));
  }
  modal("作品预览 · " + r.ids.length + " 张", ...nodes);
}
async function load() {
  data = await api("state/" + key);
  history.replaceState(null, "", key.startsWith("dir_") ? "/?album=" + key : "/");
  draw();
  notice("", data.status.busy);
  if (data.status.busy) await poll();
  else if (key.startsWith("dir_") && !data.photos.length && !data.status.msg && !data.status.plan)
    await job("index");
}
async function poll() {
  let s;
  do {
    await new Promise((res) => setTimeout(res, 550));
    s = await api("progress/" + key);
    drawConversation(s);
    notice("", s.busy);
  } while (s.busy);
  await load();
}
async function job(kind, query = "") {
  if (busy) return;
  $("modal").close();
  drawConversation({ busy: true, msg: "正在提交…", query });
  notice("", true);
  try {
    await api("job", { kind, query, key, online, fresh });
    if (kind === "preview") view("work");
    if (kind === "run") {
      fresh = false;
      $("query").value = "";
      view("work");
    }
    await poll();
  } catch (e) {
    error(e);
  }
}
function run(q) {
  if (!q.trim()) return $("query").focus();
  return job("run", q);
}
$("send").onclick = () => run($("query").value);
$("configure").onclick = () => {
  const form = el("div", "filters"),
    level = el("select"),
    term = el("input"),
    n = el("input");
  level.setAttribute("aria-label", "优先级");
  term.setAttribute("aria-label", "题材");
  n.setAttribute("aria-label", "期望数量");
  for (const label of ["最好", "可选", "尽量避开", "至少", "排除"]) level.add(new Option(label, label));
  const tags = ["樱花", "人物", "饮品", "食物", "建筑", "动物", "街景", "风景"];
  const options = el("datalist");
  options.id = "tagOptions";
  term.setAttribute("list", options.id);
  term.maxLength = 18;
  term.placeholder = "输入题材";
  term.value = "樱花";
  n.type = "number";
  n.min = "1";
  n.max = "99";
  n.value = "1";
  const hint = el("small"),
    warn = el("p", "warning");
  function change() {
    const hard = ["至少", "排除"].includes(level.value);
    options.replaceChildren(
      ...(hard ? tags : [...tags, "夜樱", "白天樱花", "猫", "咖啡", "小鹿", "电车"]).map(
        (x) => new Option(x, x),
      ),
    );
    n.disabled = ["尽量避开", "排除"].includes(level.value);
    hint.textContent = hard
      ? "硬条件仅支持 " + tags.join("、") + "。无法确认的照片不能满足硬条件。"
      : "偏好按已有视觉记录计算。没有匹配也能继续选片。";
  }
  level.onchange = change;
  change();
  form.append(level, n, term, options);
  const add = button(
    "加入选片要求",
    () => {
      const word = term.value.trim();
      if (
        !word ||
        (!n.disabled && (!n.value || !n.checkValidity())) ||
        (["至少", "排除"].includes(level.value) && !tags.includes(word))
      ) {
        warn.textContent = "请检查题材与数量";
        return;
      }
      const q = $("query"),
        base = q.value.trim() || (!record || fresh ? "选6张评分最高的" : "");
      q.value = base + (base ? "，" : "") + level.value + (n.disabled ? "" : n.value + "张") + word;
      $("modal").close();
      q.focus();
    },
    "strong",
  );
  modal("添加选片条件", form, hint, warn, add);
};
$("query").onkeydown = (e) => {
  if (e.key === "Enter" && !e.isComposing && !e.shiftKey) {
    e.preventDefault();
    run(e.target.value);
  }
};
$("preview").onclick = () =>
  $("query").value.trim() ? job("preview", $("query").value) : $("query").focus();
$("reset").onclick = () => {
  fresh = true;
  draw();
  $("query").value = "";
  $("query").focus();
  toast("下一条选片要求将开启新任务");
};
$("undo").onclick = () => run("撤销");
$("scores").onclick = () => document.body.classList.toggle("hideScores");
$("export").onclick = () => showResult(record);
$("refresh").onclick = () => job("index");
$("rewrite").onclick = () => run(record?.caption ? "重写文案" : "生成配文");
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(record.caption);
    toast("配文已复制");
  } catch {
    toast("请手动选择文字复制");
  }
};
for (const [id, mode] of [
  ["gridBtn", "grid"],
  ["listBtn", "list"],
  ["momentsBtn", "moments"],
]) {
  $(id).onclick = () => {
    galleryView = mode;
    localStorage.setItem("pcGalleryView", mode);
    drawGalleryView();
  };
}
document.querySelectorAll("[data-tab]").forEach((b) => (b.onclick = () => view(b.dataset.tab)));
function setMode(v) {
  online = v;
  $("mode").classList.toggle("online", v);
  $("mode").replaceChildren(el("i"), v ? "在线模式" : "本地模式");
}
$("mode").onclick = () => {
  if (online) return setMode(false);
  modal(
    "启用在线处理？",
    el(
      "p",
      "",
      "复杂需求、照片缩略图和配文素材可能发送到项目配置的第三方接口并计费。当前相册如已要求仅本地处理，请先点新任务。",
    ),
    button(
      "启用在线模式",
      () => {
        setMode(true);
        $("modal").close();
      },
      "strong",
    ),
  );
};
$("album").onchange = async (e) => {
  key = e.target.value;
  localStorage.setItem("pcAlbum", key);
  fresh = false;
  setMode(false);
  try {
    await load();
  } catch (err) {
    error(err);
  }
};
$("import").onclick = () => $("files").click();
$("files").onchange = async (e) => {
  const batch = [...e.target.files];
  if (!batch.length) return;
  e.target.value = "";
  setMode(false);
  try {
    notice("正在创建本地相册", true);
    const dest = await api("create", {});
    let failed = 0;
    let firstError = "";
    for (const [i, file] of batch.entries()) {
      notice("本地导入 " + (i + 1) + " / " + batch.length, true);
      try {
        await api("upload/" + dest.key, file);
      } catch (err) {
        failed++;
        firstError ||= file.name + " · " + err.message;
      }
    }
    key = dest.key;
    localStorage.setItem("pcAlbum", key);
    fresh = false;
    tab = "work";
    notice();
    await job("index");
    if (failed) notice(failed + " 张导入失败，首项为 " + firstError);
  } catch (err) {
    error(err);
  }
};
load().catch(async (e) => {
  if (key === "main") return error(e);
  key = "main";
  localStorage.removeItem("pcAlbum");
  await load().catch(error);
});
