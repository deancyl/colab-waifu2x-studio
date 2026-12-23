(() => {
  "use strict";

  const state = {
    accounts: [],
    selectedAccounts: new Set(),
    computeMode: "free", // "free" | "pro" (hard isolation)
    activePreset: "general_4x",
    logHumanMode: true,
    logAutoScroll: true,
    renderedLogJobId: null,
    renderedLogSeq: 0,
    driveUrls: { tos: "", enable: "" },
    models: [],
    archProfiles: {},
    queuedFiles: [], // { id, file, url, width, height }
    activeJobId: null,
    activeJob: null,
    selectedOutputIdx: 0,
    compare: {
      mode: "split", // "split" | "side" | "hold"
      zoom: 1,
      panX: 0,
      panY: 0,
      splitPct: 50,
      natW: 0,
      natH: 0,
      isFit: true,
      holdingBefore: false,
      activeUrl: "",
    },
    pollTimer: null,
    oauthFlowId: null,
    cropCtx: null,
  };

  const SCENARIO_PRESETS = {
    general_4x: {
      model: "4xNomosWebPhoto_RealPLKSR",
      device: "auto_t4",
      scale: "",
      face_restore: "none",
      denoise: false,
      badges: [
        { text: "✨ 默认均衡推荐", cls: "pill-ok" },
        { text: "CPU / T4 均流畅", cls: "pill-info" },
        { text: "原生 4x 细节自然", cls: "pill-muted" },
      ],
    },
    anime_fast: {
      model: "realesr-animevideov3",
      device: "auto_t4",
      scale: "",
      face_restore: "none",
      denoise: false,
      badges: [
        { text: "⚡ 秒级极速", cls: "pill-ok" },
        { text: "动漫/插画线条锐利", cls: "pill-info" },
        { text: "免费 CPU 也飞快", cls: "pill-muted" },
      ],
    },
    portrait_fix: {
      model: "4x-UltraSharp",
      device: "auto_t4",
      scale: "",
      face_restore: "gfpgan",
      denoise: false,
      badges: [
        { text: "👤 零 basicsr 人像精修", cls: "pill-ok" },
        { text: "YuNet 5点对齐", cls: "pill-info" },
        { text: "老照片/人像清晰", cls: "pill-muted" },
      ],
    },
    blur_seedvr2: {
      model: "seedvr2_3b_q4",
      device: "auto_t4",
      scale: "",
      face_restore: "none",
      denoise: false,
      badges: [
        { text: "🧠 单步扩散脑补", cls: "pill-info" },
        { text: "⚠️ 需 T4 GPU（不走免费 CPU）", cls: "pill-warn" },
        { text: "建议先裁剪主体", cls: "pill-muted" },
      ],
    },
  };

  function showConfirmModal(title, body, okText = "确认继续") {
    return new Promise((resolve) => {
      const dlg = $("confirmDialog");
      if (!dlg || typeof dlg.showModal !== "function") {
        resolve(window.confirm(`${title}\n\n${body}`));
        return;
      }
      $("confirmTitle").textContent = title;
      $("confirmBody").textContent = body;
      $("btnConfirmOk").textContent = okText;
      const cleanup = (ans) => {
        $("btnConfirmCancel").onclick = null;
        $("btnConfirmOk").onclick = null;
        dlg.oncancel = null;
        if (dlg.open) dlg.close();
        resolve(ans);
      };
      $("btnConfirmCancel").onclick = () => cleanup(false);
      $("btnConfirmOk").onclick = () => cleanup(true);
      dlg.oncancel = (e) => {
        e.preventDefault();
        cleanup(false);
      };
      dlg.showModal();
      $("btnConfirmCancel").focus();
    });
  }

  function renderPresetBadges(presetKey) {
    const box = $("presetBadges");
    if (!box) return;
    const p = SCENARIO_PRESETS[presetKey];
    if (!p) {
      box.innerHTML = `<span class="pill pill-muted">⚙️ 已手动选择进阶模型</span>`;
      return;
    }
    box.innerHTML = p.badges
      .map((b) => `<span class="pill ${b.cls}">${escapeHtml(b.text)}</span>`)
      .join("");
  }

  function applyScenarioPreset(presetKey) {
    const p = SCENARIO_PRESETS[presetKey];
    if (!p) return;
    state.activePreset = presetKey;
    document.querySelectorAll(".preset-card").forEach((el) => {
      el.classList.toggle("active", el.dataset.preset === presetKey);
    });
    const selModel = $("selModel");
    if (selModel && Array.from(selModel.options).some((o) => o.value === p.model)) {
      selModel.value = p.model;
    }
    if ($("selDevice")) $("selDevice").value = p.device;
    if ($("selScale")) $("selScale").value = p.scale;
    if ($("selFaceRestore")) {
      $("selFaceRestore").value = p.face_restore;
      if ($("faceFidelityWrap")) $("faceFidelityWrap").hidden = p.face_restore === "none";
    }
    if ($("chkDenoise")) $("chkDenoise").checked = Boolean(p.denoise);
    renderPresetBadges(presetKey);
    updateModelDesc();
    updateRunSummary();
  }

  function translateLogLineHuman(line) {
    let s = String(line || "");
    if (!state.logHumanMode) return s;
    if (s.includes("503") || s.includes("HTTP_503")) return s.replace(/HTTP_503|Service Unavailable \(503\)/gi, "Colab 免费 GPU 暂时满载");
    if (s.includes("RemoteDisconnected") || s.includes("ProxyError")) return `${s}（提示：本地代理闪断，系统会自动重建连接重试）`;
    if (s.includes("Connection was lost")) return `${s}（提示：云端连接短暂抖动，系统会自动重连续跑）`;
    return s;
  }

  function renderJobLogs(job) {
    const container = $("jobLogs");
    if (!container) return;
    const logs = Array.isArray(job.logs) ? job.logs : [];
    const curSeq = job.log_seq != null ? Number(job.log_seq) : logs.length;
    const sameJob = state.renderedLogJobId === job.job_id;
    let resetAll = !sameJob || curSeq < state.renderedLogSeq;
    let delta = resetAll ? logs.length : curSeq - state.renderedLogSeq;

    if (!resetAll && delta === 0) return;
    if (!resetAll && delta >= logs.length) {
      resetAll = true;
      delta = logs.length;
    }

    const sel = window.getSelection ? window.getSelection() : null;
    const hasSelectionInLogs = Boolean(sel && !sel.isCollapsed && container.contains(sel.anchorNode));
    const nearBottom = container.scrollHeight - container.scrollTop - container.clientHeight < 36;

    if (resetAll) {
      container.replaceChildren();
      state.renderedLogJobId = job.job_id;
    }

    const startIdx = Math.max(0, logs.length - delta);
    const frag = document.createDocumentFragment();
    for (let i = startIdx; i < logs.length; i++) {
      const div = document.createElement("div");
      div.className = "log-line";
      div.textContent = translateLogLineHuman(logs[i]);
      frag.appendChild(div);
    }
    container.appendChild(frag);
    while (container.childElementCount > 250) {
      container.removeChild(container.firstElementChild);
    }
    state.renderedLogSeq = curSeq;

    if (state.logAutoScroll && !hasSelectionInLogs && nearBottom) {
      container.scrollTop = container.scrollHeight;
    }
  }

  const $ = (id) => document.getElementById(id);

  function fmtBytes(n) {
    if (!n || n < 1024) return `${n || 0} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  async function apiJson(url, opts = {}) {
    const resp = await fetch(url, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
    }
    return data;
  }

  // ---------- Health & Models ----------
  async function loadHealth() {
    const pill = $("healthPill");
    try {
      const h = await apiJson("/api/health");
      if (h.ok && h.bridge && h.bridge.ok) {
        pill.className = "pill pill-ok";
        pill.textContent = `本地服务就绪 · 端口 ${h.port}`;
      } else {
        pill.className = "pill pill-warn";
        pill.textContent = "colab-bridge 未就绪";
      }
      const cliBanner = $("cliUpgradeBanner");
      if (cliBanner) {
        if (h.colab_cli_outdated) {
          if ($("cliVerText")) $("cliVerText").textContent = `google-colab-cli ${h.colab_cli_version || ""}`;
          cliBanner.hidden = false;
        } else {
          cliBanner.hidden = true;
        }
      }
    } catch (e) {
      pill.className = "pill pill-err";
      pill.textContent = "服务连接异常";
    }
  }

  async function loadModels() {
    const sel = $("selModel");
    try {
      const data = await apiJson("/api/models");
      state.models = data.models || [];
      state.archProfiles = data.arch_profiles || {};
      const tierMap = { fast: "⚡极速", balanced: "🚀均衡", medium: "⚖️中等", slow: "🐢旗舰", generative: "🌌单步扩散" };
      const groups = new Map();
      for (const m of state.models) {
        const g = m.group || "其他模型";
        if (!groups.has(g)) groups.set(g, []);
        groups.get(g).push(m);
      }
      sel.innerHTML = Array.from(groups.entries())
        .map(([gName, items]) =>
          `<optgroup label="${escapeHtml(gName)}">` +
          items
            .map((m) => `<option value="${escapeHtml(m.key)}">[${tierMap[m.cpu_tier] || ""}] ${escapeHtml(m.name)}</option>`)
            .join("") +
          `</optgroup>`
        )
        .join("");
      applyScenarioPreset(state.activePreset || "general_4x");
    } catch (e) {
      sel.innerHTML = `<option value="realesr-animevideov3">realesr-animevideov3</option>`;
      $("modelDesc").textContent = `加载模型清单失败: ${e.message}`;
    }
  }

  function updateModelDesc() {
    const key = $("selModel").value;
    const m = state.models.find((x) => x.key === key);
    if (!m) {
      $("modelDesc").textContent = "";
      $("modelStrategy").textContent = "";
      return;
    }
    $("modelDesc").innerHTML =
      `架构：<b>${escapeHtml(m.arch)}</b> · 原生 <b>${m.scale}x</b> — ${escapeHtml(m.description || "")}`;

    const fam = m.family || "fast_conv";
    const prof = state.archProfiles[fam];
    if (prof) {
      if (fam === "generative_seedvr2") {
        $("modelStrategy").innerHTML =
          `<b>专属调度 (${escapeHtml(prof.label)})：</b><br>` +
          `• T4 GPU：自动开启 <code>VAE Tiling (512)</code> + <code>BlockSwap (20层)</code> + <code>SDPA</code> + <code>LAB 色彩保真</code><br>` +
          `• CPU：需 ≥24GB 内存（免费 12.7GB 自动防爆拦截）；强烈建议先点缩略图 <b>✂️ 裁剪</b> 主体`;
      } else {
        const c = prof.cpu || {};
        const g = prof.cuda || {};
        const cpuJit = c.use_jit ? "TorchScript 融合" : "原生窗口安全";
        const gpuPrec = g.precision === "fp16_autocast" ? "安全 Autocast FP16" : "FP16 + NHWC TensorCore";
        $("modelStrategy").innerHTML =
          `<b>专属优化 (${escapeHtml(prof.label)})：</b><br>` +
          `• Colab CPU：Tile <code>${c.tile_size || 256}</code> / Pad <code>${c.tile_pad || 8}</code> · ${cpuJit}<br>` +
          `• NVIDIA T4：Tile <code>${g.tile_size || 512}</code>×<code>${g.tile_batch || 2}批</code> / Pad <code>${g.tile_pad || 16}</code> · ${gpuPrec}`;
      }
    } else {
      $("modelStrategy").textContent = "";
    }
  }

  function resetDriveStatusHint() {
    state.driveUrls = { tos: "", enable: "" };
    if ($("driveStatusText")) {
      $("driveStatusText").textContent = "点击「检测状态」核验当前主账号是否已同意 Google Cloud 条款并启用 Drive API。";
    }
    if ($("driveActionRow")) $("driveActionRow").hidden = true;
    if ($("btnDriveOpenTos")) $("btnDriveOpenTos").hidden = true;
    if ($("btnDriveOpenApi")) $("btnDriveOpenApi").hidden = true;
  }

  // ---------- Accounts ----------
  async function loadAccounts(refresh = false) {
    const box = $("accountsList");
    if (state.accounts.length === 0) {
      box.innerHTML = `<div class="empty-tip">${refresh ? "正在从 Google Colab 同步实时额度与运行时..." : "正在读取已登录账号..."}</div>`;
    }
    try {
      const data = await apiJson(`/api/accounts?refresh=${refresh ? "true" : "false"}`);
      state.accounts = data.accounts || [];
      const visible = getVisibleAccounts();
      const allowedNames = new Set(visible.map((a) => a.account));
      for (const n of Array.from(state.selectedAccounts)) {
        if (!allowedNames.has(n)) state.selectedAccounts.delete(n);
      }
      if (state.selectedAccounts.size === 0 && visible.length > 0) {
        state.selectedAccounts.add(visible[0].account);
      }
      renderAccounts();
      updateRunSummary();
    } catch (e) {
      box.innerHTML = `<div class="empty-tip">读取账号失败：${escapeHtml(e.message)}</div>`;
    }
  }

  function getVisibleAccounts() {
    return state.accounts.filter((a) => (state.computeMode === "pro" ? a.tier === "pro" : a.tier === "free"));
  }

  function setComputeMode(mode) {
    state.computeMode = mode === "pro" ? "pro" : "free";
    if ($("tabModeFree")) $("tabModeFree").classList.toggle("active", state.computeMode === "free");
    if ($("tabModePro")) $("tabModePro").classList.toggle("active", state.computeMode === "pro");
    if ($("accountModeHint")) {
      $("accountModeHint").textContent =
        state.computeMode === "free"
          ? "免费模式仅展示并允许勾选 Free 账号（零 CCU 消耗），杜绝误扣 Pro 额度；勾选 2 个以上自动多号并发加速。"
          : "⚡ Pro 付费模式：仅展示 Pro 账号，任务完成立即销毁止费。注意 A100 可能随机分配 40GB/80GB（消耗速率不同）。";
    }
    const allowed = new Set(getVisibleAccounts().map((a) => a.account));
    for (const name of Array.from(state.selectedAccounts)) {
      if (!allowed.has(name)) state.selectedAccounts.delete(name);
    }
    if (state.selectedAccounts.size === 0) {
      const first = getVisibleAccounts()[0];
      if (first) state.selectedAccounts.add(first.account);
    }
    renderAccounts();
    resetDriveStatusHint();
    updateRunSummary();
  }

  function renderAccounts() {
    const box = $("accountsList");
    if (!state.accounts.length) {
      box.innerHTML = `<div class="empty-tip">尚未绑定任何 Google Colab 账号，请点击右上角「+ 绑定新账号」。</div>`;
      return;
    }
    const visible = getVisibleAccounts();
    if (!visible.length) {
      box.innerHTML = `<div class="empty-tip">当前「${state.computeMode === "pro" ? "Pro 付费" : "免费"}模式」下暂无账号，可切换上方模式标签或点「+ 绑定新账号」。</div>`;
      return;
    }
    box.innerHTML = "";
    for (const acc of visible) {
      const checked = state.selectedAccounts.has(acc.account);
      const isFree = acc.tier === "free";
      const rts = acc.active_runtimes || [];
      const card = document.createElement("div");
      card.className = `account-card ${checked ? "selected" : ""}`;

      const tierBadge = isFree
        ? `<span class="pill pill-ok">FREE · 0 CCU</span>`
        : `<span class="pill pill-warn">PRO · ${Number(acc.ccu_balance || 0).toFixed(1)} CCU</span>`;
      const warmBadge = acc.has_warm_waifu2x
        ? `<span class="pill pill-info">热实例就绪</span>`
        : rts.length
          ? `<span class="pill pill-muted">${rts.length} 个运行时</span>`
          : "";
      const elig = Array.isArray(acc.eligible_gpus) && acc.eligible_gpus.length
        ? `<span class="pill pill-muted">可申: ${escapeHtml(acc.eligible_gpus.slice(0, 3).join("/"))}</span>`
        : "";

      card.innerHTML = `
        <label class="account-left">
          <input type="checkbox" ${checked ? "checked" : ""}>
          <div>
            <div class="account-name">${escapeHtml(acc.account)}</div>
            <div class="muted" style="margin:0;">${escapeHtml(acc.email || acc.label || "")}</div>
            <div class="account-meta">${tierBadge}${warmBadge}${elig}</div>
          </div>
        </label>
        <div class="account-actions">
          ${rts.length ? `<button class="btn btn-ghost btn-sm btn-stop-rt" type="button">释放</button>` : ""}
          <button class="btn btn-ghost btn-sm btn-unbind-acc" type="button" title="从本机移除该账号凭据">解绑</button>
        </div>
      `;

      const cb = card.querySelector('input[type="checkbox"]');
      cb.addEventListener("change", () => {
        if (cb.checked) state.selectedAccounts.add(acc.account);
        else state.selectedAccounts.delete(acc.account);
        card.classList.toggle("selected", cb.checked);
        resetDriveStatusHint();
        updateRunSummary();
      });

      const stopBtn = card.querySelector(".btn-stop-rt");
      if (stopBtn) {
        stopBtn.addEventListener("click", async () => {
          stopBtn.disabled = true;
          stopBtn.textContent = "释放中...";
          try {
            await apiJson("/api/runtimes/stop", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ account: acc.account, stop_all_for_account: true }),
            });
            await loadAccounts(true);
          } catch (e) {
            alert(`释放运行时失败: ${e.message}`);
            stopBtn.disabled = false;
            stopBtn.textContent = "释放";
          }
        });
      }

      const unbindBtn = card.querySelector(".btn-unbind-acc");
      if (unbindBtn) {
        unbindBtn.addEventListener("click", async () => {
          const ok = await showConfirmModal(
            "确认解绑账号",
            `确定要从本机移除 Colab 账号「${acc.account}」的 OAuth 凭据吗？（不会删除 Google 账号本身，随时可重新绑定）`,
            "确认解绑"
          );
          if (!ok) return;
          unbindBtn.disabled = true;
          try {
            await apiJson(`/api/accounts/${encodeURIComponent(acc.account)}`, { method: "DELETE" });
            state.selectedAccounts.delete(acc.account);
            await loadAccounts(false);
          } catch (e) {
            alert(`解绑账号失败: ${e.message}`);
            unbindBtn.disabled = false;
          }
        });
      }
      box.appendChild(card);
    }
  }

  // ---------- Local File Queue ----------
  function addLocalFiles(fileList) {
    const validExts = new Set([".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"]);
    for (const file of Array.from(fileList || [])) {
      const dot = file.name.lastIndexOf(".");
      const ext = dot >= 0 ? file.name.slice(dot).toLowerCase() : "";
      if (!validExts.has(ext)) continue;
      const url = URL.createObjectURL(file);
      const item = { id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`, file, url, width: 0, height: 0 };
      state.queuedFiles.push(item);

      const probe = new Image();
      probe.onload = () => {
        item.width = probe.naturalWidth;
        item.height = probe.naturalHeight;
        renderQueue();
      };
      probe.src = url;
    }
    renderQueue();
    updateRunSummary();
  }

  function clearQueue() {
    for (const it of state.queuedFiles) {
      URL.revokeObjectURL(it.url);
    }
    state.queuedFiles = [];
    renderQueue();
    updateRunSummary();
  }

  function renderQueue() {
    const grid = $("thumbGrid");
    const totalBytes = state.queuedFiles.reduce((s, it) => s + (it.file.size || 0), 0);
    $("queueStats").textContent = state.queuedFiles.length
      ? `已选 ${state.queuedFiles.length} 张 · 共 ${fmtBytes(totalBytes)}`
      : "未选择图片";

    grid.innerHTML = "";
    for (const it of state.queuedFiles) {
      const card = document.createElement("div");
      card.className = "thumb-card";
      const dim = it.width ? `${it.width}×${it.height}` : "...";
      card.innerHTML = `
        <img src="${it.url}" alt="${escapeHtml(it.file.name)}">
        <button class="thumb-crop" type="button" title="先裁剪主体再超分，省90%算力">✂️ 裁剪</button>
        <button class="thumb-remove" type="button" title="移除">×</button>
        <div class="thumb-meta">
          <div class="thumb-name" title="${escapeHtml(it.file.name)}">${escapeHtml(it.file.name)}</div>
          <div class="thumb-size">${dim} · ${fmtBytes(it.file.size)}</div>
        </div>
      `;
      card.querySelector(".thumb-crop").addEventListener("click", () => openCropDialog(it));
      card.querySelector(".thumb-remove").addEventListener("click", () => {
        URL.revokeObjectURL(it.url);
        state.queuedFiles = state.queuedFiles.filter((x) => x.id !== it.id);
        renderQueue();
        updateRunSummary();
      });
      grid.appendChild(card);
    }
  }

  function updateRunSummary() {
    const nImgs = state.queuedFiles.length;
    const nAcc = state.selectedAccounts.size;
    const devVal = $("selDevice").value;
    const devMap = { auto_t4: "智能优先 T4 GPU → CPU", t4: "GPU T4 (FP16批处理)", cpu: "纯 CPU (优化)" };
    const dev = devMap[devVal] || "智能优先 T4 GPU";
    const shardMode = $("selTileSharding") ? $("selTileSharding").value : "auto";
    const modelVal = ($("selModel").value || "").toLowerCase();
    const isSeed = modelVal.includes("seedvr2");
    if ($("wrapWaitT4")) {
      $("wrapWaitT4").hidden = !(devVal === "t4" || (isSeed && devVal !== "cpu"));
    }
    const btn = $("btnStartJob");

    if (!nImgs || !nAcc) {
      $("runSummary").textContent = !nImgs ? "请先拖入或选择至少 1 张本地图片" : "请在左侧勾选至少 1 个 Colab 账号";
      btn.disabled = true;
      return;
    }
    const usedAcc = Math.min(nImgs, nAcc);
    if (isSeed) {
      if (devVal === "cpu") {
        $("runSummary").textContent =
          `⚠️ SeedVR2 3B 为整图单步扩散，不支持纯 CPU 多账号拆块且免费 12.7GB CPU 会触发内存拦截 → 建议切「智能优先 T4」让已选 ${nAcc} 号并发抢 T4，或改选 HAT / DAT / UltraSharp。`;
      } else if (nAcc >= 2 && nImgs < nAcc && shardMode !== "off") {
        $("runSummary").textContent =
          `共 ${nImgs} 张图片 · 已选 ${nAcc} 个账号 → 🏆 SeedVR2 多账号 T4 并发竞速（${nAcc} 号同时抢 T4，任一抢到立即接管，命中率 ×${nAcc}）`;
      } else {
        $("runSummary").textContent = `共 ${nImgs} 张图片 → SeedVR2 将分配给 ${usedAcc} 个账号执行（${dev}）`;
      }
    } else if (nAcc >= 2 && shardMode !== "off" && (shardMode === "on" || nImgs < nAcc)) {
      const modeDesc =
        devVal === "cpu"
          ? `纯 CPU 动态 Tile 拆块并行（${nAcc} 账号协同，掉线自动接手 + 单图续传）`
          : `方案 C：${nAcc} 账号并行抢 T4（任一抢到秒出），全 503 自动联合 CPU 动态拆块`;
      $("runSummary").textContent = `共 ${nImgs} 张图片 · 已选 ${nAcc} 个账号 → ⚡ ${modeDesc}`;
    } else {
      $("runSummary").textContent =
        usedAcc > 1
          ? `共 ${nImgs} 张图片 → 将自动分片给 ${usedAcc} 个 Colab 账号并行跑（${dev}）`
          : `共 ${nImgs} 张图片 → 由 ${Array.from(state.selectedAccounts)[0]} 执行（${dev}）`;
    }
    btn.disabled = false;
  }

  // ---------- Start / Poll Job ----------
  async function confirmJobConflicts(selected) {
    try {
      const conf = await apiJson(`/api/jobs/conflicts/check?accounts=${encodeURIComponent(selected.join(","))}`);
      if (!conf.has_active) return true;
      const overlap = conf.overlapping_accounts || [];
      if (overlap.length) {
        return await showConfirmModal(
          "检测到进行中任务且账号重叠",
          `账号 [${overlap.join(", ")}] 正在运行其他任务，强行并发容易触发 Colab 412 冲突。确定仍要继续提交吗？`,
          "仍然继续"
        );
      }
      return await showConfirmModal(
        "检测到后台有进行中任务",
        `当前已有 ${conf.active_jobs.length} 个任务在运行，但所选账号完全不重叠，可安全并行运行。是否并行启动新任务？`,
        "并行启动"
      );
    } catch (_) {
      return true;
    }
  }

  async function startJob() {
    if (!state.queuedFiles.length || !state.selectedAccounts.size) return;

    const selected = Array.from(state.selectedAccounts);
    if (!(await confirmJobConflicts(selected))) return;

    const btn = $("btnStartJob");
    btn.disabled = true;
    btn.textContent = "正在提交...";

    try {
      const fd = new FormData();
      for (const it of state.queuedFiles) {
        fd.append("files", it.file, it.file.name);
      }
      const tiers = {};
      for (const acc of state.accounts) {
        if (state.selectedAccounts.has(acc.account)) {
          tiers[acc.account] = acc.tier;
        }
      }
      fd.append("accounts_json", JSON.stringify(selected));
      fd.append("account_tiers_json", JSON.stringify(tiers));
      fd.append("compute_mode", state.computeMode);
      fd.append("model", $("selModel").value);
      fd.append("model_url", $("inpModelUrl").value.trim());
      fd.append("device", $("selDevice").value);
      fd.append("out_scale", $("selScale").value);
      fd.append("tile_size", $("selTile").value);
      fd.append("tile_pad", $("selPad").value);
      fd.append("output_format", $("selFormat").value);
      fd.append("max_out_edge", $("selMaxEdge").value);
      fd.append("alpha_mode", $("selAlpha").value);
      fd.append("denoise", $("chkDenoise").checked ? "true" : "false");
      fd.append("face_restore", $("selFaceRestore").value);
      fd.append("face_fidelity", $("inpFaceFidelity").value);
      fd.append("tile_sharding", $("selTileSharding") ? $("selTileSharding").value : "auto");
      fd.append("keep_free_warm", $("chkKeepWarm").checked ? "true" : "false");
      fd.append("drive_backup", $("chkDriveBackup").checked ? "true" : "false");
      fd.append("wait_for_t4", $("chkWaitT4") && !$("wrapWaitT4").hidden && $("chkWaitT4").checked ? "true" : "false");

      const wFile = $("inpWeightFile").files && $("inpWeightFile").files[0];
      if (wFile) {
        fd.append("custom_weight", wFile, wFile.name);
      }

      const data = await apiJson("/api/jobs", { method: "POST", body: fd });
      state.activeJobId = data.job.job_id;
      renderJob(data.job);
      startPolling(data.job.job_id);
      loadHistory();
    } catch (e) {
      alert(`启动任务失败：${e.message}`);
    } finally {
      btn.textContent = "🚀 开始云端超分";
      updateRunSummary();
    }
  }

  function startPolling(jobId) {
    stopPolling();
    state.pollTimer = setInterval(async () => {
      try {
        const data = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
        renderJob(data.job);
        if (!["running", "queued", "cancelling"].includes(data.job.state)) {
          stopPolling();
          loadAccounts(false);
          loadHistory();
        }
      } catch (e) {
        console.warn("Poll error:", e);
      }
    }, 2000);
  }

  function stopPolling() {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  function renderJob(job) {
    state.activeJob = job;
    $("progressPanel").hidden = false;
    const tp = job.tile_progress;
    const tileHeader =
      job.tile_sharding_active && tp && tp.total_tiles
        ? tp.t4_winner
          ? ` · 🏆 T4 胜出接管 (${tp.t4_winner})`
          : ` · ⚡ 动态 Tile 池 ${tp.completed_tiles || 0}/${tp.total_tiles} 块` +
            (tp.eta_sec != null && job.state === "running" ? ` · 预计剩余 ${Math.round(tp.eta_sec)}s` : "")
        : "";
    $("progressTitle").textContent = `任务 ${job.job_id} (${job.completed_items}/${job.total_items} 张${tileHeader})`;

    const badge = $("jobStateBadge");
    const stateLabels = {
      running: ["运行中", "pill-info"],
      queued: ["排队中", "pill-muted"],
      cancelling: ["取消中", "pill-warn"],
      done: ["已完成", "pill-ok"],
      partial: ["部分完成 · 可续传", "pill-warn"],
      resumable: ["已保存断点 · 可续传", "pill-warn"],
      error: ["失败 · 可重试", "pill-err"],
      cancelled: ["已取消 · 可续传", "pill-muted"],
      interrupted: ["已中断 · 可续传", "pill-warn"],
    };
    const [lbl, cls] = stateLabels[job.state] || [job.state, "pill-muted"];
    badge.textContent = lbl;
    badge.className = `pill ${cls}`;

    const isRunning = ["running", "queued", "cancelling"].includes(job.state);
    const canResume = ["resumable", "partial", "error", "cancelled", "interrupted"].includes(job.state);
    $("btnCancelJob").hidden = !isRunning;
    const resumeBtn = $("btnResumeJob");
    resumeBtn.hidden = !canResume;
    resumeBtn.onclick = () => resumeJob(job.job_id);
    $("overallProgress").value = Number(job.progress_pct || 0);
    $("overallPct").textContent = `${Number(job.progress_pct || 0).toFixed(0)}%`;

    const dlZip = $("btnDownloadZip");
    if (job.bundle_url) {
      dlZip.hidden = false;
      dlZip.onclick = () => {
        window.location.href = `${job.bundle_url}?download=true`;
      };
    } else {
      dlZip.hidden = true;
    }

    const revDir = $("btnRevealJobDir");
    if (job.output_dir) {
      revDir.hidden = false;
      revDir.onclick = () => openFolder(job.output_dir);
    } else {
      revDir.hidden = true;
    }

    // Per-account shards
    const sg = $("shardsGrid");
    sg.innerHTML = "";
    const stageText = {
      waiting: "等待中",
      preparing_runtime: "准备运行时",
      racing_t4: "🏁 竞速申请 T4 GPU",
      waiting_t4_queue: "⏳ 暂无空闲 T4，低频排队中 (0 CCU)",
      uploading: "上传图片/脚本",
      starting_worker: "启动云端推理",
      setup: "安装轻量依赖",
      loading_model: "下载/加载模型",
      loading_tile_worker: "预热常驻模型",
      retrying_worker: "🔄 自动重建节点重连中",
      upscaling: "分块超分中",
      tile_computing: "⚡ 动态领块超分中",
      stitching: "🧩 本地零接缝拼接",
      face_restoring: "✨ 整图人像精修",
      downloading: "回传结果包",
      yielded_to_t4: "⚡ 已让位给 T4 节点",
      done: "已完成",
      error: "出错",
      cancelled: "已取消",
    };
    for (const [acc, st] of Object.entries(job.shards || {})) {
      const card = document.createElement("div");
      card.className = "shard-card";
      const contribInfo = st.tiles_contributed ? ` · 本节点已贡献 ${st.tiles_contributed} 块` : "";
      const tileInfo = st.total_tiles ? ` · Tile ${st.current_tile}/${st.total_tiles}` : "";
      const etaInfo = st.eta_sec != null && st.state === "running" ? ` · 剩余约 ${Math.round(st.eta_sec)}s` : "";
      const drvBadge = st.drive_folder_url
        ? ` <a class="btn-link" href="${escapeHtml(st.drive_folder_url)}" target="_blank" rel="noopener">☁️ Drive备份</a>`
        : "";
      const hwBadge = st.actual_hardware
        ? ` <span class="pill ${String(st.actual_hardware).includes("T4") && !String(st.actual_hardware).includes("降级") ? "pill-ok" : "pill-muted"}">${escapeHtml(st.actual_hardware)}</span>`
        : "";
      card.innerHTML = `
        <div class="shard-head">
          <span>${escapeHtml(acc)}${hwBadge}${drvBadge}</span>
          <span>${Number(st.progress_pct || 0).toFixed(0)}%</span>
        </div>
        <progress max="100" value="${Number(st.progress_pct || 0)}"></progress>
        <div class="muted" style="margin:0;">
          ${escapeHtml(stageText[st.stage] || st.stage || "")}${job.tile_sharding_active ? contribInfo : ` (${st.completed_items}/${st.total_items})`}${tileInfo}${etaInfo}
        </div>
        ${st.current_item ? `<div class="muted" style="margin:2px 0 0;overflow-wrap:anywhere;">当前：${escapeHtml(st.current_item)}</div>` : ""}
        ${st.error ? `<div class="shard-error">${escapeHtml(st.error)}</div>` : ""}
      `;
      sg.appendChild(card);
    }

    const anyWaitingT4 = Object.values(job.shards || {}).some((st) => st && st.stage === "waiting_t4_queue");
    const isSeedJob = String((job.options || {}).model || "").toLowerCase().includes("seedvr2");
    if ($("btnRetryT4Now")) $("btnRetryT4Now").hidden = !(anyWaitingT4 && job.state === "running");
    if ($("btnFallbackCpu")) $("btnFallbackCpu").hidden = !(anyWaitingT4 && job.state === "running" && !isSeedJob);

    renderJobLogs(job);

    // Render Before/After Compare if outputs exist
    const outs = job.outputs || [];
    if (outs.length) {
      $("comparePanel").hidden = false;
      if (state.selectedOutputIdx >= outs.length) state.selectedOutputIdx = 0;
      renderResultStrip(outs);
      selectCompareItem(state.selectedOutputIdx);
    } else {
      $("comparePanel").hidden = true;
      state.compare.activeUrl = "";
    }
  }

  // ---------- Before / After Slider ----------
  function renderResultStrip(outs) {
    const strip = $("resultStrip");
    strip.innerHTML = "";
    outs.forEach((rec, idx) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = `result-chip ${idx === state.selectedOutputIdx ? "active" : ""}`;
      chip.innerHTML = `
        <img src="${rec.dst_url}" alt="${escapeHtml(rec.output_name)}">
        <div style="text-align:left;">
          <div style="font-weight:600;max-width:160px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(rec.output_name)}</div>
          <div class="muted" style="margin:0;">${rec.dst_size[0]}×${rec.dst_size[1]} · ${escapeHtml(rec.account)}</div>
        </div>
      `;
      chip.addEventListener("click", () => selectCompareItem(idx));
      strip.appendChild(chip);
    });
  }

  function selectCompareItem(idx, forceReload = false) {
    const outs = (state.activeJob && state.activeJob.outputs) || [];
    const rec = outs[idx];
    if (!rec) return;
    state.selectedOutputIdx = idx;

    document.querySelectorAll(".result-chip").forEach((el, i) => {
      el.classList.toggle("active", i === idx);
    });

    const elapsed = rec.elapsed_sec != null ? ` · 推理耗时 ${rec.elapsed_sec}s` : "";
    const faceTag = rec.faces_restored ? ` · ✨ 精修 ${rec.faces_restored} 张人脸` : "";
    const srcTag = rec.recovered_from === "google_drive" ? " · ☁️ Drive找回" : "";
    $("compareMeta").textContent =
      `${rec.input_name} (${rec.src_size[0]}×${rec.src_size[1]}) → ${rec.output_name} (${rec.dst_size[0]}×${rec.dst_size[1]} · ${fmtBytes(rec.bytes)})${elapsed}${faceTag} · 节点: ${rec.account}${srcTag}`;

    const saveBtn = $("btnSaveSelected");
    saveBtn.href = `${rec.dst_url}?download=true`;
    saveBtn.download = rec.output_name;
    $("btnRevealSelected").onclick = () => openFolder(rec.local_path);

    // Avoid resetting user zoom/pan during 2s job polling if viewing the same output image
    if (!forceReload && state.compare.activeUrl === rec.dst_url) {
      return;
    }
    state.compare.activeUrl = rec.dst_url;

    const imgAfter = $("imgAfter");
    const imgBefore = $("imgBefore");
    const imgAfterSide = $("imgAfterSide");
    const imgBeforeSide = $("imgBeforeSide");
    const beforeUrl = rec.src_url || rec.dst_url;

    imgAfter.onload = () => {
      state.compare.natW = imgAfter.naturalWidth || 1;
      state.compare.natH = imgAfter.naturalHeight || 1;
      fitCompareView();
    };
    imgAfter.src = rec.dst_url;
    imgBefore.src = beforeUrl;
    imgAfterSide.src = rec.dst_url;
    imgBeforeSide.src = beforeUrl;

    if (imgAfter.complete && imgAfter.naturalWidth) {
      state.compare.natW = imgAfter.naturalWidth;
      state.compare.natH = imgAfter.naturalHeight;
      fitCompareView();
    }
  }

  function getComparePaneBox() {
    const vp = $("compareViewport");
    if (state.compare.mode === "side") {
      const pane = $("paneAfter");
      const r = pane.getBoundingClientRect();
      return { w: Math.max(1, r.width), h: Math.max(1, r.height) };
    }
    const r = vp.getBoundingClientRect();
    return { w: Math.max(1, r.width), h: Math.max(1, r.height) };
  }

  function clampComparePan() {
    const c = state.compare;
    if (!c.natW || !c.natH) return;
    const { w: vw, h: vh } = getComparePaneBox();
    const scaledW = c.natW * c.zoom;
    const scaledH = c.natH * c.zoom;
    const margin = 48;

    if (scaledW <= vw) {
      c.panX = (vw - scaledW) / 2;
    } else {
      c.panX = Math.max(vw - scaledW - margin, Math.min(margin, c.panX));
    }
    if (scaledH <= vh) {
      c.panY = (vh - scaledH) / 2;
    } else {
      c.panY = Math.max(vh - scaledH - margin, Math.min(margin, c.panY));
    }
  }

  function renderCompareCamera() {
    const c = state.compare;
    if (!c.natW || !c.natH) return;
    clampComparePan();

    const tf = `translate3d(${c.panX.toFixed(2)}px, ${c.panY.toFixed(2)}px, 0) scale(${c.zoom})`;
    const crisp = c.zoom >= 1.5;
    for (const id of ["imgAfter", "imgBefore", "imgAfterSide", "imgBeforeSide"]) {
      const el = $(id);
      if (!el) continue;
      el.style.width = `${c.natW}px`;
      el.style.height = `${c.natH}px`;
      el.style.transform = tf;
      el.classList.toggle("crisp-pixels", crisp);
    }

    const pct = Math.round(c.zoom * 100);
    $("compareZoomBadge").textContent = c.isFit ? `适应 (${pct}%)` : `${pct}%`;

    document.querySelectorAll(".zoom-btn").forEach((b) => {
      const z = b.dataset.zoom;
      const active = (z === "fit" && c.isFit) || (z !== "fit" && !c.isFit && Math.abs(c.zoom - Number(z)) < 0.02);
      b.classList.toggle("active", active);
    });
  }

  function fitCompareView() {
    const c = state.compare;
    if (!c.natW || !c.natH) return;
    const { w: vw, h: vh } = getComparePaneBox();
    const pad = 20;
    const fitZ = Math.min((vw - pad) / c.natW, (vh - pad) / c.natH, 1.0);
    c.zoom = Math.max(0.05, fitZ);
    c.panX = (vw - c.natW * c.zoom) / 2;
    c.panY = (vh - c.natH * c.zoom) / 2;
    c.isFit = true;
    renderCompareCamera();
  }

  function zoomCompareTo(targetZoom, anchorX = null, anchorY = null) {
    const c = state.compare;
    if (!c.natW || !c.natH) return;
    const { w: vw, h: vh } = getComparePaneBox();
    const ax = anchorX == null ? vw / 2 : anchorX;
    const ay = anchorY == null ? vh / 2 : anchorY;

    const newZoom = Math.max(0.08, Math.min(8.0, Number(targetZoom)));
    const worldX = (ax - c.panX) / c.zoom;
    const worldY = (ay - c.panY) / c.zoom;
    c.zoom = newZoom;
    c.panX = ax - worldX * newZoom;
    c.panY = ay - worldY * newZoom;
    c.isFit = false;
    renderCompareCamera();
  }

  function applyCompareZoom(mode) {
    if (mode === "fit") {
      fitCompareView();
      return;
    }
    zoomCompareTo(Number(mode) || 1);
  }

  function setSplitPct(pct, announce = false) {
    const clamped = Math.max(0, Math.min(100, Number(pct)));
    state.compare.splitPct = clamped;
    if (state.compare.mode === "split" && !state.compare.holdingBefore) {
      $("compareBeforeLayer").style.clipPath = `inset(0 ${(100 - clamped).toFixed(2)}% 0 0)`;
      $("compareDivider").style.left = `${clamped.toFixed(2)}%`;
    }
    if (announce && $("compareLive")) {
      $("compareLive").textContent = `对比分割线位于 ${Math.round(clamped)}%`;
    }
  }

  function setHoldPeek(active) {
    const c = state.compare;
    c.holdingBefore = Boolean(active);
    const btn = $("btnHoldPeek");
    if (btn) btn.classList.toggle("active", c.holdingBefore);

    if (c.mode === "side") return;
    if (c.holdingBefore) {
      $("compareBeforeLayer").style.clipPath = "inset(0 0% 0 0)";
      $("compareDivider").hidden = true;
      $("tagHoldState").hidden = false;
      $("tagBefore").hidden = true;
      $("tagAfter").hidden = true;
    } else if (c.mode === "hold") {
      $("compareBeforeLayer").style.clipPath = "inset(0 100% 0 0)";
      $("compareDivider").hidden = true;
      $("tagHoldState").hidden = true;
      $("tagBefore").hidden = true;
      $("tagAfter").hidden = false;
    } else {
      $("compareBeforeLayer").style.clipPath = `inset(0 ${(100 - c.splitPct).toFixed(2)}% 0 0)`;
      $("compareDivider").hidden = false;
      $("tagHoldState").hidden = true;
      $("tagBefore").hidden = false;
      $("tagAfter").hidden = false;
    }
  }

  function setCompareMode(mode) {
    const c = state.compare;
    c.mode = mode;
    c.holdingBefore = false;
    $("compareViewport").dataset.mode = mode;
    document.querySelectorAll(".mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === mode);
    });

    const isSide = mode === "side";
    $("compareOverlay").hidden = isSide;
    $("compareSide").hidden = !isSide;
    if (!isSide) {
      setHoldPeek(false);
    }
    if (c.isFit) {
      fitCompareView();
    } else {
      renderCompareCamera();
    }
  }

  function bindCompareViewer() {
    const vp = $("compareViewport");
    const handle = $("compareDividerHandle");

    // 1. Mode & Zoom toolbar buttons
    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => setCompareMode(btn.dataset.mode));
    });
    document.querySelectorAll(".zoom-btn").forEach((btn) => {
      btn.addEventListener("click", () => applyCompareZoom(btn.dataset.zoom));
    });
    $("btnZoomIn").addEventListener("click", () => zoomCompareTo(state.compare.zoom * 1.35));
    $("btnZoomOut").addEventListener("click", () => zoomCompareTo(state.compare.zoom / 1.35));

    // 2. Fullscreen toggle
    const fsBtn = $("btnCompareFullscreen");
    fsBtn.addEventListener("click", async () => {
      const panel = $("comparePanel");
      try {
        if (document.fullscreenElement === panel) {
          await document.exitFullscreen();
        } else if (panel.requestFullscreen) {
          await panel.requestFullscreen();
        }
      } catch (_) {}
    });
    document.addEventListener("fullscreenchange", () => {
      const isFs = document.fullscreenElement === $("comparePanel");
      fsBtn.textContent = isFs ? "✕ 退出全屏" : "⛶ 全屏";
      setTimeout(() => {
        if (state.compare.isFit) fitCompareView();
        else renderCompareCamera();
      }, 60);
    });

    // 3. Dedicated pointer-capture divider handle (never conflicts with canvas pan!)
    let draggingDivider = false;
    const updateDividerFromClientX = (clientX) => {
      const rect = vp.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = ((clientX - rect.left) / rect.width) * 100;
      setSplitPct(pct);
    };
    handle.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.stopPropagation();
      draggingDivider = true;
      handle.classList.add("dragging");
      handle.setPointerCapture(e.pointerId);
      updateDividerFromClientX(e.clientX);
    });
    handle.addEventListener("pointermove", (e) => {
      if (!draggingDivider || !handle.hasPointerCapture(e.pointerId)) return;
      e.stopPropagation();
      updateDividerFromClientX(e.clientX);
    });
    const endDividerDrag = () => {
      draggingDivider = false;
      handle.classList.remove("dragging");
    };
    handle.addEventListener("pointerup", endDividerDrag);
    handle.addEventListener("lostpointercapture", endDividerDrag);
    handle.addEventListener("keydown", (e) => {
      const step = e.shiftKey ? 10 : 2;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        setSplitPct(state.compare.splitPct - step, true);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setSplitPct(state.compare.splitPct + step, true);
      } else if (e.key === "Home") {
        e.preventDefault();
        setSplitPct(0, true);
      } else if (e.key === "End") {
        e.preventDefault();
        setSplitPct(100, true);
      }
    });

    // 4. Canvas 2D Panning (works identically in split, hold, and synchronized side-by-side modes!)
    let panning = false;
    let panStartX = 0;
    let panStartY = 0;
    let originPanX = 0;
    let originPanY = 0;

    vp.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      if (e.target.closest("#compareDividerHandle")) return;
      panning = true;
      panStartX = e.clientX;
      panStartY = e.clientY;
      originPanX = state.compare.panX;
      originPanY = state.compare.panY;
      vp.classList.add("panning");
      vp.setPointerCapture(e.pointerId);
    });
    vp.addEventListener("pointermove", (e) => {
      if (!panning || !vp.hasPointerCapture(e.pointerId)) return;
      state.compare.panX = originPanX + (e.clientX - panStartX);
      state.compare.panY = originPanY + (e.clientY - panStartY);
      state.compare.isFit = false;
      renderCompareCamera();
    });
    const endPan = () => {
      panning = false;
      vp.classList.remove("panning");
    };
    vp.addEventListener("pointerup", endPan);
    vp.addEventListener("lostpointercapture", endPan);

    // 5. Cursor-anchored smooth mouse wheel zoom
    vp.addEventListener(
      "wheel",
      (e) => {
        if (!state.compare.natW) return;
        e.preventDefault();
        const paneEl = state.compare.mode === "side"
          ? (e.target.closest(".compare-pane") || $("paneAfter"))
          : vp;
        const rect = paneEl.getBoundingClientRect();
        const ax = e.clientX - rect.left;
        const ay = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        zoomCompareTo(state.compare.zoom * factor, ax, ay);
      },
      { passive: false }
    );

    // 6. Double-click toggles Fit <-> 100% anchored at click point
    vp.addEventListener("dblclick", (e) => {
      if (e.target.closest("#compareDividerHandle")) return;
      if (state.compare.isFit || state.compare.zoom < 0.98) {
        const paneEl = state.compare.mode === "side"
          ? (e.target.closest(".compare-pane") || $("paneAfter"))
          : vp;
        const rect = paneEl.getBoundingClientRect();
        zoomCompareTo(1.0, e.clientX - rect.left, e.clientY - rect.top);
      } else {
        fitCompareView();
      }
    });

    // 7. Hold-to-peek Original (button + Spacebar when compare panel is visible)
    const holdBtn = $("btnHoldPeek");
    holdBtn.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      holdBtn.setPointerCapture(e.pointerId);
      setHoldPeek(true);
    });
    const releaseHold = () => setHoldPeek(false);
    holdBtn.addEventListener("pointerup", releaseHold);
    holdBtn.addEventListener("lostpointercapture", releaseHold);

    window.addEventListener("keydown", (e) => {
      if (e.code !== "Space" || e.repeat) return;
      if ($("comparePanel").hidden) return;
      const tag = (document.activeElement && document.activeElement.tagName) || "";
      if (["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(tag)) return;
      e.preventDefault();
      setHoldPeek(true);
    });
    window.addEventListener("keyup", (e) => {
      if (e.code === "Space" && state.compare.holdingBefore) {
        setHoldPeek(false);
      }
    });

    // 8. Auto re-clamp / re-fit on container resize
    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(() => {
        if (!$("comparePanel").hidden && state.compare.natW) {
          if (state.compare.isFit) fitCompareView();
          else renderCompareCamera();
        }
      }).observe(vp);
    }
  }

  // ---------- Resume & History & System ----------
  async function resumeJob(jobId) {
    const selected = Array.from(state.selectedAccounts);
    if (!(await confirmJobConflicts(selected))) return;
    const tiers = {};
    for (const acc of state.accounts) {
      if (state.selectedAccounts.has(acc.account)) {
        tiers[acc.account] = acc.tier;
      }
    }
    try {
      const data = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          accounts: selected.length ? selected : undefined,
          account_tiers: tiers,
          compute_mode: selected.length ? state.computeMode : undefined,
        }),
      });
      $("resumeBanner").hidden = true;
      state.activeJobId = data.job.job_id;
      renderJob(data.job);
      startPolling(data.job.job_id);
      loadHistory();
    } catch (e) {
      alert(`恢复/续传失败：${e.message}`);
    }
  }

  async function loadHistory() {
    const list = $("historyList");
    try {
      const data = await apiJson("/api/jobs?limit=15");
      const jobs = data.jobs || [];

      // Surface top banner if any recent job is waiting to be resumed
      const resumable = jobs.find((j) => ["resumable", "partial"].includes(j.state));
      const banner = $("resumeBanner");
      if (resumable && state.activeJobId !== resumable.job_id) {
        banner.hidden = false;
        $("resumeBannerText").textContent =
          `检测到可断点续传任务 ${resumable.job_id}（已完成 ${resumable.completed_items}/${resumable.total_items} 张），点击立即接管云端进度或从 Google Drive 找回成品！`;
        $("btnResumeBanner").onclick = () => resumeJob(resumable.job_id);
      } else {
        banner.hidden = true;
      }

      if (!jobs.length) {
        list.innerHTML = `<div class="empty-tip">暂无历史超分任务</div>`;
        return;
      }
      list.innerHTML = "";
      for (const j of jobs) {
        const canResume = ["resumable", "partial", "error", "cancelled", "interrupted"].includes(j.state);
        const row = document.createElement("div");
        row.className = "history-row";
        row.innerHTML = `
          <div>
            <div style="font-weight:700;font-size:13px;">${escapeHtml(j.job_id)}</div>
            <div class="muted" style="margin:0;">
              ${escapeHtml(j.created_at)} · ${escapeHtml((j.options && (j.options.model_url || j.options.model)) || "")} ·
              ${j.completed_items}/${j.total_items} 张 · 账号: ${escapeHtml((j.accounts || []).join(", "))}
            </div>
          </div>
          <div class="inline-actions">
            ${canResume ? `<button class="btn btn-primary btn-sm btn-hist-resume" type="button">🔄 续传</button>` : ""}
            <span class="pill ${j.state === "done" ? "pill-ok" : j.state === "running" ? "pill-info" : canResume ? "pill-warn" : "pill-muted"}">${escapeHtml(j.state)}</span>
          </div>
        `;
        const histResumeBtn = row.querySelector(".btn-hist-resume");
        if (histResumeBtn) {
          histResumeBtn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            resumeJob(j.job_id);
          });
        }
        row.addEventListener("click", () => {
          state.activeJobId = j.job_id;
          state.selectedOutputIdx = 0;
          renderJob(j);
          if (["running", "queued"].includes(j.state)) startPolling(j.job_id);
        });
        list.appendChild(row);
      }
    } catch (e) {
      list.innerHTML = `<div class="empty-tip">加载历史失败: ${escapeHtml(e.message)}</div>`;
    }
  }

  async function openFolder(pathStr = "") {
    try {
      await apiJson("/api/system/open-folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: pathStr }),
      });
    } catch (e) {
      alert(`打开文件夹失败: ${e.message}`);
    }
  }

  // ---------- Interactive Crop-Before-Upscale Dialog ----------
  function openCropDialog(item) {
    const dlg = $("cropDialog");
    const canvas = $("cropCanvas");
    const ctx = canvas.getContext("2d");
    const img = new Image();
    img.onload = () => {
      const maxDim = 960;
      const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
      canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
      canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
      state.cropCtx = {
        item,
        img,
        scale,
        rect: { x: 0, y: 0, w: img.naturalWidth, h: img.naturalHeight },
        dragging: false,
        startX: 0,
        startY: 0,
      };
      // Pre-select centered 640px crop when image is large (>1200px) so user sees instant savings
      if (Math.max(img.naturalWidth, img.naturalHeight) > 1200) {
        applyCropPreset("640");
      } else {
        drawCropCanvas();
      }
      dlg.showModal();
    };
    img.src = item.url;
  }

  function applyCropPreset(preset) {
    const c = state.cropCtx;
    if (!c) return;
    const nw = c.img.naturalWidth;
    const nh = c.img.naturalHeight;
    if (preset === "full") {
      c.rect = { x: 0, y: 0, w: nw, h: nh };
    } else if (preset === "square") {
      const s = Math.min(nw, nh);
      c.rect = { x: Math.floor((nw - s) / 2), y: Math.floor((nh - s) / 2), w: s, h: s };
    } else {
      const size = Math.min(Number(preset) || 640, nw, nh);
      c.rect = { x: Math.floor((nw - size) / 2), y: Math.floor((nh - size) / 2), w: size, h: size };
    }
    drawCropCanvas();
  }

  function drawCropCanvas() {
    const c = state.cropCtx;
    if (!c) return;
    const canvas = $("cropCanvas");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(c.img, 0, 0, canvas.width, canvas.height);

    const rx = Math.round(c.rect.x * c.scale);
    const ry = Math.round(c.rect.y * c.scale);
    const rw = Math.max(1, Math.round(c.rect.w * c.scale));
    const rh = Math.max(1, Math.round(c.rect.h * c.scale));

    // Dim area outside crop box
    ctx.fillStyle = "rgba(2, 6, 23, 0.58)";
    ctx.fillRect(0, 0, canvas.width, ry);
    ctx.fillRect(0, ry + rh, canvas.width, canvas.height - (ry + rh));
    ctx.fillRect(0, ry, rx, rh);
    ctx.fillRect(rx + rw, ry, canvas.width - (rx + rw), rh);

    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.strokeRect(rx + 1, ry + 1, Math.max(1, rw - 2), Math.max(1, rh - 2));

    const origArea = Math.max(1, c.img.naturalWidth * c.img.naturalHeight);
    const cropArea = Math.max(1, c.rect.w * c.rect.h);
    const savedPct = Math.max(0, Math.round((1 - cropArea / origArea) * 100));
    $("cropStats").textContent =
      `原图 ${c.img.naturalWidth}×${c.img.naturalHeight} → 裁剪区 ${c.rect.w}×${c.rect.h}（预计减少 ${savedPct}% 算力耗时）`;
  }

  function exportCroppedFile(replaceOriginal) {
    const c = state.cropCtx;
    if (!c) return;
    const r = c.rect;
    if (r.w < 16 || r.h < 16) {
      alert("裁剪区域过小（至少 16×16 像素）");
      return;
    }
    const off = document.createElement("canvas");
    off.width = r.w;
    off.height = r.h;
    const octx = off.getContext("2d");
    octx.drawImage(c.img, r.x, r.y, r.w, r.h, 0, 0, r.w, r.h);

    off.toBlob((blob) => {
      if (!blob) return;
      const baseStem = c.item.file.name.replace(/\.[^.]+$/, "");
      const newName = `${baseStem}_crop_${r.w}x${r.h}.png`;
      const croppedFile = new File([blob], newName, { type: "image/png" });
      const newUrl = URL.createObjectURL(croppedFile);
      if (replaceOriginal) {
        URL.revokeObjectURL(c.item.url);
        c.item.file = croppedFile;
        c.item.url = newUrl;
        c.item.width = r.w;
        c.item.height = r.h;
      } else {
        state.queuedFiles.push({
          id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
          file: croppedFile,
          url: newUrl,
          width: r.w,
          height: r.h,
        });
      }
      $("cropDialog").close();
      renderQueue();
      updateRunSummary();
    }, "image/png");
  }

  function bindCropDialog() {
    const dlg = $("cropDialog");
    const canvas = $("cropCanvas");
    $("btnCloseCrop").addEventListener("click", () => dlg.close());
    document.querySelectorAll(".crop-preset").forEach((b) => {
      b.addEventListener("click", () => applyCropPreset(b.dataset.preset));
    });
    $("btnCropApply").addEventListener("click", () => exportCroppedFile(true));
    $("btnCropAddNew").addEventListener("click", () => exportCroppedFile(false));

    const toImgCoords = (ev) => {
      const c = state.cropCtx;
      const box = canvas.getBoundingClientRect();
      const cx = ((ev.clientX - box.left) / Math.max(1, box.width)) * canvas.width;
      const cy = ((ev.clientY - box.top) / Math.max(1, box.height)) * canvas.height;
      return {
        x: Math.max(0, Math.min(c.img.naturalWidth, Math.round(cx / c.scale))),
        y: Math.max(0, Math.min(c.img.naturalHeight, Math.round(cy / c.scale))),
      };
    };

    canvas.addEventListener("pointerdown", (ev) => {
      if (!state.cropCtx) return;
      const pt = toImgCoords(ev);
      state.cropCtx.dragging = true;
      state.cropCtx.startX = pt.x;
      state.cropCtx.startY = pt.y;
      canvas.setPointerCapture(ev.pointerId);
    });
    canvas.addEventListener("pointermove", (ev) => {
      const c = state.cropCtx;
      if (!c || !c.dragging) return;
      const pt = toImgCoords(ev);
      const x = Math.min(c.startX, pt.x);
      const y = Math.min(c.startY, pt.y);
      const w = Math.max(16, Math.abs(pt.x - c.startX));
      const h = Math.max(16, Math.abs(pt.y - c.startY));
      c.rect = {
        x,
        y,
        w: Math.min(w, c.img.naturalWidth - x),
        h: Math.min(h, c.img.naturalHeight - y),
      };
      drawCropCanvas();
    });
    const endDrag = () => { if (state.cropCtx) state.cropCtx.dragging = false; };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
  }

  // ---------- OAuth Bind Modal ----------
  function bindOAuthDialog() {
    const dlg = $("loginDialog");
    $("btnBindAccount").addEventListener("click", () => {
      state.oauthFlowId = null;
      $("loginStatus").textContent = "";
      $("oauthUrlWrap").hidden = true;
      $("oauthCodeWrap").hidden = true;
      $("btnFinishOAuth").hidden = true;
      $("inpOAuthCode").value = "";
      dlg.showModal();
    });
    $("btnCloseLogin").addEventListener("click", () => dlg.close());

    $("btnStartOAuth").addEventListener("click", async () => {
      const btn = $("btnStartOAuth");
      btn.disabled = true;
      $("loginStatus").textContent = "正在生成授权链接...";
      $("inpOAuthCode").value = "";
      try {
        const res = await apiJson("/api/accounts/login/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account_hint: $("inpLoginHint").value.trim(),
            label: $("inpLoginLabel").value.trim(),
          }),
        });
        state.oauthFlowId = res.data.flow_id;
        $("inpOAuthUrl").value = res.data.auth_url || "";
        $("oauthUrlWrap").hidden = false;
        $("oauthCodeWrap").hidden = false;
        $("btnFinishOAuth").hidden = false;
        $("loginStatus").textContent = `已生成会话 ${state.oauthFlowId}，请在刚打开的浏览器标签页授权并复制授权码`;
      } catch (e) {
        $("loginStatus").textContent = `失败: ${e.message}`;
      } finally {
        btn.disabled = false;
      }
    });

    if ($("btnOpenOAuthUrl")) {
      $("btnOpenOAuthUrl").addEventListener("click", () => {
        const u = $("inpOAuthUrl").value.trim();
        if (u) window.open(u, "_blank", "noopener");
      });
    }
    if ($("btnCopyOAuthUrl")) {
      $("btnCopyOAuthUrl").addEventListener("click", async () => {
        const u = $("inpOAuthUrl").value.trim();
        if (!u) return;
        try {
          await navigator.clipboard.writeText(u);
          $("loginStatus").textContent = "已复制授权链接，请粘贴到浏览器打开。";
        } catch (_) {
          $("inpOAuthUrl").select();
          document.execCommand("copy");
        }
      });
    }

    $("btnFinishOAuth").addEventListener("click", async () => {
      const code = $("inpOAuthCode").value.trim();
      if (!state.oauthFlowId || !code) {
        alert("请先获取授权链接并粘贴授权码");
        return;
      }
      const btn = $("btnFinishOAuth");
      btn.disabled = true;
      $("loginStatus").textContent = "正在验证并保存令牌...";
      try {
        await apiJson("/api/accounts/login/finish", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            flow_id: state.oauthFlowId,
            code,
            account: $("inpLoginHint").value.trim(),
            label: $("inpLoginLabel").value.trim(),
          }),
        });
        dlg.close();
        await loadAccounts(true);
      } catch (e) {
        const msg = String(e.message || "");
        if (msg.includes("invalid_grant")) {
          $("loginStatus").textContent = "绑定失败 (invalid_grant)：授权码仅限单次使用且必须来自本次最新打开的授权页，请重新点「1. 获取授权链接」再试。";
        } else {
          $("loginStatus").textContent = `绑定失败: ${msg}`;
        }
      } finally {
        btn.disabled = false;
      }
    });
  }

  async function checkDriveStatus(autoEnable = false) {
    const primary = Array.from(state.selectedAccounts)[0] || (getVisibleAccounts()[0] && getVisibleAccounts()[0].account);
    const txt = $("driveStatusText");
    const row = $("driveActionRow");
    if (!primary) {
      if (txt) txt.textContent = "请先绑定并勾选至少 1 个 Colab 账号后再检测 Drive 权限。";
      return;
    }
    if (txt) txt.textContent = autoEnable ? `正在为 ${primary} 尝试自动创建项目并启用 Drive API...` : `正在检测 ${primary} 的 Drive API 与条款状态...`;
    try {
      const res = autoEnable
        ? await apiJson("/api/drive/enable", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ account: primary }),
          })
        : await apiJson(`/api/drive/status?account=${encodeURIComponent(primary)}`);
      state.driveUrls = { tos: res.tos_url || "", enable: res.enable_url || "" };
      if (txt) txt.textContent = res.message || (res.available ? "Google Drive 已就绪" : "需要完成授权或条款同意");
      if (row) {
        row.hidden = Boolean(res.available);
        if ($("btnDriveOpenTos")) $("btnDriveOpenTos").hidden = !res.needs_tos;
        if ($("btnDriveOpenApi")) $("btnDriveOpenApi").hidden = !res.needs_api_enable;
      }
    } catch (e) {
      if (txt) txt.textContent = `检测失败：${e.message}`;
    }
  }

  // ---------- Init ----------
  function bindFormControls() {
    $("selModel").addEventListener("change", () => {
      state.activePreset = null;
      document.querySelectorAll(".preset-card").forEach((el) => el.classList.remove("active"));
      renderPresetBadges(null);
      updateModelDesc();
      updateRunSummary();
    });
    $("selDevice").addEventListener("change", () => {
      updateRunSummary();
    });
    $("selFaceRestore").addEventListener("change", () => {
      const v = $("selFaceRestore").value;
      $("faceFidelityWrap").hidden = v === "none";
    });
    $("inpFaceFidelity").addEventListener("input", () => {
      $("faceFidelityVal").textContent = Number($("inpFaceFidelity").value).toFixed(2);
    });
    if ($("selTileSharding")) {
      $("selTileSharding").addEventListener("change", () => {
        updateRunSummary();
      });
    }
    document.querySelectorAll(".preset-card").forEach((btn) => {
      btn.addEventListener("click", () => applyScenarioPreset(btn.dataset.preset));
    });
    if ($("tabModeFree")) $("tabModeFree").addEventListener("click", () => setComputeMode("free"));
    if ($("tabModePro")) $("tabModePro").addEventListener("click", () => setComputeMode("pro"));
    if ($("btnDismissCliBanner")) {
      $("btnDismissCliBanner").addEventListener("click", () => {
        if ($("cliUpgradeBanner")) $("cliUpgradeBanner").hidden = true;
      });
    }
    if ($("btnCheckDrive")) $("btnCheckDrive").addEventListener("click", () => checkDriveStatus(false));
    if ($("btnAutoEnableDrive")) $("btnAutoEnableDrive").addEventListener("click", () => checkDriveStatus(true));
    if ($("btnDriveRecheck")) $("btnDriveRecheck").addEventListener("click", () => checkDriveStatus(false));
    if ($("btnDriveOpenTos")) {
      $("btnDriveOpenTos").addEventListener("click", () => {
        if (state.driveUrls.tos) window.open(state.driveUrls.tos, "_blank", "noopener");
      });
    }
    if ($("btnDriveOpenApi")) {
      $("btnDriveOpenApi").addEventListener("click", () => {
        if (state.driveUrls.enable) window.open(state.driveUrls.enable, "_blank", "noopener");
      });
    }
  }

  function bindJobActionControls() {
    if ($("btnStopAllRuntimes")) {
      $("btnStopAllRuntimes").addEventListener("click", async () => {
        const ok = await showConfirmModal(
          "释放全部云端算力",
          "将停止所有账号在 Colab 上的活跃运行时以立即止费（正在运行中的任务会中断）。确定继续吗？",
          "确认释放全部"
        );
        if (!ok) return;
        try {
          await apiJson("/api/runtimes/stop-all", { method: "POST" });
          await loadAccounts(true);
        } catch (e) {
          alert(`释放失败: ${e.message}`);
        }
      });
    }
    if ($("btnRetryT4Now")) {
      $("btnRetryT4Now").addEventListener("click", async () => {
        if (!state.activeJobId) return;
        try {
          await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/retry-now`, { method: "POST" });
        } catch (e) {
          alert(`立即重问失败: ${e.message}`);
        }
      });
    }
    if ($("btnFallbackCpu")) {
      $("btnFallbackCpu").addEventListener("click", async () => {
        if (!state.activeJobId) return;
        try {
          await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/fallback-cpu`, { method: "POST" });
        } catch (e) {
          alert(`切换 CPU 失败: ${e.message}`);
        }
      });
    }
    if ($("btnToggleHumanLog")) {
      $("btnToggleHumanLog").addEventListener("click", () => {
        state.logHumanMode = !state.logHumanMode;
        $("btnToggleHumanLog").textContent = state.logHumanMode ? "💬 大白话日志" : "🛠️ 原始日志";
        state.renderedLogJobId = null;
        state.renderedLogSeq = 0;
        if (state.activeJob) renderJobLogs(state.activeJob);
      });
    }
    if ($("btnPauseLogScroll")) {
      $("btnPauseLogScroll").addEventListener("click", () => {
        state.logAutoScroll = !state.logAutoScroll;
        $("btnPauseLogScroll").textContent = state.logAutoScroll ? "⏸ 暂停滚底" : "▶️ 恢复滚底";
      });
    }
    if ($("btnCopyLogs")) {
      $("btnCopyLogs").addEventListener("click", async () => {
        const text = ((state.activeJob && state.activeJob.logs) || []).join("\n");
        if (!text) return;
        try {
          await navigator.clipboard.writeText(text);
          $("btnCopyLogs").textContent = "✅ 已复制";
          setTimeout(() => { $("btnCopyLogs").textContent = "📋 复制日志"; }, 1200);
        } catch (_) {}
      });
    }
  }

  function init() {
    bindFormControls();
    bindJobActionControls();

    $("btnRefreshAccounts").addEventListener("click", () => loadAccounts(true));
    $("btnRefreshJobs").addEventListener("click", loadHistory);
    $("btnOpenOutputs").addEventListener("click", () => openFolder(""));
    $("btnShutdown").addEventListener("click", async () => {
      const ok = await showConfirmModal("退出后台服务", "确定要退出 Colab Waifu2x Studio 后台服务吗？", "确认退出");
      if (!ok) return;
      try {
        await fetch("/api/system/shutdown", { method: "POST" });
        window.close();
      } catch (_) {}
    });

    $("btnSelectFree").addEventListener("click", () => {
      state.selectedAccounts.clear();
      for (const a of getVisibleAccounts()) {
        state.selectedAccounts.add(a.account);
      }
      renderAccounts();
      resetDriveStatusHint();
      updateRunSummary();
    });

    const dz = $("dropzone");
    const fi = $("fileInput");
    dz.addEventListener("click", () => fi.click());
    dz.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fi.click();
      }
    });
    $("btnAddFiles").addEventListener("click", () => fi.click());
    $("btnClearFiles").addEventListener("click", clearQueue);
    fi.addEventListener("change", () => {
      addLocalFiles(fi.files);
      fi.value = "";
    });

    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("drag-over");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("drag-over"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("drag-over");
      addLocalFiles(e.dataTransfer.files);
    });

    $("btnStartJob").addEventListener("click", startJob);
    $("btnCancelJob").addEventListener("click", async () => {
      if (!state.activeJobId) return;
      await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, { method: "POST" });
    });

    bindCompareViewer();
    bindCropDialog();
    bindOAuthDialog();
    loadHealth();
    loadModels();
    loadAccounts(false);
    loadHistory();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
