const INSTANCE_STATE = new WeakMap();

const VALID_ZOOMS = [1, 1.25, 1.5, 2];

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function isInteractiveTarget(target) {
  if (!target || typeof target.closest !== "function") return false;
  return Boolean(target.closest("input, button, select, textarea, a, [role='slider'], [contenteditable]"));
}

function setImageSource(imgEl, nextSrc, nextAlt) {
  if (!imgEl) return;
  if (imgEl.dataset.srcKey !== nextSrc) {
    imgEl.dataset.srcKey = nextSrc || "";
    imgEl.src = nextSrc || "";
  }
  if (imgEl.alt !== nextAlt) {
    imgEl.alt = nextAlt;
  }
}

export default function (component) {
  const { data, parentElement } = component;
  if (!parentElement || !data) return;

  const mount = parentElement.querySelector(".dv-mount");
  const shell = parentElement.querySelector(".dv-shell");
  const dialog = parentElement.querySelector(".dv-dialog");
  if (!mount || !shell || !dialog) return;

  const modesGroup = shell.querySelector(".dv-modes");
  const modeButtons = Array.from(shell.querySelectorAll(".dv-mode-btn"));
  const roiButton = shell.querySelector('.dv-mode-btn[data-mode="roi"]');
  const zoomButtons = Array.from(shell.querySelectorAll(".dv-zoom-btn"));
  const resetBtn = shell.querySelector('[data-action="reset"]');
  const enlargeBtn = shell.querySelector('[data-action="enlarge"]');
  const expandIcon = shell.querySelector(".dv-ico-expand");
  const collapseIcon = shell.querySelector(".dv-ico-collapse");
  const enlargeLabel = shell.querySelector(".dv-enlarge-label");

  const layerBar = shell.querySelector(".dv-layer-bar");
  const layerLeftWrap = shell.querySelector(".dv-layer-left");
  const layerRightWrap = shell.querySelector(".dv-layer-right");
  const labelLeft = shell.querySelector(".dv-label-left");
  const labelRight = shell.querySelector(".dv-label-right");
  const splitReadout = shell.querySelector(".dv-split-readout");

  const oodBanner = shell.querySelector(".dv-ood-banner");
  const emptyNotice = shell.querySelector(".dv-empty-notice");
  const singleStage = shell.querySelector(".dv-stage-single");
  const dualStage = shell.querySelector(".dv-stage-dual");
  const compareViewport = shell.querySelector(".dv-compare-viewport");
  const mediaFrame = shell.querySelector(".dv-media-frame");
  const overlayLayer = shell.querySelector(".dv-layer-overlay");
  const baseImg = shell.querySelector(".dv-img-base");
  const overlayImg = shell.querySelector(".dv-img-overlay");
  const divider = shell.querySelector(".dv-divider");

  const dualViewports = Array.from(shell.querySelectorAll(".dv-dual-viewport"));
  const dualLeftImg = shell.querySelector(".dv-img-dual-left");
  const dualRightImg = shell.querySelector(".dv-img-dual-right");
  const dualLeftCap = shell.querySelector(".dv-dual-caption-left");
  const dualRightCap = shell.querySelector(".dv-dual-caption-right");
  const dualEmpty = shell.querySelector(".dv-dual-empty");

  const legendEl = shell.querySelector(".dv-legend");
  const hintEl = shell.querySelector(".dv-hint");
  const transformPlanes = Array.from(shell.querySelectorAll(".dv-transform-plane"));

  let state = INSTANCE_STATE.get(parentElement);
  const incomingId = String(data.instanceId ?? "");
  const defaultMode = data.oodHold ? "original" : String(data.defaultMode ?? "compare");

  if (!state) {
    state = {
      instanceId: incomingId,
      mode: defaultMode,
      split: 50,
      zoom: 1,
      panX: 0,
      panY: 0,
      enlarged: false,
      dragKind: null,
      activeViewport: null,
      dragRect: null,
      startX: 0,
      startY: 0,
      basePanX: 0,
      basePanY: 0,
      pendingSplitX: null,
      pendingPanPoint: null,
      rafId: 0,
      animTimer: 0,
      data: data,
    };
    INSTANCE_STATE.set(parentElement, state);
  } else {
    state.data = data;
    if (state.instanceId !== incomingId) {
      state.instanceId = incomingId;
      state.mode = defaultMode;
      state.split = 50;
      state.zoom = 1;
      state.panX = 0;
      state.panY = 0;
    }
  }

  function resolveAllowedMode(requestedMode) {
    const d = state.data;
    if (d.oodHold) return "original";
    const allowed = ["compare", "original", "gradcam", "sidebyside"];
    if (d.hasRoi) allowed.push("roi");
    return allowed.includes(requestedMode) ? requestedMode : "compare";
  }

  // Fit media frame to real natural image aspect ratio so 0..100% split aligns edge-to-edge.
  function syncMediaFrameAspect() {
    if (!mediaFrame || !baseImg) return;
    const nw = baseImg.naturalWidth || 0;
    const nh = baseImg.naturalHeight || 0;
    if (nw <= 0 || nh <= 0) {
      mediaFrame.style.width = "100%";
      mediaFrame.style.height = "100%";
      return;
    }
    const ratio = nw / nh;
    if (Math.abs(ratio - 1) < 0.015) {
      mediaFrame.style.width = "100%";
      mediaFrame.style.height = "100%";
    } else if (ratio > 1) {
      mediaFrame.style.width = "100%";
      mediaFrame.style.height = `${(100 / ratio).toFixed(4)}%`;
    } else {
      mediaFrame.style.width = `${(100 * ratio).toFixed(4)}%`;
      mediaFrame.style.height = "100%";
    }
  }

  function clampPan(cachedRect) {
    if (state.zoom <= 1) {
      state.panX = 0;
      state.panY = 0;
      return;
    }
    const refEl =
      state.mode === "sidebyside" || state.mode === "roi" ? dualViewports[0] : mediaFrame || compareViewport;
    const rect = cachedRect || (refEl ? refEl.getBoundingClientRect() : { width: 440, height: 440 });
    const w = rect.width || 440;
    const h = rect.height || 440;
    const maxX = ((state.zoom - 1) * w) / 2;
    const maxY = ((state.zoom - 1) * h) / 2;
    state.panX = clamp(state.panX, -maxX, maxX);
    state.panY = clamp(state.panY, -maxY, maxY);
  }

  function applyTransform(cachedRect, animate) {
    clampPan(cachedRect);
    const animateFlag = animate ? "true" : "false";
    if (compareViewport) compareViewport.dataset.animating = animateFlag;
    for (const vp of dualViewports) {
      vp.dataset.animating = animateFlag;
    }
    if (animate) {
      if (state.animTimer) window.clearTimeout(state.animTimer);
      state.animTimer = window.setTimeout(() => {
        if (compareViewport) compareViewport.dataset.animating = "false";
        for (const vp of dualViewports) {
          vp.dataset.animating = "false";
        }
      }, 180);
    }
    const t = `translate3d(${state.panX.toFixed(1)}px, ${state.panY.toFixed(1)}px, 0) scale(${state.zoom})`;
    for (const plane of transformPlanes) {
      plane.style.transform = t;
    }
    const zoomedAttr = state.zoom > 1 ? "true" : "false";
    if (compareViewport) compareViewport.dataset.zoomed = zoomedAttr;
    for (const vp of dualViewports) {
      vp.dataset.zoomed = zoomedAttr;
    }
  }

  function applySplit() {
    const pct = clamp(Math.round(state.split * 10) / 10, 0, 100);
    const roundedInt = Math.round(pct);
    state.split = pct;
    if (overlayLayer) {
      overlayLayer.style.clipPath = `inset(0 0 0 ${pct}%)`;
    }
    if (divider) {
      divider.style.left = `${pct}%`;
      divider.setAttribute("aria-valuenow", String(roundedInt));
      divider.setAttribute("aria-valuetext", `${roundedInt}%`);
    }
    if (splitReadout) {
      splitReadout.textContent = `${roundedInt}%`;
    }
  }

  function flushPointerFrame() {
    state.rafId = 0;
    if (state.pendingSplitX !== null && state.dragKind === "split" && state.dragRect) {
      const rect = state.dragRect;
      if (rect.width > 0) {
        const ratio = ((state.pendingSplitX - rect.left) / rect.width) * 100;
        state.split = clamp(ratio, 0, 100);
        applySplit();
      }
      state.pendingSplitX = null;
    }
    if (state.pendingPanPoint !== null && state.dragKind === "pan") {
      state.panX = state.basePanX + (state.pendingPanPoint.x - state.startX);
      state.panY = state.basePanY + (state.pendingPanPoint.y - state.startY);
      applyTransform(state.dragRect, false);
      state.pendingPanPoint = null;
    }
  }

  function schedulePointerFrame() {
    if (!state.rafId) {
      state.rafId = window.requestAnimationFrame(flushPointerFrame);
    }
  }

  function render(animateTransform) {
    const d = state.data;
    const labels = d.labels || {};
    state.mode = resolveAllowedMode(state.mode);
    const isDual = state.mode === "sidebyside" || state.mode === "roi";

    shell.dataset.dual = isDual ? "true" : "false";
    shell.dataset.ood = d.oodHold ? "true" : "false";
    shell.dataset.enlarged = state.enlarged ? "true" : "false";

    if (modesGroup) {
      modesGroup.hidden = Boolean(d.oodHold);
    }
    if (roiButton) {
      roiButton.hidden = !d.hasRoi || Boolean(d.oodHold);
    }

    for (const btn of modeButtons) {
      const active = btn.dataset.mode === state.mode;
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }

    for (const btn of zoomButtons) {
      const z = Number(btn.dataset.zoom);
      btn.setAttribute("aria-pressed", Math.abs(z - state.zoom) < 0.001 ? "true" : "false");
    }

    if (oodBanner) {
      if (d.oodHold && d.oodBannerText) {
        oodBanner.hidden = false;
        oodBanner.textContent = d.oodBannerText;
      } else {
        oodBanner.hidden = true;
      }
    }

    const showEmptyGradcam =
      !d.oodHold &&
      !d.hasGradcam &&
      (state.mode === "compare" || state.mode === "gradcam" || state.mode === "sidebyside");
    if (emptyNotice) {
      if (showEmptyGradcam && labels.emptyGradcamNotice) {
        emptyNotice.hidden = false;
        emptyNotice.textContent = labels.emptyGradcamNotice;
      } else {
        emptyNotice.hidden = true;
      }
    }

    if (singleStage) singleStage.hidden = isDual;
    if (dualStage) dualStage.hidden = !isDual;

    if (layerBar) {
      layerBar.hidden = isDual;
    }

    if (!isDual) {
      if (state.mode === "compare" && !d.oodHold && d.hasGradcam && d.gradcamSrc) {
        setImageSource(baseImg, d.compareBaseSrc, labels.compareBaseAlt || "Ảnh soi da nền");
        setImageSource(overlayImg, d.gradcamSrc, labels.gradcamAlt || "Bản đồ Grad-CAM");
        overlayLayer.hidden = false;
        divider.hidden = false;
        if (layerLeftWrap) layerLeftWrap.hidden = false;
        if (layerRightWrap) layerRightWrap.hidden = false;
        if (splitReadout) splitReadout.hidden = false;
        if (labelLeft) labelLeft.textContent = labels.compareBase || "Ảnh gốc";
        if (labelRight) labelRight.textContent = labels.gradcam || "Grad-CAM";
        divider.setAttribute(
          "aria-label",
          `Vị trí thanh so sánh giữa ${labels.compareBase || "Ảnh gốc"} và ${labels.gradcam || "Grad-CAM"}`
        );
        applySplit();
        if (hintEl) hintEl.textContent = "Kéo thanh chia hoặc phím mũi tên · Phóng đại để kéo ảnh";
      } else if (state.mode === "gradcam" && !d.oodHold && d.hasGradcam && d.gradcamSrc) {
        setImageSource(baseImg, d.gradcamSrc, labels.gradcamAlt || "Bản đồ Grad-CAM");
        overlayLayer.hidden = true;
        divider.hidden = true;
        if (layerLeftWrap) layerLeftWrap.hidden = false;
        if (layerRightWrap) layerRightWrap.hidden = true;
        if (splitReadout) splitReadout.hidden = true;
        if (labelLeft) labelLeft.textContent = labels.gradcam || "Grad-CAM";
        if (hintEl) hintEl.textContent = "Chọn mức phóng đại để kéo hoặc dùng phím mũi tên";
      } else {
        const useEffective = state.mode !== "original" && !d.oodHold;
        const src = useEffective ? d.compareBaseSrc : d.originalSrc;
        const alt = useEffective ? labels.compareBaseAlt || "Ảnh soi da" : labels.originalAlt || "Ảnh soi da gốc";
        setImageSource(baseImg, src, alt);
        overlayLayer.hidden = true;
        divider.hidden = true;
        if (layerLeftWrap) layerLeftWrap.hidden = false;
        if (layerRightWrap) layerRightWrap.hidden = true;
        if (splitReadout) splitReadout.hidden = true;
        if (labelLeft) {
          labelLeft.textContent = d.oodHold
            ? labels.oodImageLabel || "Ảnh đầu vào (tạm giữ OOD)"
            : useEffective
              ? labels.compareBase || "Ảnh gốc"
              : labels.original || "Ảnh soi da gốc";
        }
        if (hintEl) hintEl.textContent = "Chọn mức phóng đại để kéo hoặc dùng phím mũi tên";
      }
      syncMediaFrameAspect();
    } else if (state.mode === "roi" && d.hasRoi) {
      setImageSource(
        dualLeftImg,
        d.roiContourSrc || d.originalSrc,
        labels.roiContourAlt || "Ảnh gốc kèm đường viền phân đoạn Mini U-Net"
      );
      if (dualLeftCap) dualLeftCap.textContent = labels.roiContour || "Viền phân đoạn Mini U-Net";

      setImageSource(
        dualRightImg,
        d.roiEffectiveSrc || d.compareBaseSrc,
        labels.roiEffectiveAlt || "Ảnh sau xử lý vùng tổn thương"
      );
      if (dualRightCap) dualRightCap.textContent = labels.roiEffective || "Ảnh cắt ROI";
      dualRightImg.hidden = false;
      if (dualEmpty) dualEmpty.hidden = true;
      if (hintEl) hintEl.textContent = "Phóng đại và kéo đồng bộ hai khung ảnh";
    } else {
      setImageSource(dualLeftImg, d.compareBaseSrc, labels.compareBaseAlt || "Ảnh soi da nền");
      if (dualLeftCap) dualLeftCap.textContent = labels.compareBase || "Ảnh gốc";

      if (d.hasGradcam && d.gradcamSrc) {
        setImageSource(dualRightImg, d.gradcamSrc, labels.gradcamAlt || "Bản đồ Grad-CAM");
        dualRightImg.hidden = false;
        if (dualRightCap) dualRightCap.textContent = labels.gradcam || "Grad-CAM";
        if (dualEmpty) dualEmpty.hidden = true;
      } else {
        setImageSource(dualRightImg, d.compareBaseSrc, labels.compareBaseAlt || "Ảnh soi da gốc");
        dualRightImg.hidden = false;
        if (dualRightCap) dualRightCap.textContent = labels.compareBase || "Ảnh gốc";
        if (dualEmpty) {
          dualEmpty.hidden = false;
          dualEmpty.textContent = labels.emptyGradcamNotice || "Không có tín hiệu Grad-CAM dương.";
        }
      }
      if (hintEl) hintEl.textContent = "Phóng đại và kéo đồng bộ hai khung ảnh";
    }

    if (legendEl) {
      const showLegend = !d.oodHold && d.hasGradcam && state.mode !== "original" && state.mode !== "roi";
      legendEl.hidden = !showLegend;
    }

    if (enlargeBtn) {
      enlargeBtn.setAttribute("aria-expanded", state.enlarged ? "true" : "false");
      const labelTxt = state.enlarged ? "Thu gọn khung xem ảnh (Esc)" : "Phóng to khung xem ảnh";
      enlargeBtn.setAttribute("aria-label", labelTxt);
      enlargeBtn.title = labelTxt;
    }
    if (expandIcon) expandIcon.hidden = state.enlarged;
    if (collapseIcon) collapseIcon.hidden = !state.enlarged;
    if (enlargeLabel) enlargeLabel.hidden = !state.enlarged;

    applyTransform(null, Boolean(animateTransform));
  }

  function closeEnlarged(restoreFocus) {
    if (!state.enlarged) return;
    state.enlarged = false;
    if (shell.parentNode !== mount) {
      mount.insertBefore(shell, dialog);
    }
    if (dialog.open) {
      dialog.close();
    }
    render(false);
    if (restoreFocus && enlargeBtn) {
      enlargeBtn.focus();
    }
  }

  function openEnlarged() {
    if (state.enlarged) return;
    state.enlarged = true;
    dialog.appendChild(shell);
    if (typeof dialog.showModal === "function" && !dialog.open) {
      dialog.showModal();
    }
    render(false);
    if (enlargeBtn) {
      enlargeBtn.focus();
    }
  }

  if (baseImg) {
    baseImg.onload = () => {
      syncMediaFrameAspect();
    };
  }

  for (const btn of modeButtons) {
    btn.onclick = () => {
      state.mode = resolveAllowedMode(btn.dataset.mode);
      render(false);
      btn.focus();
    };
  }

  for (const btn of zoomButtons) {
    btn.onclick = () => {
      const nextZoom = Number(btn.dataset.zoom);
      if (VALID_ZOOMS.includes(nextZoom)) {
        state.zoom = nextZoom;
        if (nextZoom <= 1) {
          state.panX = 0;
          state.panY = 0;
        }
        render(true);
        btn.focus();
      }
    };
  }

  if (resetBtn) {
    resetBtn.onclick = () => {
      state.zoom = 1;
      state.panX = 0;
      state.panY = 0;
      state.split = 50;
      render(true);
      resetBtn.focus();
    };
  }

  if (enlargeBtn) {
    enlargeBtn.onclick = () => {
      if (state.enlarged) {
        closeEnlarged(true);
      } else {
        openEnlarged();
      }
    };
  }

  dialog.oncancel = (event) => {
    event.preventDefault();
    closeEnlarged(true);
  };

  dialog.onclick = (event) => {
    if (event.target === dialog) {
      closeEnlarged(true);
    }
  };

  if (divider) {
    divider.onpointerdown = (event) => {
      if (state.dragKind) return;
      event.preventDefault();
      event.stopPropagation();
      const targetRectEl = mediaFrame || compareViewport;
      if (!targetRectEl) return;
      state.dragKind = "split";
      state.dragRect = targetRectEl.getBoundingClientRect();
      divider.dataset.dragging = "true";
      divider.setPointerCapture(event.pointerId);
      state.pendingSplitX = event.clientX;
      flushPointerFrame();
    };
    divider.onpointermove = (event) => {
      if (state.dragKind !== "split") return;
      state.pendingSplitX = event.clientX;
      schedulePointerFrame();
    };
    const endSplit = (event) => {
      if (state.dragKind !== "split") return;
      state.dragKind = null;
      state.dragRect = null;
      state.pendingSplitX = null;
      divider.dataset.dragging = "false";
      if (divider.hasPointerCapture && divider.hasPointerCapture(event.pointerId)) {
        divider.releasePointerCapture(event.pointerId);
      }
    };
    divider.onpointerup = endSplit;
    divider.onpointercancel = endSplit;

    divider.onkeydown = (event) => {
      const step = event.shiftKey ? 10 : 2;
      let next = null;
      if (event.key === "ArrowLeft" || event.key === "ArrowDown") {
        next = state.split - step;
      } else if (event.key === "ArrowRight" || event.key === "ArrowUp") {
        next = state.split + step;
      } else if (event.key === "PageDown") {
        next = state.split - 10;
      } else if (event.key === "PageUp") {
        next = state.split + 10;
      } else if (event.key === "Home") {
        next = 0;
      } else if (event.key === "End") {
        next = 100;
      }
      if (next !== null) {
        event.preventDefault();
        event.stopPropagation();
        state.split = clamp(next, 0, 100);
        applySplit();
      }
    };
  }

  function bindPanHandlers(viewportEl) {
    if (!viewportEl) return;
    viewportEl.onpointerdown = (event) => {
      if (state.zoom <= 1 || state.dragKind) return;
      if (event.target === divider || (divider && divider.contains(event.target))) return;
      event.preventDefault();
      state.dragKind = "pan";
      state.activeViewport = viewportEl;
      const refEl =
        state.mode === "sidebyside" || state.mode === "roi" ? viewportEl : mediaFrame || viewportEl;
      state.dragRect = refEl.getBoundingClientRect();
      state.startX = event.clientX;
      state.startY = event.clientY;
      state.basePanX = state.panX;
      state.basePanY = state.panY;
      viewportEl.dataset.dragging = "true";
      viewportEl.dataset.animating = "false";
      viewportEl.setPointerCapture(event.pointerId);
    };
    viewportEl.onpointermove = (event) => {
      if (state.dragKind !== "pan" || state.activeViewport !== viewportEl) return;
      state.pendingPanPoint = { x: event.clientX, y: event.clientY };
      schedulePointerFrame();
    };
    const endPan = (event) => {
      if (state.dragKind !== "pan" || state.activeViewport !== viewportEl) return;
      state.dragKind = null;
      state.activeViewport = null;
      state.dragRect = null;
      state.pendingPanPoint = null;
      viewportEl.dataset.dragging = "false";
      if (viewportEl.hasPointerCapture && viewportEl.hasPointerCapture(event.pointerId)) {
        viewportEl.releasePointerCapture(event.pointerId);
      }
    };
    viewportEl.onpointerup = endPan;
    viewportEl.onpointercancel = endPan;
  }

  bindPanHandlers(compareViewport);
  for (const vp of dualViewports) {
    bindPanHandlers(vp);
  }

  function handleStageKeydown(event) {
    if (isInteractiveTarget(event.target)) return;
    if (event.target !== event.currentTarget) return;
    if (state.zoom <= 1) return;

    const step = event.shiftKey ? 48 : 24;
    let handled = true;
    if (event.key === "ArrowLeft") {
      state.panX += step;
    } else if (event.key === "ArrowRight") {
      state.panX -= step;
    } else if (event.key === "ArrowUp") {
      state.panY += step;
    } else if (event.key === "ArrowDown") {
      state.panY -= step;
    } else {
      handled = false;
    }

    if (handled) {
      event.preventDefault();
      applyTransform(null, false);
    }
  }

  if (singleStage) singleStage.onkeydown = handleStageKeydown;
  if (dualStage) dualStage.onkeydown = handleStageKeydown;

  render(false);

  return () => {
    if (state.rafId) {
      window.cancelAnimationFrame(state.rafId);
      state.rafId = 0;
    }
    if (state.animTimer) {
      window.clearTimeout(state.animTimer);
      state.animTimer = 0;
    }
    if (state.enlarged) {
      closeEnlarged(false);
    }
    INSTANCE_STATE.delete(parentElement);
  };
}
