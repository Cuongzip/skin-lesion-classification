const STRIP_STATE = new WeakMap();

let MODULE_INITIALIZED = false;
let LAST_HANDLED_SCROLL_NONCE = 0;
let EVENT_COUNTER = 0;

function makeEventId() {
  EVENT_COUNTER += 1;
  return `${Date.now().toString(36)}-${EVENT_COUNTER}-${Math.random().toString(36).slice(2, 10)}`;
}

function buildSignature(data) {
  const cases = Array.isArray(data.cases) ? data.cases : [];
  const ood = data.ood || null;
  const ids = cases.map((c) => `${c.caseId}:${c.label}:${c.thumbSrc ? 1 : 0}`).join("|");
  return `${ids}::${ood ? (ood.thumbSrc ? "ood1" : "ood0") : "noood"}`;
}

function findScrollableAncestor(el) {
  let node = el ? el.parentElement : null;
  while (node && node !== document.body && node !== document.documentElement) {
    const style = window.getComputedStyle(node);
    const overflowY = style.overflowY;
    if (
      (overflowY === "auto" || overflowY === "scroll" || overflowY === "overlay") &&
      node.scrollHeight > node.clientHeight + 4
    ) {
      return node;
    }
    node = node.parentElement;
  }
  const candidates = [
    document.querySelector('[data-testid="stMain"]'),
    document.querySelector('[data-testid="stAppViewContainer"]'),
    document.querySelector("section.main"),
    document.scrollingElement,
    document.documentElement,
  ];
  for (const cand of candidates) {
    if (cand && cand.scrollHeight > cand.clientHeight + 4) {
      return cand;
    }
  }
  return null;
}

function scrollViewerContextIntoView() {
  const target =
    document.querySelector(".st-key-context_nav_bar") ||
    document.querySelector(".st-key-workspace_top_bar");
  if (!target) return;

  const reduceMotion =
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const behavior = reduceMotion ? "auto" : "smooth";

  const header = document.querySelector('[data-testid="stHeader"]');
  const headerBottom = header ? Math.ceil(header.getBoundingClientRect().bottom) : 0;

  const scroller = findScrollableAncestor(target);
  if (scroller && scroller !== document.documentElement && scroller !== document.body) {
    const scRect = scroller.getBoundingClientRect();
    const tRect = target.getBoundingClientRect();
    const visibleTop = Math.max(scRect.top, headerBottom);
    const rawTop = scroller.scrollTop + (tRect.top - visibleTop) - 10;
    const nextTop = rawTop <= 116 ? 0 : Math.max(0, rawTop);
    scroller.scrollTo({ top: nextTop, behavior });
    return;
  }

  const tRect = target.getBoundingClientRect();
  const topOffset = Math.max(10, headerBottom + 8);
  const rawTop = window.scrollY + tRect.top - topOffset;
  const nextTop = rawTop <= 116 ? 0 : Math.max(0, rawTop);
  window.scrollTo({ top: nextTop, behavior });
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  if (!parentElement || !data) return;

  const rail = parentElement.querySelector(".cs-rail");
  const countEl = parentElement.querySelector(".cs-count");
  const libBtn = parentElement.querySelector(".cs-lib-btn");
  if (!rail) return;

  let state = STRIP_STATE.get(parentElement);
  if (!state) {
    state = { signature: "", itemMap: new Map(), oodBtn: null };
    STRIP_STATE.set(parentElement, state);
  }

  const incomingScrollNonce = Number(data.scrollNonce || 0);
  if (!MODULE_INITIALIZED) {
    MODULE_INITIALIZED = true;
    LAST_HANDLED_SCROLL_NONCE = incomingScrollNonce;
  } else if (incomingScrollNonce > LAST_HANDLED_SCROLL_NONCE) {
    LAST_HANDLED_SCROLL_NONCE = incomingScrollNonce;
    window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => {
        scrollViewerContextIntoView();
      });
    });
  }

  const cases = Array.isArray(data.cases) ? data.cases : [];
  const ood = data.ood || null;
  const activeCaseId = data.activeCaseId ? String(data.activeCaseId) : null;
  const isOodActive = Boolean(data.isOodActive);

  if (countEl) {
    const parts = [];
    if (cases.length > 0) parts.push(`${cases.length} ca soi da`);
    if (ood) parts.push("1 mẫu OOD");
    countEl.textContent = parts.join(" · ");
  }

  if (libBtn) {
    libBtn.hidden = cases.length === 0 && !ood;
    libBtn.onclick = () => {
      setTriggerValue("select", { kind: "library", event_id: makeEventId() });
    };
  }

  const nextSig = buildSignature(data);
  if (state.signature !== nextSig) {
    state.signature = nextSig;
    state.itemMap.clear();
    state.oodBtn = null;
    rail.replaceChildren();

    for (const item of cases) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cs-item";
      btn.dataset.caseId = String(item.caseId);
      btn.title = `${item.label} (chọn để xem)`;

      const wrap = document.createElement("span");
      wrap.className = "cs-thumb-wrap";
      if (item.thumbSrc) {
        const img = document.createElement("img");
        img.className = "cs-thumb";
        img.width = 54;
        img.height = 54;
        img.alt = "";
        img.decoding = "async";
        img.draggable = false;
        img.src = String(item.thumbSrc);
        wrap.appendChild(img);
      } else {
        const ph = document.createElement("span");
        ph.className = "cs-placeholder";
        ph.textContent = String(item.shortNum || item.label);
        wrap.appendChild(ph);
      }

      const lbl = document.createElement("span");
      lbl.className = "cs-label";
      lbl.textContent = String(item.label);

      btn.appendChild(wrap);
      btn.appendChild(lbl);
      btn.onclick = () => {
        setTriggerValue("select", {
          kind: "case",
          case_id: String(item.caseId),
          event_id: makeEventId(),
        });
      };

      rail.appendChild(btn);
      state.itemMap.set(String(item.caseId), { btn, label: String(item.label) });
    }

    if (ood) {
      if (cases.length > 0) {
        const sep = document.createElement("span");
        sep.className = "cs-sep";
        sep.setAttribute("aria-hidden", "true");
        rail.appendChild(sep);
      }
      const oodBtn = document.createElement("button");
      oodBtn.type = "button";
      oodBtn.className = "cs-item cs-ood";
      oodBtn.title = "Mở ảnh thường kiểm tra cổng an toàn ngoài phân phối (OOD)";

      const wrap = document.createElement("span");
      wrap.className = "cs-thumb-wrap";
      if (ood.thumbSrc) {
        const img = document.createElement("img");
        img.className = "cs-thumb";
        img.width = 54;
        img.height = 54;
        img.alt = "";
        img.decoding = "async";
        img.draggable = false;
        img.src = String(ood.thumbSrc);
        wrap.appendChild(img);
      }
      const badge = document.createElement("span");
      badge.className = "cs-ood-badge";
      badge.textContent = "OOD";
      badge.setAttribute("aria-hidden", "true");
      wrap.appendChild(badge);

      const lbl = document.createElement("span");
      lbl.className = "cs-label";
      lbl.textContent = "Mẫu OOD";

      oodBtn.appendChild(wrap);
      oodBtn.appendChild(lbl);
      oodBtn.onclick = () => {
        setTriggerValue("select", { kind: "ood", event_id: makeEventId() });
      };

      rail.appendChild(oodBtn);
      state.oodBtn = oodBtn;
    }
  }

  for (const [cid, entry] of state.itemMap.entries()) {
    const isActive = cid === activeCaseId && !isOodActive;
    if (isActive) {
      entry.btn.setAttribute("aria-current", "true");
      entry.btn.setAttribute("aria-label", `${entry.label} (đang xem)`);
    } else {
      entry.btn.removeAttribute("aria-current");
      entry.btn.setAttribute("aria-label", `Chọn ${entry.label}`);
    }
  }

  if (state.oodBtn) {
    if (isOodActive) {
      state.oodBtn.setAttribute("aria-current", "true");
      state.oodBtn.setAttribute("aria-label", "Mẫu kiểm tra OOD (đang xem)");
    } else {
      state.oodBtn.removeAttribute("aria-current");
      state.oodBtn.setAttribute("aria-label", "Mở mẫu kiểm tra ngoài phân phối OOD");
    }
  }

  return () => {
    STRIP_STATE.delete(parentElement);
  };
}
