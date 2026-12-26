const LIB_STATE = new WeakMap();

let LIB_EVENT_COUNTER = 0;

function makeEventId() {
  LIB_EVENT_COUNTER += 1;
  return `lib-${Date.now().toString(36)}-${LIB_EVENT_COUNTER}-${Math.random().toString(36).slice(2, 10)}`;
}

function createCheckSvg() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("width", "12");
  svg.setAttribute("height", "12");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("fill", "none");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", "M3.5 8.5L6.5 11.5L12.5 5");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "2.2");
  path.setAttribute("stroke-linecap", "round");
  path.setAttribute("stroke-linejoin", "round");
  svg.appendChild(path);
  return svg;
}

function buildSignature(data) {
  const cases = Array.isArray(data.cases) ? data.cases : [];
  const ood = data.ood || null;
  const ids = cases.map((c) => `${c.caseId}:${c.label}:${c.thumbSrc ? 1 : 0}`).join("|");
  return `${ids}::${ood ? (ood.thumbSrc ? "ood1" : "ood0") : "noood"}`;
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  if (!parentElement || !data) return;

  const grid = parentElement.querySelector(".cl-grid");
  const oodSection = parentElement.querySelector(".cl-ood-section");
  if (!grid || !oodSection) return;

  let state = LIB_STATE.get(parentElement);
  if (!state) {
    state = { signature: "", itemMap: new Map(), oodBtn: null, oodCheck: null };
    LIB_STATE.set(parentElement, state);
  }

  const cases = Array.isArray(data.cases) ? data.cases : [];
  const ood = data.ood || null;
  const activeCaseId = data.activeCaseId ? String(data.activeCaseId) : null;
  const isOodActive = Boolean(data.isOodActive);

  const nextSig = buildSignature(data);
  if (state.signature !== nextSig) {
    state.signature = nextSig;
    state.itemMap.clear();
    state.oodBtn = null;
    state.oodCheck = null;
    grid.replaceChildren();
    oodSection.replaceChildren();

    grid.hidden = cases.length === 0;

    for (const item of cases) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cl-tile";
      btn.dataset.caseId = String(item.caseId);

      const wrap = document.createElement("span");
      wrap.className = "cl-thumb-wrap";
      if (item.thumbSrc) {
        const img = document.createElement("img");
        img.className = "cl-thumb";
        img.width = 224;
        img.height = 224;
        img.alt = "";
        img.decoding = "async";
        img.draggable = false;
        img.src = String(item.thumbSrc);
        wrap.appendChild(img);
      } else {
        const ph = document.createElement("span");
        ph.className = "cl-placeholder";
        ph.textContent = String(item.shortNum || item.label);
        wrap.appendChild(ph);
      }

      const check = document.createElement("span");
      check.className = "cl-check";
      check.setAttribute("aria-hidden", "true");
      check.hidden = true;
      check.appendChild(createCheckSvg());
      wrap.appendChild(check);

      const lbl = document.createElement("span");
      lbl.className = "cl-label";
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

      grid.appendChild(btn);
      state.itemMap.set(String(item.caseId), { btn, check, label: String(item.label) });
    }

    if (ood) {
      oodSection.hidden = false;
      const oodBtn = document.createElement("button");
      oodBtn.type = "button";
      oodBtn.className = "cl-ood-row";

      const thumbWrap = document.createElement("span");
      thumbWrap.className = "cl-ood-thumb-wrap";
      if (ood.thumbSrc) {
        const img = document.createElement("img");
        img.className = "cl-ood-thumb";
        img.width = 44;
        img.height = 44;
        img.alt = "";
        img.decoding = "async";
        img.draggable = false;
        img.src = String(ood.thumbSrc);
        thumbWrap.appendChild(img);
      }

      const copy = document.createElement("span");
      copy.className = "cl-ood-copy";

      const title = document.createElement("span");
      title.className = "cl-ood-title";
      title.textContent = "Mẫu kiểm tra ngoài phân phối (OOD)";

      const sub = document.createElement("span");
      sub.className = "cl-ood-sub";
      sub.textContent = "Ảnh không phải ảnh soi da";

      copy.appendChild(title);
      copy.appendChild(sub);

      const check = document.createElement("span");
      check.className = "cl-ood-check";
      check.setAttribute("aria-hidden", "true");
      check.hidden = true;
      check.appendChild(createCheckSvg());

      oodBtn.appendChild(thumbWrap);
      oodBtn.appendChild(copy);
      oodBtn.appendChild(check);
      oodBtn.onclick = () => {
        setTriggerValue("select", { kind: "ood", event_id: makeEventId() });
      };

      oodSection.appendChild(oodBtn);
      state.oodBtn = oodBtn;
      state.oodCheck = check;
    } else {
      oodSection.hidden = true;
    }
  }

  for (const [cid, entry] of state.itemMap.entries()) {
    const isActive = cid === activeCaseId && !isOodActive;
    entry.check.hidden = !isActive;
    if (isActive) {
      entry.btn.setAttribute("aria-current", "true");
      entry.btn.setAttribute("aria-label", `${entry.label} (đang xem)`);
    } else {
      entry.btn.removeAttribute("aria-current");
      entry.btn.setAttribute("aria-label", `Chọn ${entry.label}`);
    }
  }

  if (state.oodBtn && state.oodCheck) {
    state.oodCheck.hidden = !isOodActive;
    if (isOodActive) {
      state.oodBtn.setAttribute("aria-current", "true");
      state.oodBtn.setAttribute("aria-label", "Mẫu kiểm tra ngoài phân phối OOD (đang xem)");
    } else {
      state.oodBtn.removeAttribute("aria-current");
      state.oodBtn.setAttribute("aria-label", "Chọn mẫu kiểm tra ngoài phân phối OOD");
    }
  }

  return () => {
    LIB_STATE.delete(parentElement);
  };
}
