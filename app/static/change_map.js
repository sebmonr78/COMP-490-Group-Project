/**
 * Module      : change_map.js  (Design: Scans page "map of what changed")
 * Date        : 2026-12-04
 * Programmer  : Sebastian
 *
 * Shows a scan's map picture -- as the Scans page always has, at its own
 * size -- with small marks laid over it for what changed since the scan
 * before. Used by the admin view's Scans page and the user view, so both
 * mark changes the same way.
 *
 *   moved        a small hollow ring where it was, a thin arrow, a dot where it is
 *   appeared     a green dot
 *   disappeared  a small red ring with a cross, where it was
 *   map area     a thin blue outline the size of the change (dashed: something is gone)
 *
 * Colours follow the change badges in the tables (moved amber, appeared
 * green, disappeared red), so a row and its mark read as the same thing.
 *
 * Data: GET /api/sessions/{id}/change-map -- the picture's URL, where its
 * edges are on the map (metres), and the changes, all on that scan's map.
 *
 * The picture is a plain <img>. Over it lies an SVG of exactly its size whose
 * coordinates ARE the map's, in metres (SVG's y runs down and the map's up,
 * so every y is drawn as -y): each change is drawn at its own x, y with no
 * conversion. Mark sizes are given in screen pixels of the picture at its own
 * size (MARK_PX) and turned into metres once it has loaded, so marks stay
 * small whatever the house's size, and strokes stay thin when it scales.
 *
 * Use:
 *   const map = ChangeMap.draw(element, data, {onHover(id), onPick(id)});
 *   map.highlight(id)   light one change up (null: none)
 *   map.pulse(id)       flash it, to show where it is
 *   map.filter(type)    show only one change_type ("all": every one)
 *
 * Marks are focusable (Tab), and Enter picks one, as a click does.
 */
(function () {
  "use strict";

  const SVG = "http://www.w3.org/2000/svg";
  const MARK_PX = 4.5;          // a mark's radius, in pixels of the picture at its own size
  const STROKE_PX = 1.5;        // line width, in screen pixels whatever the scale
  let instances = 0;

  const STYLE = `
    .change-map .frame { position: relative; display: inline-block; max-width: 100%; vertical-align: top; }
    .change-map .frame img { display: block; max-width: 100%; height: auto; border: 1px solid #dbe1e6; border-radius: 8px; background: #fff; }
    .change-map .frame svg { position: absolute; inset: 1px; width: calc(100% - 2px); height: calc(100% - 2px); overflow: visible; }
    .change-map .mark { cursor: pointer; outline: none; transition: opacity 120ms; }
    .change-map .mark * { vector-effect: non-scaling-stroke; }
    .change-map .mark.dim { opacity: 0.2; }
    .change-map .mark .hit { fill: transparent; stroke: none; }
    .change-map .mark .halo { fill: none; stroke: #15212b; stroke-width: 1.5px; opacity: 0; }
    .change-map .mark .halo.back { stroke: #fff; stroke-width: 4px; }
    .change-map .mark.lit .halo, .change-map .mark:focus-visible .halo { opacity: 0.9; }
    .change-map .mark.pulse .halo { animation: change-map-pulse 0.9s ease-out 2; }
    @keyframes change-map-pulse { 0% { opacity: 1; } 100% { opacity: 0; } }
    @media (prefers-reduced-motion: reduce) { .change-map .mark.pulse .halo { animation: none; opacity: 1; } }
    .change-map-legend { display: flex; flex-wrap: wrap; gap: 0.3rem 0.9rem; margin: 0.4rem 0 0; padding: 0; list-style: none; font-size: 0.8rem; color: #5b6774; }
    .change-map-legend li { display: flex; align-items: center; gap: 0.3rem; }
    .change-map-legend svg { width: 0.85rem; height: 0.85rem; overflow: visible; }
    .change-map-legend svg * { vector-effect: non-scaling-stroke; }
  `;

  const COLOUR = {
    moved: "#b86e00",
    appeared: "#1f8a4c",
    disappeared: "#c0392b",
    area: "#2b5d9b",
  };

  function addStyle() {
    if (document.getElementById("change-map-style")) return;
    const style = document.createElement("style");
    style.id = "change-map-style";
    style.textContent = STYLE;
    document.head.appendChild(style);
  }

  function make(name, attributes, parent) {
    const element = document.createElementNS(SVG, name);
    for (const [key, value] of Object.entries(attributes || {})) element.setAttribute(key, value);
    if (parent) parent.appendChild(element);
    return element;
  }

  /** What a change is called on hover: "couch moved — Moved 1.4 m ...". */
  function title(change) {
    const what = change.label || "Area of the map";
    return what + " " + change.change_type + (change.description ? " — " + change.description : "");
  }

  /**
   * Draws one change into `group`. r is a mark's radius in metres (the map's
   * own units); strokes are in screen pixels (non-scaling).
   */
  function drawChange(group, change, r, arrowId) {
    const x = change.x, y = -change.y;
    const colour = COLOUR[change.change_type] || COLOUR.area;
    const line = { "stroke-width": STROKE_PX, "stroke-linecap": "round" };
    let halo;

    if (change.label === null && change.width) {
      // A patch of the map itself: a thin outline as big as it is
      const width = Math.max(change.width, r * 2), height = Math.max(change.height, r * 2);
      const appeared = change.change_type === "appeared";
      make("rect", { class: "hit", x: x - width / 2 - r, y: y - height / 2 - r, width: width + 2 * r, height: height + 2 * r }, group);
      make("rect", {
        x: x - width / 2, y: y - height / 2, width, height, rx: r * 0.4,
        fill: COLOUR.area, "fill-opacity": appeared ? 0.18 : 0.06, stroke: COLOUR.area,
        "stroke-dasharray": appeared ? "" : "3 2", ...line,
      }, group);
      halo = { name: "rect", x: x - width / 2 - r * 0.9, y: y - height / 2 - r * 0.9,
               width: width + r * 1.8, height: height + r * 1.8, rx: r * 0.8 };
    } else {
      make("circle", { class: "hit", cx: x, cy: y, r: r * 2.4 }, group);
      if (change.change_type === "moved" && change.from_x !== undefined) {
        const fx = change.from_x, fy = -change.from_y;
        const dx = x - fx, dy = y - fy, length = Math.hypot(dx, dy) || 1;
        make("circle", { cx: fx, cy: fy, r: r * 0.85, fill: "#fff", "fill-opacity": 0.8, stroke: colour, ...line }, group);
        if (length > 3 * r) {
          make("line", {
            x1: fx + dx / length * r * 0.85, y1: fy + dy / length * r * 0.85,
            x2: x - dx / length * r * 1.6, y2: y - dy / length * r * 1.6,
            stroke: colour, "stroke-dasharray": "4 3", "marker-end": `url(#${arrowId})`, ...line,
          }, group);
        }
        make("circle", { cx: x, cy: y, r, fill: colour, stroke: "#fff", ...line }, group);
      } else if (change.change_type === "disappeared") {
        make("circle", { cx: x, cy: y, r, fill: "#fff", "fill-opacity": 0.85, stroke: colour, ...line }, group);
        const k = r * 0.5;
        make("path", { d: `M${x - k} ${y - k}L${x + k} ${y + k}M${x + k} ${y - k}L${x - k} ${y + k}`,
                       stroke: colour, ...line }, group);
      } else {
        make("circle", { cx: x, cy: y, r, fill: colour, stroke: "#fff", ...line }, group);
      }
      halo = { name: "circle", cx: x, cy: y, r: r * 1.9 };
    }

    // The highlight ring, under the mark: white under dark, so it shows on
    // floor and on walls alike
    const { name, ...shape } = halo;
    const first = group.querySelector(":scope > :not(title):not(.hit)");
    group.insertBefore(make(name, { class: "halo", ...shape }), first);
    group.insertBefore(make(name, { class: "halo back", ...shape }), group.querySelector(":scope > .halo"));
  }

  /**
   * Shows the picture in `element` (emptied first) and marks the changes on it.
   *
   * @param {HTMLElement} element  where it goes
   * @param {object} data          the change-map answer: picture, bounds, changes
   * @param {object} [options]     onHover(id or null), onPick(id)
   * @returns {object}             highlight(id), pulse(id), filter(type)
   */
  function draw(element, data, options = {}) {
    addStyle();
    instances += 1;
    const arrowId = "change-map-arrow-" + instances;
    const { x0, x1, y0, y1 } = data.bounds;

    element.replaceChildren();
    element.classList.add("change-map");

    const frame = document.createElement("div");
    frame.className = "frame";
    const image = document.createElement("img");
    image.alt = `Map of this scan, ${data.changes.length} change${data.changes.length === 1 ? "" : "s"} marked`;
    const svg = make("svg", { viewBox: `${x0} ${-y1} ${x1 - x0} ${y1 - y0}`, preserveAspectRatio: "none",
                              "aria-hidden": "true" });
    frame.append(image, svg);
    element.appendChild(frame);
    if (data.changes.length) element.appendChild(legend(data.changes));

    const marks = new Map();
    let shownType = "all", litId = null;

    function paint() {
      // Metres per pixel of the picture at its own size
      const perPixel = (x1 - x0) / (image.naturalWidth || 400);
      const r = MARK_PX * perPixel;

      const defs = make("defs", {}, svg);
      const arrow = make("marker", { id: arrowId, viewBox: "0 0 10 10", refX: 5, refY: 5,
                                     markerWidth: 5, markerHeight: 5, markerUnits: "userSpaceOnUse",
                                     orient: "auto-start-reverse" }, defs);
      arrow.setAttribute("markerWidth", r * 1.8);
      arrow.setAttribute("markerHeight", r * 1.8);
      make("path", { d: "M0 0L10 5L0 10z", fill: COLOUR.moved }, arrow);

      // Patches of map first, so object marks sit on top of them
      const ordered = [...data.changes].sort((a, b) => (a.label === null ? 0 : 1) - (b.label === null ? 0 : 1));
      for (const change of ordered) {
        if (change.x === null || change.y === null) continue;
        const group = make("g", { class: "mark", tabindex: 0, "data-change": change.change_id,
                                  "data-type": change.change_type, role: "button",
                                  "aria-label": title(change) }, svg);
        make("title", {}, group).textContent = title(change);
        drawChange(group, change, r, arrowId);
        marks.set(change.change_id, group);

        const hover = id => options.onHover && options.onHover(id);
        group.addEventListener("mouseenter", () => hover(change.change_id));
        group.addEventListener("mouseleave", () => hover(null));
        group.addEventListener("focus", () => hover(change.change_id));
        group.addEventListener("blur", () => hover(null));
        group.addEventListener("click", () => options.onPick && options.onPick(change.change_id));
        group.addEventListener("keydown", event => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            if (options.onPick) options.onPick(change.change_id);
          }
        });
      }
      api.highlight(litId);
    }

    const api = {
      highlight(id) {
        litId = id;
        for (const [key, group] of marks) {
          const visible = shownType === "all" || group.dataset.type === shownType;
          group.classList.toggle("lit", key === id);
          group.classList.toggle("dim", !visible || (id !== null && id !== undefined && key !== id));
        }
      },
      pulse(id) {
        const group = marks.get(id);
        if (!group) return;
        group.classList.remove("pulse");
        void group.getBBox();                      // restart the animation
        group.classList.add("pulse");
        setTimeout(() => group.classList.remove("pulse"), 1900);
      },
      filter(type) {
        shownType = type;
        api.highlight(null);
      },
    };

    image.addEventListener("load", paint, { once: true });
    image.addEventListener("error", () => { element.replaceChildren(); }, { once: true });
    image.src = data.picture;
    return api;
  }

  /** The key under the map: only the kinds of mark this map has. */
  function legend(changes) {
    const list = document.createElement("ul");
    list.className = "change-map-legend";
    const kinds = [
      ["moved", c => c.change_type === "moved" && c.label !== null, "Moved"],
      ["appeared", c => c.change_type === "appeared" && c.label !== null, "Appeared"],
      ["disappeared", c => c.change_type === "disappeared" && c.label !== null, "Disappeared"],
      ["area-appeared", c => c.label === null && c.change_type === "appeared", "Map area changed: something is there now"],
      ["area-disappeared", c => c.label === null && c.change_type === "disappeared", "Map area changed: something is gone"],
    ];
    for (const [kind, test, text] of kinds) {
      if (!changes.some(test)) continue;
      const item = document.createElement("li");
      const icon = make("svg", { viewBox: "-1 -1 2 2", "aria-hidden": "true" });
      const sample = kind.startsWith("area")
        ? { change_type: kind.slice(5), label: null, x: 0, y: 0, width: 1.4, height: 1.4 }
        : { change_type: kind, label: "x", x: 0, y: 0 };
      drawChange(icon, sample, 0.62, "");
      for (const extra of icon.querySelectorAll(".halo, .hit")) extra.remove();
      item.append(icon, document.createTextNode(text));
      list.appendChild(item);
    }
    return list;
  }

  window.ChangeMap = { draw };
})();
