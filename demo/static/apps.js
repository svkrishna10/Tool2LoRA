/* The two mock apps. Each exposes render(root) and apply(call): the model's tool call is executed by
   animating the app's own UI (typing into fields, selecting options, pressing buttons), so every value
   on screen comes from the call the model produced. */

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function hash(s) { let h = 2166136261; for (const c of String(s)) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return Math.abs(h); }
function norm(s) { return String(s || "").toLowerCase().replace(/[^a-z0-9 ]/g, "").replace(/s\b/g, "").trim(); }

async function typeInto(input, value, wrap) {
  if (value === undefined || value === null) return;
  const box = wrap || input.closest(".field, .search");
  box && box.classList.add("active");
  input.scrollIntoView({ block: "nearest", behavior: "smooth" });
  input.value = "";
  const s = String(value);
  const step = Math.max(12, Math.min(45, 700 / Math.max(1, s.length)));
  for (const ch of s) { input.value += ch; await sleep(step); }
  await sleep(120);
  box && box.classList.remove("active");
}
async function press(el) { if (!el) return; el.scrollIntoView({ block: "nearest", behavior: "smooth" }); el.classList.remove("press"); void el.offsetWidth; el.classList.add("press"); await sleep(320); }
async function flash(el) { if (!el) return; el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash"); await sleep(250); }
function fmtWhen(s) {
  if (!s) return "";
  const d = new Date(s.length === 10 ? s + "T00:00:00" : s);
  if (isNaN(d)) return s;
  const opts = { weekday: "short", month: "short", day: "numeric" };
  return s.length === 10 ? d.toLocaleDateString("en-US", opts)
    : d.toLocaleDateString("en-US", opts) + ", " + d.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" });
}

/* ============================================================== CityRide */
const RIDE_TYPES = [
  { id: "standard", label: "Standard", e: "🚗", mult: 1.0, eta: 4, seats: 4 },
  { id: "shared", label: "Shared", e: "👥", mult: 0.72, eta: 7, seats: 2 },
  { id: "xl", label: "XL", e: "🚙", mult: 1.45, eta: 6, seats: 6 },
  { id: "luxury", label: "Luxury", e: "✨", mult: 2.1, eta: 9, seats: 4 },
];
const DRIVERS = ["Maria Lopez", "Noah Reed", "Grace Liu", "Ben Foster", "Anna Patel"];

const CityRide = {
  id: "cityride",
  chips: [
    "How much would a ride from Back Bay to Logan Airport cost?",
    "Estimate the fare for an XL ride from Cambridge to Logan Airport.",
    "Compare ride options from Cambridge to Logan Airport by price.",
    "Is there surge pricing at Fenway Park right now?",
    "Schedule an XL pickup at 12 Main Street to Logan Airport on December 5 at 06:00.",
    "Give my driver Maria Lopez five stars.",
    "I need the receipt for my ride with Maria Lopez on November 28, 2026.",
  ],
  render(root) {
    root.innerHTML = `
    <div class="cr">
      <div class="app-head"><span class="brand">CityRide</span><span class="avatar">👤</span></div>
      <div class="map">${mapSvg()}</div>
      <div class="cr-sheet">
        <div class="field"><span class="k">Pickup</span><input id="cr-from" placeholder="Current location"></div>
        <div class="field"><span class="k">To</span><input id="cr-to" placeholder="Where to?"></div>
        <div class="field"><span class="k">When</span><input id="cr-when" placeholder="Now"></div>
        <div class="ride-types">${RIDE_TYPES.map((r) => `<button class="rt" data-rt="${r.id}"><span class="e">${r.e}</span>${r.label}</button>`).join("")}</div>
        <button class="cr-btn" id="cr-go">Choose ride</button>
        <div id="cr-out"></div>
      </div>
    </div>`;
  },
  async apply(call) {
    const a = call.arguments || {};
    const $ = (id) => document.getElementById(id);
    const out = $("cr-out");
    out.innerHTML = "";
    const setType = async (t) => {
      if (!t) return;
      document.querySelectorAll(".rt").forEach((b) => b.classList.toggle("on", b.dataset.rt === t));
      await flash(document.querySelector(`.rt[data-rt="${t}"]`));
    };
    const route = (show) => { const r = document.getElementById("route"); if (r) r.style.opacity = show ? 1 : 0; ["pinA", "pinB"].forEach((p) => { const el = document.getElementById(p); if (el) el.style.opacity = show ? 1 : 0; }); };
    const price = (o, d, t, surge) => { const base = 9 + (hash(o + "|" + d) % 3200) / 100; const rt = RIDE_TYPES.find((r) => r.id === t) || RIDE_TYPES[0]; return (base * rt.mult * (surge || 1)).toFixed(2); };

    switch (call.name) {
      case "estimate_ride_fare": {
        await typeInto($("cr-from"), a.origin); await typeInto($("cr-to"), a.destination);
        await setType(a.ride_type || "standard"); route(true);
        const t = RIDE_TYPES.find((r) => r.id === (a.ride_type || "standard"));
        out.innerHTML = `<div class="card-r"><div class="row"><div><h5>${t.e} ${t.label} fare estimate</h5>
          <div class="muted">${esc(a.origin)} → ${esc(a.destination)}${a.surge_multiplier ? ` · ${a.surge_multiplier}x surge` : ""}</div></div>
          <div class="big">$${price(a.origin, a.destination, t.id, a.surge_multiplier)}</div></div></div>`;
        break;
      }
      case "compare_ride_options": {
        await typeInto($("cr-from"), a.origin); await typeInto($("cr-to"), a.destination); route(true);
        if (a.ride_type) await setType(a.ride_type);
        const basis = a.comparison_basis || "price";
        const rows = RIDE_TYPES.map((r) => ({ ...r, p: +price(a.origin, a.destination, r.id), min: 18 + (hash(a.origin + r.id) % 14), rating: (4.5 + (hash(r.id + a.destination) % 50) / 100).toFixed(2) }));
        const key = { price: (r) => r.p, duration: (r) => r.min, rating: (r) => -r.rating, features: (r) => -r.seats }[basis] || ((r) => r.p);
        rows.sort((x, y) => key(x) - key(y));
        out.innerHTML = `<div class="card-r"><h5>Compared by ${esc(basis)}</h5>${rows.map((r, i) => `
          <div class="row" style="padding:7px 0;border-top:1px solid #f0f1f4;${i === 0 ? "font-weight:700" : ""}">
          <span>${r.e} ${r.label}${i === 0 ? ' <span class="pill" style="background:#e6f0ff;color:#1d6bff">best</span>' : ""}</span>
          <span class="muted">${r.min} min · ★${r.rating} · ${r.seats} seats</span><span>$${r.p.toFixed(2)}</span></div>`).join("")}</div>`;
        break;
      }
      case "find_nearby_drivers": {
        await typeInto($("cr-from"), a.pickup_location); if (a.start_time) await typeInto($("cr-when"), fmtWhen(a.start_time));
        if (a.ride_type) await setType(a.ride_type);
        cars(true);
        out.innerHTML = `<div class="card-r"><h5>${3 + (hash(a.pickup_location) % 3)} drivers near ${esc(a.pickup_location)}</h5>${DRIVERS.slice(0, 3).map((d, i) => `
          <div class="row" style="padding:6px 0"><span>🚗 ${d}</span><span class="muted">${2 + i * 2} min away</span></div>`).join("")}</div>`;
        break;
      }
      case "detect_surge_pricing": {
        await typeInto($("cr-from"), a.pickup_location); if (a.start_time) await typeInto($("cr-when"), fmtWhen(a.start_time));
        if (a.ride_type) await setType(a.ride_type);
        const s = 1 + (hash(a.pickup_location) % 9) / 10;
        out.innerHTML = `<div class="card-r"><div class="row"><div><h5>Surge check · ${esc(a.pickup_location)}</h5>
          <div class="muted">${s > 1.3 ? "High demand nearby" : "Demand is normal"}</div></div>
          <span class="pill" style="font-size:15px;background:${s > 1.3 ? "#fff1e6;color:#c2410c" : "#e9f8f0;color:#138a55"}">${s.toFixed(1)}x</span></div></div>`;
        break;
      }
      case "schedule_ride_pickup": {
        await typeInto($("cr-from"), a.pickup_location); await typeInto($("cr-to"), a.destination);
        await typeInto($("cr-when"), fmtWhen(a.start_time)); await setType(a.ride_type || "standard"); route(true);
        const btn = $("cr-go"); btn.textContent = "Schedule ride"; await press(btn);
        const t = RIDE_TYPES.find((r) => r.id === (a.ride_type || "standard"));
        out.innerHTML = `<div class="card-r" style="border:2px solid #1d6bff"><h5>✅ Ride scheduled</h5>
          <div>${t.e} ${t.label} · ${esc(fmtWhen(a.start_time))}</div>
          <div class="muted">${esc(a.pickup_location)} → ${esc(a.destination)} · est. $${price(a.pickup_location, a.destination, t.id)}</div></div>`;
        break;
      }
      case "track_ride_arrival": {
        await typeInto($("cr-from"), a.pickup_location); route(true); cars(false);
        out.innerHTML = `<div class="card-r"><div class="row"><div><h5>${esc(a.driver_name)} is on the way</h5>
          <div class="muted">Grey Toyota Camry · 7KX 214 · picking up at ${esc(a.pickup_location)}</div></div>
          <div class="big" id="eta">4 min</div></div></div>`;
        animateCar(); break;
      }
      case "rate_ride_experience": {
        const n = Math.max(1, Math.min(5, Math.round(+a.ride_rating || 5)));
        out.innerHTML = `<div class="card-r" style="text-align:center"><h5>Rate your ride with ${esc(a.driver_name)}</h5>
          <div class="stars" id="stars">${"★★★★★".split("").map((s) => `<span>${s}</span>`).join("")}</div>
          ${a.ride_distance_km ? `<div class="muted">${a.ride_distance_km} km trip</div>` : ""}<div class="muted" id="thanks"></div></div>`;
        const st = document.querySelectorAll("#stars span");
        for (let i = 0; i < n; i++) { st[i].classList.add("on"); await sleep(160); }
        document.getElementById("thanks").textContent = "Thanks! Your rating was sent.";
        break;
      }
      case "retrieve_ride_receipt": {
        out.innerHTML = `<div class="card-r"><div class="row"><h5>🧾 Receipt</h5><span class="muted">${esc(fmtWhen(a.transaction_date))}</span></div>
          <div class="row"><span class="muted">Driver</span><span>${esc(a.driver_name)}</span></div>
          ${a.ride_distance_km ? `<div class="row"><span class="muted">Distance</span><span>${a.ride_distance_km} km</span></div>` : ""}
          <div class="row"><span class="muted">Total</span><span class="big">$${price(a.driver_name, a.transaction_date, "standard")}</span></div></div>`;
        break;
      }
      default:
        out.innerHTML = `<div class="card-r"><h5>Unsupported action</h5><div class="muted">${esc(call.name)}</div></div>`;
    }
    out.scrollIntoView({ block: "end", behavior: "smooth" });
  },
};

function mapSvg() {
  const roads = [];
  for (let i = 0; i < 9; i++) roads.push(`<line x1="${i * 50 - 20}" y1="0" x2="${i * 50 + 30}" y2="260" stroke="#fff" stroke-width="${i % 3 ? 5 : 9}"/>`);
  for (let j = 0; j < 6; j++) roads.push(`<line x1="0" y1="${j * 48 + 10}" x2="390" y2="${j * 48 - 10}" stroke="#fff" stroke-width="${j % 2 ? 5 : 8}"/>`);
  return `<svg viewBox="0 0 390 260" preserveAspectRatio="xMidYMid slice">
    <rect width="390" height="260" fill="#e5e9ef"/><rect x="250" y="20" width="110" height="70" rx="10" fill="#d4ead9"/>
    <path d="M0 210 Q120 180 200 230 T390 200 L390 260 L0 260Z" fill="#cfe1f5"/>${roads.join("")}
    <path id="route" d="M80 190 C 140 150, 190 150, 230 110 S 300 70, 315 60" stroke="#1d6bff" stroke-width="5" fill="none" stroke-dasharray="10 7" style="opacity:0;transition:opacity .5s"/>
    <g id="pinA" style="opacity:0;transition:opacity .4s"><circle cx="80" cy="190" r="9" fill="#15181e"/><circle cx="80" cy="190" r="3.5" fill="#fff"/></g>
    <g id="pinB" style="opacity:0;transition:opacity .4s"><rect x="307" y="52" width="16" height="16" fill="#1d6bff"/><rect x="312" y="57" width="6" height="6" fill="#fff"/></g>
    <g id="cars" style="opacity:0;transition:opacity .4s">${[[60, 150], [120, 205], [40, 220], [150, 170]].map(([x, y]) => `<text x="${x}" y="${y}" font-size="18">🚗</text>`).join("")}</g>
    <text id="mycar" x="300" y="70" font-size="20" style="opacity:0">🚗</text></svg>`;
}
function cars(show) { const c = document.getElementById("cars"); if (c) c.style.opacity = show ? 1 : 0; }
async function animateCar() {
  const car = document.getElementById("mycar"), path = document.getElementById("route"), eta = document.getElementById("eta");
  if (!car || !path) return;
  car.style.opacity = 1;
  const L = path.getTotalLength();
  for (let i = 0; i <= 60; i++) {
    const p = path.getPointAtLength(L * (1 - i / 60));
    car.setAttribute("x", p.x - 10); car.setAttribute("y", p.y + 6);
    if (eta && i % 15 === 0) eta.textContent = `${Math.max(1, 4 - i / 15)} min`;
    await sleep(60);
  }
  if (eta) eta.textContent = "Arrived";
}

/* ============================================================== SnackRun */
const RESTAURANTS = [
  { name: "Casa Verde", cuisine: "mexican", e: "🌯", bg: "#fff1e0", mins: 22, price: 2, rating: 4.7, menu: {
    mains: [["Veggie Burrito", 11.5], ["Chicken Tacos", 12], ["Bean Bowl", 10.5], ["Carne Asada Burrito", 14]],
    sides: [["Chips & Guac", 5.5], ["Elote", 4.5]], drinks: [["Horchata", 3.5], ["Agua Fresca", 3.5], ["Mexican Coke", 3]],
    desserts: [["Churros", 5], ["Tres Leches", 6.5]] } },
  { name: "Bangkok Bites", cuisine: "thai", e: "🍜", bg: "#eaf7ea", mins: 28, price: 2, rating: 4.6, menu: {
    mains: [["Pad Thai", 13], ["Green Curry", 14], ["Drunken Noodles", 13.5]], sides: [["Spring Rolls", 6], ["Sticky Rice", 3]],
    drinks: [["Thai Iced Tea", 4], ["Coconut Water", 3.5]], desserts: [["Mango Sticky Rice", 7]] } },
  { name: "Sakura Sushi", cuisine: "japanese", e: "🍣", bg: "#fdebef", mins: 35, price: 3, rating: 4.8, menu: {
    mains: [["Salmon Sushi Set", 22], ["Spicy Tuna Roll", 12], ["Chicken Ramen", 15]], sides: [["Edamame", 5], ["Miso Soup", 3.5]],
    drinks: [["Green Tea", 2.5], ["Ramune", 4]], desserts: [["Mochi Ice Cream", 6]] } },
  { name: "Nonna's Kitchen", cuisine: "italian", e: "🍝", bg: "#fdf3e1", mins: 30, price: 2, rating: 4.5, menu: {
    mains: [["Margherita Pizza", 14], ["Spaghetti Carbonara", 16], ["Lasagna", 17]], sides: [["Garlic Bread", 5], ["Caesar Salad", 8]],
    drinks: [["San Pellegrino", 3], ["Espresso", 3]], desserts: [["Tiramisu", 7.5], ["Cannoli", 5]] } },
  { name: "Spice Route", cuisine: "indian", e: "🍛", bg: "#fff4dc", mins: 33, price: 2, rating: 4.6, menu: {
    mains: [["Butter Chicken", 16], ["Chana Masala", 13], ["Lamb Biryani", 18]], sides: [["Garlic Naan", 3.5], ["Samosas", 6]],
    drinks: [["Mango Lassi", 4.5], ["Masala Chai", 3]], desserts: [["Gulab Jamun", 5.5]] } },
  { name: "Liberty Burger", cuisine: "american", e: "🍔", bg: "#f1ecff", mins: 18, price: 1, rating: 4.4, menu: {
    mains: [["Classic Burger", 11], ["Veggie Burger", 11], ["Chicken Sandwich", 12]], sides: [["Fries", 4], ["Onion Rings", 5]],
    drinks: [["Milkshake", 6], ["Lemonade", 3.5]], desserts: [["Brownie", 4.5]] } },
  { name: "Golden Wok", cuisine: "chinese", e: "🥡", bg: "#ffeaea", mins: 25, price: 1, rating: 4.3, menu: {
    mains: [["Kung Pao Chicken", 13], ["Beef Lo Mein", 13.5], ["Mapo Tofu", 12]], sides: [["Dumplings", 7], ["Egg Rolls", 5]],
    drinks: [["Jasmine Tea", 2.5]], desserts: [["Sesame Balls", 5]] } },
  { name: "Olive & Thyme", cuisine: "mediterranean", e: "🥙", bg: "#eef6e6", mins: 26, price: 2, rating: 4.7, menu: {
    mains: [["Falafel Wrap", 11], ["Chicken Shawarma", 13.5], ["Halloumi Bowl", 14]], sides: [["Hummus & Pita", 6], ["Tabbouleh", 5.5]],
    drinks: [["Mint Lemonade", 4]], desserts: [["Baklava", 5.5]] } },
];
const SECTIONS = ["mains", "sides", "drinks", "desserts"];
const sr = { view: "browse", rest: null, section: "mains", cart: [], order: null };

function findRest(name) {
  const n = norm(name);
  let r = RESTAURANTS.find((x) => norm(x.name) === n) || RESTAURANTS.find((x) => norm(x.name).includes(n) || n.includes(norm(x.name)));
  if (!r && name) { // a restaurant the demo data doesn't know: show it anyway with a generic menu
    r = { name, cuisine: "", e: "🍽️", bg: "#eef0f4", mins: 25, price: 2, rating: 4.5, menu: JSON.parse(JSON.stringify(RESTAURANTS[0].menu)) };
    RESTAURANTS.push(r);
  }
  return r;
}
function findItem(rest, item) {
  const n = norm(item);
  for (const s of SECTIONS) for (const it of rest.menu[s] || []) if (norm(it[0]) === n || norm(it[0]).includes(n) || n.includes(norm(it[0]))) return { section: s, it };
  return null;
}

const SnackRun = {
  id: "snackrun",
  chips: [
    "I'm craving a veggie burrito, anything under $15?",
    "Find me pad thai that can get here within 30 minutes.",
    "I want sushi, Japanese food under $25.",
    "Show me the desserts at Casa Verde.",
    "Add two churros from Casa Verde with extra cinnamon.",
    "Check out with priority delivery and a 15% tip.",
    "Where is my order SR-48213?",
    "Give order SR-48213 five stars, the food was hot.",
  ],
  render(root) {
    root.innerHTML = `<div class="sr"><div class="app-head"><span class="brand">SnackRun</span><span class="avatar">🛵</span></div>
      <div id="sr-body"></div><button class="cart-fab hidden" id="cart-fab"></button></div>`;
    this.show("browse");
  },
  cartBadge() {
    const fab = document.getElementById("cart-fab"); if (!fab) return;
    const n = sr.cart.reduce((s, c) => s + c.qty, 0), tot = sr.cart.reduce((s, c) => s + c.qty * c.price, 0);
    fab.classList.toggle("hidden", n === 0); fab.textContent = `🛒 ${n} · $${tot.toFixed(2)}`;
  },
  show(view, opts = {}) {
    sr.view = view;
    const body = document.getElementById("sr-body"); if (!body) return;
    if (view === "browse") {
      body.innerHTML = `<div class="search"><span>🔍</span><input id="sr-q" placeholder="Search dishes or restaurants"></div>
        <div class="filters" id="sr-f">${["mexican", "italian", "indian", "thai", "japanese", "american", "chinese", "mediterranean"].map((c) => `<button class="fchip" data-c="${c}">${c[0].toUpperCase() + c.slice(1)}</button>`).join("")}
        <button class="fchip" id="f-price">Under $—</button><button class="fchip" id="f-time">≤ — min</button></div>
        <div class="rests" id="sr-list">${RESTAURANTS.slice(0, 8).map(restCard).join("")}</div>`;
    } else if (view === "rest") {
      const r = sr.rest;
      body.innerHTML = `<div class="cover" style="background:${r.bg}">${r.e}</div>
        <div style="padding:12px 16px 4px"><b style="font-size:20px">${esc(r.name)}</b><div class="muted">${r.cuisine ? r.cuisine + " · " : ""}★ ${r.rating} · ${r.mins} min</div></div>
        <div class="tabs">${SECTIONS.map((s) => `<button class="tab ${s === sr.section ? "on" : ""}" data-s="${s}">${s[0].toUpperCase() + s.slice(1)}</button>`).join("")}</div>
        <div class="items" id="sr-items">${itemsHtml(r, sr.section)}</div>`;
    } else if (view === "checkout") {
      const tot = sr.cart.reduce((s, c) => s + c.qty * c.price, 0);
      body.innerHTML = `<div style="padding:4px 16px 16px"><h3 style="margin:6px 0 10px">Checkout</h3>
        <div class="card-r">${sr.cart.length ? sr.cart.map((c) => `<div class="row" style="padding:4px 0"><span>${c.qty}× ${esc(c.name)}<br><span class="muted">${esc(c.rest)}${c.note ? " · “" + esc(c.note) + "”" : ""}</span></span><span>$${(c.qty * c.price).toFixed(2)}</span></div>`).join("") : '<span class="muted">Cart is empty (demo will use a sample basket)</span>'}</div>
        <div class="muted">Tip for the courier</div><div class="seg-row" id="tips">${[0, 10, 15, 20, 25].map((t) => `<button class="opt" data-t="${t}">${t}%</button>`).join("")}</div>
        <div class="muted">Delivery</div><div class="seg-row" id="dopts">${["standard", "priority", "scheduled"].map((d) => `<button class="opt" data-d="${d}">${d[0].toUpperCase() + d.slice(1)}</button>`).join("")}</div>
        <div class="field"><span class="k">Time</span><input id="sr-time" placeholder="ASAP"></div>
        <div class="row" style="margin:8px 0"><span class="muted">Subtotal</span><b>$${(tot || 16.5).toFixed(2)}</b></div>
        <button class="sr-btn" id="place">Place order</button></div>`;
    } else if (view === "track") {
      body.innerHTML = `<div style="padding:4px 16px 16px"><h3 style="margin:6px 0 2px">Order ${esc(opts.id)}</h3><div class="muted">Arriving in about <b id="sr-eta">18</b> min</div>
        <div class="card-r"><div class="progress"><div id="sr-prog"></div></div>
        <ol class="track-steps" id="sr-steps"><li>Order confirmed</li><li>Kitchen is preparing</li><li>Courier picked it up</li><li>Arriving</li></ol></div>
        <div class="card-r"><div class="row"><span>🛵 Jordan · e-bike</span><span class="muted">★ 4.9</span></div></div></div>`;
    }
    this.cartBadge();
  },
  async apply(call) {
    const a = call.arguments || {};
    switch (call.name) {
      case "search_restaurants": {
        this.show("browse");
        await typeInto(document.getElementById("sr-q"), a.dish);
        if (a.cuisine) { const c = document.querySelector(`.fchip[data-c="${a.cuisine}"]`); c.classList.add("on"); await flash(c); }
        if (a.max_price) { const c = document.getElementById("f-price"); c.textContent = `Under $${a.max_price}`; c.classList.add("on"); await flash(c); }
        if (a.max_delivery_minutes) { const c = document.getElementById("f-time"); c.textContent = `≤ ${a.max_delivery_minutes} min`; c.classList.add("on"); await flash(c); }
        const words = norm(a.dish).split(" ").filter((w) => w.length > 2);
        let list = RESTAURANTS.filter((r) => (!a.cuisine || r.cuisine === a.cuisine) && (!a.max_delivery_minutes || r.mins <= a.max_delivery_minutes));
        const score = (r) => words.filter((w) => norm(r.name + " " + r.cuisine + " " + Object.values(r.menu).flat().map((x) => x[0]).join(" ")).includes(w)).length;
        list = list.map((r) => [score(r), r]).sort((x, y) => y[0] - x[0]);
        const hits = list.filter(([s]) => s > 0);
        const show = (hits.length ? hits : list).slice(0, 5);
        document.getElementById("sr-list").innerHTML = show.length ? show.map(([s, r], i) => restCard(r, a.max_price, i === 0 && s > 0)).join("")
          : `<div class="card-r"><h5>No matches nearby</h5><div class="muted">Try relaxing a filter.</div></div>`;
        break;
      }
      case "view_menu": {
        sr.rest = findRest(a.restaurant_name); sr.section = a.section || "mains"; this.show("rest");
        await flash(document.querySelector(`.tab[data-s="${sr.section}"]`)); break;
      }
      case "add_to_cart": {
        sr.rest = findRest(a.restaurant_name);
        let found = findItem(sr.rest, a.item_name);
        if (!found) { sr.rest.menu.mains.push([a.item_name, 9.5]); found = { section: "mains", it: sr.rest.menu.mains.at(-1) }; }
        sr.section = found.section; this.show("rest");
        await sleep(250);
        const row = [...document.querySelectorAll(".item")].find((el) => el.dataset.name === found.it[0]);
        row && row.classList.add("hit");
        const qty = Math.max(1, Math.min(20, +a.quantity || 1));
        for (let i = 0; i < qty; i++) {
          await press(row && row.querySelector(".add"));
          const ex = sr.cart.find((c) => c.name === found.it[0] && c.rest === sr.rest.name);
          ex ? ex.qty++ : sr.cart.push({ name: found.it[0], rest: sr.rest.name, price: found.it[1], qty: 1, note: "" });
          this.cartBadge();
        }
        if (a.special_instructions) {
          const c = sr.cart.find((c) => c.name === found.it[0]); c.note = a.special_instructions;
          const n = document.createElement("div"); n.className = "note"; n.textContent = "📝 " + a.special_instructions;
          row && row.querySelector("div").appendChild(n);
        }
        break;
      }
      case "checkout_order": {
        this.show("checkout"); await sleep(200);
        if (a.tip_percent !== undefined) { const b = document.querySelector(`#tips [data-t="${a.tip_percent}"]`) || addOpt("tips", "t", a.tip_percent, `${a.tip_percent}%`); b.classList.add("on"); await flash(b); }
        const d = a.delivery_option || (a.scheduled_time ? "scheduled" : "standard");
        const db = document.querySelector(`#dopts [data-d="${d}"]`); db.classList.add("on"); await flash(db);
        if (a.scheduled_time) await typeInto(document.getElementById("sr-time"), a.scheduled_time);
        await press(document.getElementById("place"));
        sr.order = "SR-" + String(10000 + (Date.now() % 90000)); sr.cart = [];
        this.show("track", { id: sr.order }); runTracking(); break;
      }
      case "track_order": { this.show("track", { id: a.order_id }); runTracking(); break; }
      case "rate_order": {
        this.show("track", { id: a.order_id });
        document.getElementById("sr-eta").textContent = "0";
        document.querySelectorAll("#sr-steps li").forEach((li) => li.classList.add("on"));
        document.getElementById("sr-prog").style.width = "100%";
        const body = document.getElementById("sr-body");
        const card = document.createElement("div"); card.className = "card-r"; card.style.margin = "0 16px 16px"; card.style.textAlign = "center";
        card.innerHTML = `<h5>How was order ${esc(a.order_id)}?</h5><div class="stars" id="stars">${"★★★★★".split("").map((s) => `<span>${s}</span>`).join("")}</div>
          <div class="field" style="margin-top:8px"><span class="k">Review</span><input id="sr-rev" placeholder="Optional"></div><div class="muted" id="thanks"></div>`;
        body.appendChild(card); card.scrollIntoView({ behavior: "smooth", block: "end" });
        const st = card.querySelectorAll("#stars span"); const n = Math.max(1, Math.min(5, +a.stars || 5));
        for (let i = 0; i < n; i++) { st[i].classList.add("on"); await sleep(160); }
        if (a.comment) await typeInto(document.getElementById("sr-rev"), a.comment);
        document.getElementById("thanks").textContent = "Thanks for rating!"; break;
      }
      default: {
        document.getElementById("sr-body").insertAdjacentHTML("afterbegin", `<div class="card-r" style="margin:10px 16px"><h5>Unsupported action</h5><div class="muted">${esc(call.name)}</div></div>`);
      }
    }
  },
};
function restCard(r, maxPrice, hit) {
  const cheap = Object.values(r.menu).flat().filter((x) => !maxPrice || x[1] <= maxPrice).length;
  return `<div class="rest ${hit ? "hit" : ""}"><div class="thumb" style="background:${r.bg}">${r.e}</div><div><b>${esc(r.name)}</b>
    <div class="muted">${r.cuisine ? r.cuisine + " · " : ""}★ ${r.rating} · ${r.mins} min · ${"$".repeat(r.price)}</div>
    ${maxPrice ? `<div class="muted">${cheap} items under $${maxPrice}</div>` : ""}</div></div>`;
}
function itemsHtml(r, s) {
  return (r.menu[s] || []).map(([n, p]) => `<div class="item" data-name="${esc(n)}"><div><div>${esc(n)}</div><div class="muted">$${p.toFixed(2)}</div></div><button class="add">+</button></div>`).join("")
    || '<div class="muted" style="padding:12px 0">Nothing in this section.</div>';
}
function addOpt(group, key, val, label) { const b = document.createElement("button"); b.className = "opt"; b.dataset[key] = val; b.textContent = label; document.getElementById(group).appendChild(b); return b; }
async function runTracking() {
  const steps = document.querySelectorAll("#sr-steps li"), prog = document.getElementById("sr-prog"), eta = document.getElementById("sr-eta");
  for (let i = 0; i < steps.length; i++) {
    await sleep(i ? 900 : 150); if (!document.body.contains(steps[i])) return;
    steps[i].classList.add("on"); prog.style.width = `${25 * (i + 1)}%`; eta.textContent = String(Math.max(1, 18 - i * 5));
  }
}

window.APP_UI = { cityride: CityRide, snackrun: SnackRun };
window.APP_STYLE = { cityride: { cls: "ride", e: "🚕" }, snackrun: { cls: "food", e: "🍔" } };
