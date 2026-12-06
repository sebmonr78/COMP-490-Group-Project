// DELTA Home's sign-in page: sign in, or make an account. The server keeps
// the account (web/account.py) and gives a cookie; then on to the app.

const $ = (q) => document.querySelector(q);
const $$ = (q) => [...document.querySelectorAll(q)];

function tab(which) {
  $$(".authTabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === which));
  $("#signIn").classList.toggle("hidden", which !== "in");
  $("#signUp").classList.toggle("hidden", which !== "up");
  (which === "in" ? $("#inEmail") : $("#upName")).focus();
}

$$(".authTabs button").forEach((b) => b.addEventListener("click", () => tab(b.dataset.tab)));

$$(".showPw").forEach((b) => b.addEventListener("click", () => {
  const box = $(`#${b.dataset.for}`);
  box.type = box.type === "password" ? "text" : "password";
  b.textContent = box.type === "password" ? "Show" : "Hide";
}));

async function send(path, body) {
  const asked = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" },
                                    body: JSON.stringify(body) });
  const got = await asked.json().catch(() => ({}));
  if (!asked.ok) throw new Error(got.error || "the server did not answer");
  return got;
}

function oops(box, words) {
  box.textContent = words.charAt(0).toUpperCase() + words.slice(1) + ".";
  box.classList.remove("hidden");
}

async function busy(button, words, work) {
  const was = button.textContent;
  button.disabled = true;
  button.innerHTML = `<span class="spinner small"></span>${words}`;
  try {
    await work();
  } finally {
    button.disabled = false;
    button.textContent = was;
  }
}

const into = () => { location.href = "home.html"; };

$("#signIn").addEventListener("submit", (event) => {
  event.preventDefault();
  $("#inError").classList.add("hidden");
  const email = $("#inEmail").value.trim();
  const password = $("#inPassword").value;
  if (!email || !password) return oops($("#inError"), "type your email and password");
  busy($("#inGo"), "Signing in…", async () => {
    try {
      await send("/api/login", { email, password, keep: $("#inKeep").checked });
      into();
    } catch (failure) {
      oops($("#inError"), failure.message);
      $("#inPassword").select();
    }
  });
});

// How strong the new password is: length and the kinds of character in it.
$("#upPassword").addEventListener("input", (event) => {
  const p = event.target.value;
  const kinds = [/[a-z]/, /[A-Z]/, /[0-9]/, /[^A-Za-z0-9]/].filter((r) => r.test(p)).length;
  const score = p.length < 8 ? 1 : Math.min(4, kinds + (p.length >= 12 ? 1 : 0));
  const bar = $("#upStrength");
  bar.style.width = p ? `${score * 25}%` : "0";
  bar.style.background = ["", "#e04848", "#eba01e", "#5b8cff", "#2eaa5a"][score];
});

$("#signUp").addEventListener("submit", (event) => {
  event.preventDefault();
  $("#upError").classList.add("hidden");
  const name = $("#upName").value.trim();
  const email = $("#upEmail").value.trim();
  const password = $("#upPassword").value;
  if (!name || !email || !password) return oops($("#upError"), "fill in your name, email and a password");
  if (password.length < 8) return oops($("#upError"), "the password needs at least 8 characters");
  if (password !== $("#upAgain").value) return oops($("#upError"), "the two passwords are not the same");
  busy($("#upGo"), "Creating your account…", async () => {
    try {
      await send("/api/register", { name, email, password });
      into();
    } catch (failure) {
      oops($("#upError"), failure.message);
    }
  });
});

// Nobody has an account on this computer yet: start with making one.
fetch("/api/me").then((a) => a.json()).then((got) => {
  if (got.id) return into();
  if (got.accounts === 0) {
    $("#upTitle").textContent = "Set up DELTA Home";
    $("#upWords").textContent = "Make the first account on this computer. Next you'll connect your drone.";
    tab("up");
  } else {
    $("#inEmail").focus();
  }
}).catch(() => $("#inEmail").focus());
