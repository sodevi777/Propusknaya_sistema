/*!
 * Пропускная система университета
 * Copyright (c) 2026 @sodevi777 — Все права защищены (All Rights Reserved).
 * Несанкционированное копирование и распространение запрещены.
 */
const API = "/api";
const ROLE_LABEL = {
  student: "Студент",
  teacher: "Преподаватель",
  staff: "Сотрудник",
  operator: "Оператор",
  admin: "Администратор",
};

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
}

function showResult(id, type, text) {
  const el = document.getElementById(id);
  if (!el) return;
  el.className = "result " + type;
  el.textContent = text;
}

async function api(path, opts = {}) {
  const r = await fetch(API + path, { credentials: "include", ...opts });
  let data = {};
  try { data = await r.json(); } catch {}
  return { ok: r.ok, status: r.status, data };
}

// Один запрос /auth/me на страницу (раньше requireStaff и setupNav спрашивали дважды)
let _mePromise = null;
function currentUser() {
  if (!_mePromise) _mePromise = api("/auth/me").then(({ data }) => data.user || null);
  return _mePromise;
}

// Куда вернуться после входа: только наши страницы. Иначе ссылка вида
// login.html?next=javascript:... выполняла бы чужой код, а next=https://... уводила бы на чужой сайт
function safeNext(value, fallback = "register.html") {
  return /^[a-z]+\.html$/.test(value || "") ? value : fallback;
}

async function requireStaff(redirectLogin = true) {
  const u = await currentUser();
  if (!u) {
    if (redirectLogin) location.href = "login.html?next=" + encodeURIComponent(location.pathname.split("/").pop());
    return null;
  }
  if (u.must_change_password && !location.pathname.endsWith("login.html")) {
    location.href = "login.html?change=1";
    return null;
  }
  if (u.role !== "admin" && u.role !== "operator") {
    // На вход, а не в архив: архив тоже только для персонала — иначе бесконечная переадресация
    if (redirectLogin) location.href = "login.html";
    return null;
  }
  return u;
}

async function setupNav(active) {
  const user = await currentUser();
  document.querySelectorAll(".nav-links a").forEach(a => {
    if (a.getAttribute("href") === active) a.classList.add("active");
  });
  const btn = document.querySelector(".btn-login");
  const slot = document.getElementById("nav-user");
  if (!user) {
    if (btn) {
      btn.textContent = "Вход";
      btn.onclick = () => location.href = "login.html";
    }
    return user;
  }
  if (btn) {
    btn.textContent = "Выход";
    btn.onclick = async () => {
      await api("/auth/logout", { method: "POST" });
      location.href = "index.html";
    };
  }
  if (slot) {
    slot.innerHTML = `<span class="nav-who">${esc(user.name)} · ${esc(ROLE_LABEL[user.role] || user.role)}</span>`;
  }
  return user;
}
