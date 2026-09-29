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

async function api(path, opts = {}) {
  const r = await fetch(API + path, { credentials: "include", ...opts });
  let data = {};
  try { data = await r.json(); } catch {}
  return { ok: r.ok, status: r.status, data };
}

async function currentUser() {
  const { data } = await api("/auth/me");
  return data.user || null;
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
    if (redirectLogin) location.href = "index.html";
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
