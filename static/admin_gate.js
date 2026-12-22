import { initializeApp } from "https://www.gstatic.com/firebasejs/10.11.0/firebase-app.js";
import { getAuth, onAuthStateChanged, signOut } from "https://www.gstatic.com/firebasejs/10.11.0/firebase-auth.js";

const firebaseConfig = {
  apiKey: "AIzaSyB2P5IXOSxwVPz9BKka5Z_VAHwO8f_woGY",
  authDomain: "test-7a841.firebaseapp.com",
  projectId: "test-7a841",
  storageBucket: "test-7a841.appspot.com",
  messagingSenderId: "174808059664",
  appId: "1:174808059664:web:056a7e95c67a8742041f95",
  measurementId: "G-P214QPV3MY",
};

const fbApp = initializeApp(firebaseConfig);
const auth = getAuth(fbApp);

function setProtectedVisibility(selectors, unlocked) {
  selectors.forEach((sel) => {
    document.querySelectorAll(sel).forEach((el) => {
      el.style.visibility = unlocked ? "visible" : "hidden";
      el.style.pointerEvents = unlocked ? "auto" : "none";
    });
  });
}

function showDeniedGate(titleText, descText, userEmail) {
  const gate = document.getElementById("admin-gate");
  if (!gate) return;
  gate.style.display = "flex";

  const titleEl = document.getElementById("admin-gate-title");
  const descEl = document.getElementById("admin-gate-desc");
  const actionsEl = document.getElementById("admin-gate-actions");
  if (titleEl) titleEl.textContent = titleText;
  if (descEl) descEl.textContent = descText;

  if (actionsEl) {
    actionsEl.innerHTML = "";
    const backBtn = document.createElement("a");
    backBtn.className = "gate-btn gate-btn-secondary";
    backBtn.href = "/";
    backBtn.textContent = "Về Trang chủ";
    actionsEl.appendChild(backBtn);

    if (userEmail) {
      const switchBtn = document.createElement("button");
      switchBtn.type = "button";
      switchBtn.className = "gate-btn gate-btn-primary";
      switchBtn.textContent = "Đăng xuất & Đổi tài khoản";
      switchBtn.onclick = () => {
        fetch("/api/auth/logout", { method: "POST" }).catch(() => {});
        signOut(auth).finally(() => {
          window.location.href = "/login";
        });
      };
      actionsEl.appendChild(switchBtn);
    } else {
      const loginBtn = document.createElement("a");
      loginBtn.className = "gate-btn gate-btn-primary";
      loginBtn.href = "/login";
      loginBtn.textContent = "Đăng nhập Quản trị viên";
      actionsEl.appendChild(loginBtn);
    }
  }
}

export function initAdminGate({ protectedSelectors = [], accountBtnId = "admin-account-btn", onAdminReady = null } = {}) {
  setProtectedVisibility(protectedSelectors, false);

  function unlockForAdmin(identity) {
    const gate = document.getElementById("admin-gate");
    if (gate) gate.style.display = "none";
    setProtectedVisibility(protectedSelectors, true);

    const accBtn = document.getElementById(accountBtnId);
    if (accBtn) {
      accBtn.style.display = "inline-flex";
      accBtn.textContent = "Đăng xuất";
      accBtn.onclick = () => {
        localStorage.removeItem("tete_guest_mode");
        fetch("/api/auth/logout", { method: "POST" })
          .catch(() => {})
          .finally(() => {
            signOut(auth).finally(() => {
              window.location.href = "/";
            });
          });
      };
    }

    if (typeof onAdminReady === "function") onAdminReady(identity);
  }

  onAuthStateChanged(auth, async (user) => {
    if (!user) {
      try {
        const statusResp = await fetch("/api/auth/status");
        const statusData = await statusResp.json().catch(() => ({}));
        if (statusResp.ok && statusData.authenticated && statusData.is_admin) {
          unlockForAdmin(statusData);
          return;
        }
      } catch (_) {}

      setProtectedVisibility(protectedSelectors, false);
      showDeniedGate(
        "Chỉ dành cho Quản trị viên",
        "Bạn đang xem ở chế độ Khách (chưa đăng nhập). Chỉ tài khoản Kiểm lâm / Quản trị viên mới có quyền truy cập trang này.",
        ""
      );
      return;
    }

    try {
      const idToken = await user.getIdToken();
      const resp = await fetch("/api/auth/sync", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id_token: idToken }),
      });
      const data = await resp.json().catch(() => ({}));

      if (resp.ok && data.is_admin) {
        unlockForAdmin(user);
      } else {
        setProtectedVisibility(protectedSelectors, false);
        showDeniedGate(
          "Không có quyền truy cập",
          `Tài khoản ${user.email || ""} hiện là tài khoản Khách, không có quyền Kiểm lâm / Quản trị viên để truy cập trang này.`,
          user.email || "guest"
        );
      }
    } catch (err) {
      setProtectedVisibility(protectedSelectors, false);
      showDeniedGate(
        "Không thể xác minh quyền Quản trị viên",
        "Đã xảy ra lỗi khi kiểm tra quyền truy cập. Vui lòng thử tải lại trang hoặc đăng nhập lại.",
        user.email || ""
      );
    }
  });
}
