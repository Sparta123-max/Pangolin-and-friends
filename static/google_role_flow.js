// Shared Google Role Selection & Machine-Issued Ranger Account Flow

function ensureStyles() {
  if (document.getElementById("google-role-flow-styles")) return;
  const style = document.createElement("style");
  style.id = "google-role-flow-styles";
  style.textContent = `
    #role-flow-overlay {
      position: fixed;
      inset: 0;
      z-index: 10050;
      background: rgba(2, 8, 4, 0.88);
      backdrop-filter: blur(18px);
      display: none;
      align-items: center;
      justify-content: center;
      padding: 20px;
      font-family: "Be Vietnam Pro", "Segoe UI", sans-serif;
    }
    #role-flow-overlay.open {
      display: flex;
    }
    .rf-modal {
      width: 100%;
      max-width: 640px;
      background: linear-gradient(155deg, rgba(14, 34, 17, 0.96), rgba(6, 17, 8, 0.98));
      border: 1px solid rgba(129, 199, 132, 0.28);
      border-radius: 22px;
      padding: 28px 26px;
      box-shadow: 0 28px 70px rgba(0, 0, 0, 0.7), 0 0 0 1px rgba(129, 199, 132, 0.08);
      color: #edf7ee;
      animation: rfPop 0.25s cubic-bezier(0.16, 1, 0.3, 1);
    }
    #role-flow-overlay button {
      width: auto;
      margin: 0;
      letter-spacing: normal;
    }
    @keyframes rfPop {
      from { opacity: 0; transform: translateY(10px) scale(0.98); }
      to { opacity: 1; transform: translateY(0) scale(1); }
    }
    .rf-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 5px 12px;
      border-radius: 999px;
      background: rgba(76, 175, 80, 0.14);
      border: 1px solid rgba(129, 199, 132, 0.26);
      color: #a5d6a7;
      font-size: 12px;
      font-weight: 600;
      margin-bottom: 14px;
      max-width: 100%;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .rf-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #66bb6a;
      flex-shrink: 0;
    }
    .rf-title {
      font-size: 21px;
      font-weight: 800;
      color: #edf7ee;
      margin: 0 0 6px;
      line-height: 1.3;
    }
    .rf-sub {
      font-size: 13.5px;
      color: rgba(200, 230, 205, 0.78);
      line-height: 1.55;
      margin: 0 0 20px;
    }
    .rf-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }
    @media (max-width: 560px) {
      .rf-grid { grid-template-columns: 1fr; }
    }
    #role-flow-overlay .rf-choice {
      width: 100%;
      margin: 0;
      text-align: left;
      background: rgba(255, 255, 255, 0.035);
      border: 1px solid rgba(129, 199, 132, 0.22);
      border-radius: 16px;
      padding: 18px 16px;
      color: inherit;
      font-family: inherit;
      cursor: pointer;
      transition: transform 0.18s ease, border-color 0.18s ease, background 0.18s ease, box-shadow 0.18s ease;
      display: flex;
      flex-direction: column;
      align-items: stretch;
      justify-content: flex-start;
      gap: 8px;
    }
    #role-flow-overlay .rf-choice:hover:not(:disabled) {
      transform: translateY(-2px);
      background: rgba(129, 199, 132, 0.1);
      border-color: rgba(129, 199, 132, 0.55);
      box-shadow: 0 10px 26px rgba(0, 0, 0, 0.35);
    }
    #role-flow-overlay .rf-choice.ranger {
      border-color: rgba(102, 187, 106, 0.38);
      background: linear-gradient(160deg, rgba(46, 125, 50, 0.22), rgba(27, 94, 32, 0.12));
    }
    #role-flow-overlay .rf-choice.ranger:hover:not(:disabled) {
      border-color: #81c784;
      background: linear-gradient(160deg, rgba(56, 142, 60, 0.32), rgba(27, 94, 32, 0.2));
    }
    #role-flow-overlay .rf-choice:disabled {
      opacity: 0.6;
      cursor: not-allowed;
    }
    .rf-choice-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .rf-icon {
      width: 38px;
      height: 38px;
      border-radius: 11px;
      background: rgba(129, 199, 132, 0.14);
      border: 1px solid rgba(129, 199, 132, 0.25);
      display: flex;
      align-items: center;
      justify-content: center;
      color: #a5d6a7;
    }
    .rf-choice.ranger .rf-icon {
      background: rgba(76, 175, 80, 0.24);
      color: #c8e6c9;
    }
    .rf-tag {
      font-size: 10.5px;
      font-weight: 700;
      padding: 3px 8px;
      border-radius: 999px;
      background: rgba(129, 199, 132, 0.16);
      color: #a5d6a7;
      border: 1px solid rgba(129, 199, 132, 0.28);
    }
    .rf-choice-title {
      font-size: 16px;
      font-weight: 700;
      color: #ffffff;
      margin-top: 2px;
    }
    .rf-choice-desc {
      font-size: 12.5px;
      color: rgba(200, 230, 205, 0.78);
      line-height: 1.5;
    }
    .rf-error {
      display: none;
      margin-top: 14px;
      padding: 10px 13px;
      border-radius: 10px;
      background: rgba(239, 83, 80, 0.16);
      border: 1px solid rgba(239, 83, 80, 0.35);
      color: #ffcdd2;
      font-size: 12.5px;
      font-weight: 500;
    }
    .rf-loading {
      display: none;
      margin-top: 14px;
      font-size: 13px;
      color: #a5d6a7;
      font-weight: 600;
      text-align: center;
    }
    .rf-cred-box {
      background: rgba(3, 10, 5, 0.7);
      border: 1px solid rgba(129, 199, 132, 0.28);
      border-radius: 14px;
      padding: 14px 16px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      margin-bottom: 18px;
    }
    .rf-cred-row {
      display: flex;
      flex-direction: row;
      flex-wrap: nowrap;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      padding-bottom: 10px;
      border-bottom: 1px solid rgba(129, 199, 132, 0.1);
    }
    .rf-cred-row:last-child {
      padding-bottom: 0;
      border-bottom: none;
    }
    .rf-cred-label {
      font-size: 12.5px;
      color: rgba(200, 230, 205, 0.72);
      font-weight: 500;
      white-space: nowrap;
      flex-shrink: 0;
    }
    .rf-cred-val-wrap {
      display: flex;
      flex-direction: row;
      flex-wrap: nowrap;
      align-items: center;
      justify-content: flex-end;
      gap: 10px;
      flex: 1;
      min-width: 0;
    }
    .rf-cred-val {
      font-size: 13.5px;
      font-weight: 700;
      color: #e8f5e9;
      white-space: nowrap;
      word-break: normal;
      overflow-x: auto;
      text-align: right;
    }
    #role-flow-overlay .rf-copy-btn {
      width: auto;
      margin: 0;
      padding: 5px 11px;
      font-size: 11.5px;
      font-weight: 600;
      border-radius: 7px;
      border: 1px solid rgba(129, 199, 132, 0.34);
      background: rgba(129, 199, 132, 0.14);
      color: #c8e6c9;
      cursor: pointer;
      font-family: inherit;
      white-space: nowrap;
      flex-shrink: 0;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      transition: background 0.15s ease;
    }
    #role-flow-overlay .rf-copy-btn:hover {
      background: rgba(129, 199, 132, 0.26);
    }
    .rf-actions {
      display: flex;
      flex-direction: row;
      flex-wrap: nowrap;
      gap: 10px;
    }
    #role-flow-overlay .rf-btn {
      flex: 1;
      width: auto;
      margin: 0;
      min-width: 0;
      padding: 12px 16px;
      border-radius: 12px;
      font-family: inherit;
      font-size: 13.5px;
      font-weight: 700;
      white-space: nowrap;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      border: 1px solid transparent;
      transition: transform 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
    }
    .rf-btn-primary {
      background: linear-gradient(135deg, #43a047, #2e7d32);
      color: #ffffff;
      box-shadow: 0 6px 20px rgba(46, 125, 50, 0.4);
    }
    .rf-btn-primary:hover {
      transform: translateY(-1px);
      box-shadow: 0 8px 24px rgba(46, 125, 50, 0.55);
    }
    .rf-btn-secondary {
      background: rgba(255, 255, 255, 0.05);
      border-color: rgba(129, 199, 132, 0.28);
      color: #c8e6c9;
    }
    .rf-btn-secondary:hover {
      background: rgba(129, 199, 132, 0.12);
    }
  `;
  document.head.appendChild(style);
}

function getOverlay() {
  ensureStyles();
  let overlay = document.getElementById("role-flow-overlay");
  if (!overlay) {
    overlay = document.createElement("div");
    overlay.id = "role-flow-overlay";
    overlay.innerHTML = `<div class="rf-modal" id="rf-modal-body"></div>`;
    document.body.appendChild(overlay);
  }
  return overlay;
}

function copyText(text, btn) {
  if (!navigator.clipboard) return;
  navigator.clipboard.writeText(text).then(() => {
    if (!btn) return;
    const orig = btn.textContent;
    btn.textContent = "Đã sao chép";
    setTimeout(() => { btn.textContent = orig; }, 1600);
  }).catch(() => { });
}

function renderRoleChoiceStep(modal, { user, currentRole, allowGuest = true, onSelected }) {
  const email = user.email || "";
  const extraHint = currentRole === "guest"
    ? "Tài khoản Google này hiện đang ở vai trò Khách. Bạn có thể tiếp tục dùng Khách hoặc chuyển sang Kiểm lâm để được cấp tài khoản."
    : "Vui lòng chọn vai trò của bạn sau khi đăng ký bằng tài khoản Google:";

  modal.innerHTML = `
    <div class="rf-pill"><span class="rf-dot"></span><span>Google: ${email}</span></div>
    <h2 class="rf-title">Chọn vai trò sử dụng hệ thống</h2>
    <p class="rf-sub">${extraHint}</p>
    <div class="rf-grid">
      <button type="button" class="rf-choice" id="rf-pick-guest">
        <div class="rf-choice-head">
          <div class="rf-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>
          </div>
          <span class="rf-tag">Tham quan</span>
        </div>
        <div class="rf-choice-title">Khách</div>
        <div class="rf-choice-desc">Xem trang chủ, Sổ tay Tê Tê, bản đồ sinh thái và trò chơi bảo tồn. Không truy cập Quét AI &amp; Đánh giá.</div>
      </button>
      <button type="button" class="rf-choice ranger" id="rf-pick-ranger">
        <div class="rf-choice-head">
          <div class="rf-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>
          </div>
          <span class="rf-tag">Máy cấp tài khoản</span>
        </div>
        <div class="rf-choice-title">Kiểm lâm</div>
        <div class="rf-choice-desc">Hệ thống sẽ cấp tài khoản Kiểm lâm riêng (Mã Kiểm lâm, tên đăng nhập &amp; mật khẩu) với toàn quyền quản trị.</div>
      </button>
    </div>
    <div class="rf-loading" id="rf-loading">Đang thiết lập tài khoản...</div>
    <div class="rf-error" id="rf-error"></div>
  `;

  const guestBtn = document.getElementById("rf-pick-guest");
  const rangerBtn = document.getElementById("rf-pick-ranger");
  const loadingEl = document.getElementById("rf-loading");
  const errEl = document.getElementById("rf-error");

  async function pick(role) {
    errEl.style.display = "none";
    guestBtn.disabled = true;
    rangerBtn.disabled = true;
    loadingEl.style.display = "block";
    loadingEl.textContent = role === "ranger"
      ? "Máy đang tạo và cấp tài khoản Kiểm lâm cho bạn..."
      : "Đang kích hoạt chế độ Khách...";

    try {
      const idToken = await user.getIdToken();
      const resp = await fetch("/api/auth/select-role", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id_token: idToken, role }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || "Không thể cập nhật vai trò.");
      }
      onSelected(data);
    } catch (err) {
      errEl.textContent = err.message || "Có lỗi xảy ra, vui lòng thử lại.";
      errEl.style.display = "block";
      guestBtn.disabled = false;
      rangerBtn.disabled = false;
      loadingEl.style.display = "none";
    }
  }

  guestBtn.onclick = () => pick("guest");
  rangerBtn.onclick = () => pick("ranger");
}

function renderRangerIssuedStep(modal, data, { onContinue }) {
  const acct = data.issued_account || {};
  const code = acct.ranger_code || "";
  const username = acct.username || "";
  const password = acct.password || "";
  const googleEmail = acct.google_email || data.email || "";

  const passwordDisplay = password
    ? `<span class="rf-cred-val" id="rf-pwd-val">${password}</span><button type="button" class="rf-copy-btn" id="rf-copy-pwd">Sao chép</button>`
    : `<span class="rf-cred-val" style="color:#a5d6a7;font-weight:600;">Đã cấp từ trước (dùng mật khẩu đã lưu hoặc Google)</span>`;

  modal.innerHTML = `
    <div class="rf-pill"><span class="rf-dot"></span><span>Cấp tài khoản Kiểm lâm thành công</span></div>
    <h2 class="rf-title">Tài Khoản Kiểm Lâm Đã Được Cấp</h2>
    <p class="rf-sub">Hệ thống đã khởi tạo tài khoản Kiểm lâm riêng và kích hoạt toàn quyền truy cập cho bạn. Hãy lưu lại thông tin dưới đây để đăng nhập bất cứ lúc nào:</p>
    <div class="rf-cred-box">
      <div class="rf-cred-row">
        <span class="rf-cred-label">Mã Kiểm lâm</span>
        <div class="rf-cred-val-wrap">
          <span class="rf-cred-val">${code}</span>
          <button type="button" class="rf-copy-btn" id="rf-copy-code">Sao chép</button>
        </div>
      </div>
      <div class="rf-cred-row">
        <span class="rf-cred-label">Tên đăng nhập</span>
        <div class="rf-cred-val-wrap">
          <span class="rf-cred-val">${username}</span>
          <button type="button" class="rf-copy-btn" id="rf-copy-user">Sao chép</button>
        </div>
      </div>
      <div class="rf-cred-row">
        <span class="rf-cred-label">Mật khẩu được cấp</span>
        <div class="rf-cred-val-wrap">${passwordDisplay}</div>
      </div>
      <div class="rf-cred-row">
        <span class="rf-cred-label">Google liên kết</span>
        <div class="rf-cred-val-wrap">
          <span class="rf-cred-val">${googleEmail}</span>
        </div>
      </div>
      <div class="rf-cred-row">
        <span class="rf-cred-label">Quyền hạn</span>
        <div class="rf-cred-val-wrap">
          <span class="rf-cred-val" style="color:#81c784;">Kiểm lâm (Toàn quyền Quét AI &amp; Đánh giá)</span>
        </div>
      </div>
    </div>
    <div class="rf-actions">
      ${password ? `<button type="button" class="rf-btn rf-btn-secondary" id="rf-copy-all">Sao chép toàn bộ</button>` : ""}
      <button type="button" class="rf-btn rf-btn-primary" id="rf-enter-app">Vào Hệ Thống Ngay</button>
    </div>
  `;

  const copyCodeBtn = document.getElementById("rf-copy-code");
  const copyUserBtn = document.getElementById("rf-copy-user");
  const copyPwdBtn = document.getElementById("rf-copy-pwd");
  const copyAllBtn = document.getElementById("rf-copy-all");
  const enterBtn = document.getElementById("rf-enter-app");

  if (copyCodeBtn) copyCodeBtn.onclick = () => copyText(code, copyCodeBtn);
  if (copyUserBtn) copyUserBtn.onclick = () => copyText(username, copyUserBtn);
  if (copyPwdBtn) copyPwdBtn.onclick = () => copyText(password, copyPwdBtn);
  if (copyAllBtn) {
    copyAllBtn.onclick = () => {
      const summary = `Tài khoản Kiểm lâm TeTe\nMã Kiểm lâm: ${code}\nTên đăng nhập: ${username}\nMật khẩu: ${password}\nGoogle liên kết: ${googleEmail}`;
      copyText(summary, copyAllBtn);
    };
  }
  enterBtn.onclick = () => {
    const overlay = getOverlay();
    overlay.classList.remove("open");
    if (typeof onContinue === "function") onContinue(data);
    else window.location.href = "/";
  };
}

export async function openGoogleRoleChooser(user, { currentRole = "pending", onComplete = null } = {}) {
  const overlay = getOverlay();
  const modal = document.getElementById("rf-modal-body");
  overlay.classList.add("open");

  renderRoleChoiceStep(modal, {
    user,
    currentRole,
    onSelected: (result) => {
      localStorage.removeItem("tete_guest_mode");
      if (result.role === "ranger") {
        renderRangerIssuedStep(modal, result, {
          onContinue: (doneData) => {
            if (typeof onComplete === "function") onComplete(doneData);
            else window.location.href = "/";
          },
        });
      } else {
        overlay.classList.remove("open");
        if (typeof onComplete === "function") onComplete(result);
        else window.location.href = "/";
      }
    },
  });
}

export function formatFirebaseAuthError(err, fallback = "Xác thực thất bại. Vui lòng thử lại!") {
  const code = err?.code || "";
  const map = {
    "auth/invalid-credential": "Email hoặc mật khẩu không chính xác!",
    "auth/wrong-password": "Mật khẩu không chính xác!",
    "auth/user-not-found": "Không tìm thấy tài khoản với email này!",
    "auth/email-already-in-use": "Email này đã được sử dụng.",
    "auth/invalid-email": "Địa chỉ email không hợp lệ!",
    "auth/weak-password": "Mật khẩu quá yếu, hãy dùng ít nhất 6 ký tự.",
    "auth/popup-closed-by-user": "Bạn đã đóng cửa sổ đăng nhập Google trước khi hoàn tất.",
    "auth/cancelled-popup-request": "Yêu cầu đăng nhập Google đã bị hủy.",
    "auth/popup-blocked": "Trình duyệt đang chặn cửa sổ bật lên (pop-up). Vui lòng cho phép pop-up và thử lại.",
    "auth/unauthorized-domain": "Tên miền hiện tại chưa được cấp phép trên Firebase Auth.",
    "auth/operation-not-allowed": "Phương thức đăng nhập này chưa được bật trên hệ thống.",
    "auth/account-exists-with-different-credential": "Email này đã được liên kết với phương thức đăng nhập khác.",
    "auth/too-many-requests": "Bạn đã thử quá nhiều lần. Vui lòng đợi một lát rồi thử lại.",
    "auth/network-request-failed": "Lỗi kết nối mạng. Vui lòng kiểm tra đường truyền và thử lại.",
  };
  if (code && map[code]) return map[code];
  if (err?.message && !String(err.message).startsWith("Firebase:")) return err.message;
  return fallback;
}

export async function handleGoogleAuthResult(user, { isRegisterFlow = false, onComplete = null } = {}) {
  const idToken = await user.getIdToken();
  const resp = await fetch("/api/auth/sync", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id_token: idToken }),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.error || "Không thể đồng bộ tài khoản.");
  }

  localStorage.removeItem("tete_guest_mode");

  const isGoogleProvider = (user.providerData || []).some((p) => p.providerId === "google.com");

  // Bắt buộc chọn Khách hoặc Kiểm lâm cho tài khoản Google mới chưa chọn vai trò,
  // hoặc khi đang ở luồng Đăng ký Google với tài khoản hiện là Khách.
  if ((isGoogleProvider || isRegisterFlow) && (data.needs_role_selection || (isRegisterFlow && data.role === "guest"))) {
    await openGoogleRoleChooser(user, {
      currentRole: data.role,
      onComplete,
    });
    return { pendingModal: true, data };
  }

  if (typeof onComplete === "function") onComplete(data);
  return { pendingModal: false, data };
}
