import { useEffect, useMemo, useState } from 'react';
import TopBar from '../components/TopBar.jsx';
import { api } from '../api.js';

function CustomConfirmModal({ title, message, confirmLabel = 'Confirm', busyLabel = 'Working...', busy = false, onCancel, onConfirm }) {
  return (
    <div className="modal-backdrop">
      <div className="modal compact-dialog" aria-busy={busy}>
        <div className="modal-heading">
          <p>Confirm Action</p>
          <h2>{title}</h2>
        </div>
        <p className="dialog-copy">{message}</p>
        <div className="modal-actions">
          <button type="button" className="secondary" disabled={busy} onClick={onCancel}>Cancel</button>
          <button type="button" className="danger" disabled={busy} onClick={onConfirm}>{busy ? busyLabel : confirmLabel}</button>
        </div>
      </div>
    </div>
  );
}

function ChangePasswordModal({ user, busy = false, onCancel, onSave }) {
  const [password, setPassword] = useState('');

  return (
    <div className="modal-backdrop">
      <div className="modal compact-dialog" aria-busy={busy}>
        <div className="modal-heading">
          <p>User Security</p>
          <h2>Change Password</h2>
        </div>
        <p className="dialog-copy">Set a new password for <b>{user.username}</b>.</p>
        <label>
          New Password
          <input
            type="password"
            className="no-password-reveal"
            placeholder="Password"
            value={password}
            disabled={busy}
            onChange={(event) => setPassword(event.target.value)}
            autoComplete="new-password"
          />
        </label>
        <div className="modal-actions">
          <button type="button" className="secondary" disabled={busy} onClick={onCancel}>Cancel</button>
          <button type="button" disabled={busy || password.length < 6} onClick={() => onSave(password)}>{busy ? 'Saving...' : 'Save Password'}</button>
        </div>
      </div>
    </div>
  );
}

export default function UserManager() {
  const [users, setUsers] = useState([]);
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [search, setSearch] = useState('');
  const [msg, setMsg] = useState('');
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [passwordTarget, setPasswordTarget] = useState(null);
  const [loadingUsers, setLoadingUsers] = useState(false);
  const [adding, setAdding] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [changingPassword, setChangingPassword] = useState(false);

  async function load() {
    setLoadingUsers(true);
    try {
      setUsers(await api.listUsers(true));
    } finally {
      setLoadingUsers(false);
    }
  }

  useEffect(() => {
    load().catch((error) => setMsg(error.message));
  }, []);

  const filteredUsers = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return users;
    return users.filter((user) => user.username.toLowerCase().includes(q));
  }, [users, search]);

  async function add() {
    if (adding) return;
    setAdding(true);
    setMsg('');
    try {
      await api.addUser({ username: username.trim(), password, role: 'admin' });
      setUsername('');
      setPassword('');
      setMsg('User added. New users are created as Admin accounts.');
      await load();
    } catch (error) {
      setMsg(error.message);
    } finally {
      setAdding(false);
    }
  }

  async function deleteUser() {
    if (!deleteTarget || deleting) return;
    setDeleting(true);
    setMsg('');
    try {
      await api.deleteUser(deleteTarget.user_id);
      setMsg(`User ${deleteTarget.username} was soft-deleted.`);
      setDeleteTarget(null);
      await load();
    } catch (error) {
      setMsg(error.message);
    } finally {
      setDeleting(false);
    }
  }

  async function changePassword(newPassword) {
    if (!passwordTarget || changingPassword) return;
    setChangingPassword(true);
    setMsg('');
    try {
      await api.updateUser(passwordTarget.user_id, { password: newPassword });
      setMsg(`Password updated for ${passwordTarget.username}.`);
      setPasswordTarget(null);
      await load();
    } catch (error) {
      setMsg(error.message);
    } finally {
      setChangingPassword(false);
    }
  }

  function isProtectedAdmin(user) {
    return user.username.toLowerCase() === 'admin';
  }

  return (
    <div className="admin-page">
      <TopBar />
      <main className="manager-page">
        <div className="page-heading"><p>Owner Controls</p><h1>Users</h1></div>
        {msg && <p className="message">{msg}</p>}

        <div className="form-inline user-create-row polished">
          <input placeholder="Username" value={username} disabled={adding} onChange={(event) => setUsername(event.target.value)} />
          <input className="no-password-reveal" placeholder="Password" type="password" value={password} disabled={adding} onChange={(event) => setPassword(event.target.value)} />
          <button disabled={adding || !username.trim() || password.length < 6} onClick={add}>{adding ? 'Adding...' : 'Add User'}</button>
        </div>

        <div className="user-search-row">
          <input placeholder="Search username" value={search} onChange={(event) => setSearch(event.target.value)} />
        </div>

        <div className="table-wrap elegant">
          <table>
            <thead>
              <tr><th>ID</th><th>Username</th><th>Active</th><th>Deleted</th><th>Actions</th></tr>
            </thead>
            <tbody>
              {filteredUsers.map((user) => (
                <tr key={user.user_id}>
                  <td>{user.user_id}</td>
                  <td>{user.username}</td>
                  <td>{String(user.is_active)}</td>
                  <td>{user.deleted_at ? 'Yes' : 'No'}</td>
                  <td>
                    <div className="table-actions">
                      {!user.deleted_at && <button className="small" disabled={loadingUsers} onClick={() => setPasswordTarget(user)}>Change Password</button>}
                      {!user.deleted_at && !isProtectedAdmin(user) && <button className="danger small" disabled={loadingUsers} onClick={() => setDeleteTarget(user)}>Delete</button>}
                    </div>
                  </td>
                </tr>
              ))}
              {loadingUsers && (
                <tr><td colSpan="5" className="empty-table-note">Loading users...</td></tr>
              )}
              {!loadingUsers && filteredUsers.length === 0 && (
                <tr><td colSpan="5" className="empty-table-note">No users matched your search.</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </main>

      {deleteTarget && (
        <CustomConfirmModal
          title="Soft Delete User"
          message={`Soft delete user ${deleteTarget.username}? This will disable access but keep the user record for audit history.`}
          confirmLabel="Soft Delete"
          busyLabel="Deleting..."
          busy={deleting}
          onCancel={() => setDeleteTarget(null)}
          onConfirm={deleteUser}
        />
      )}

      {passwordTarget && (
        <ChangePasswordModal
          user={passwordTarget}
          busy={changingPassword}
          onCancel={() => setPasswordTarget(null)}
          onSave={changePassword}
        />
      )}
    </div>
  );
}
