import { useEffect, useMemo, useState } from 'react';
import TopBar from '../components/TopBar.jsx';
import { api } from '../api.js';

function CustomConfirmModal({ title, eyebrow = 'Confirm Action', message, confirmLabel = 'Confirm', busyLabel = 'Working...', busy = false, danger = false, onCancel, onConfirm }) {
  return (
    <div className="modal-backdrop">
      <div className="modal compact-dialog" aria-busy={busy}>
        <div className="modal-heading"><p>{eyebrow}</p><h2>{title}</h2></div>
        <p className="dialog-copy">{message}</p>
        <div className="modal-actions modal-compact-actions">
          <button type="button" className="secondary" disabled={busy} onClick={onCancel}>Cancel</button>
          <button type="button" className={danger ? 'danger' : ''} disabled={busy} onClick={onConfirm}>{busy ? busyLabel : confirmLabel}</button>
        </div>
      </div>
    </div>
  );
}

function ItemModal({ item, onClose, onSaved }) {
  const [name, setName] = useState(item?.item_name || '');
  const [price, setPrice] = useState(item?.item_price || '');
  const [files, setFiles] = useState([null, null, null]);
  const [msg, setMsg] = useState('');
  const [busy, setBusy] = useState(false);

  const existingRefs = item ? [item.item_ref_photo1, item.item_ref_photo2, item.item_ref_photo3] : [null, null, null];
  const previews = useMemo(() => files.map((file, index) => {
    if (file) return URL.createObjectURL(file);
    if (existingRefs[index]) return api.mediaUrl(existingRefs[index]);
    return null;
  }), [files, item?.item_ref_photo1, item?.item_ref_photo2, item?.item_ref_photo3]);

  async function save() {
    if (busy) return;
    setMsg('');
    setBusy(true);
    try {
      const formData = new FormData();
      if (name) formData.append('item_name', name.trim());
      if (price) formData.append('item_price', price);
      files.forEach((file, index) => { if (file) formData.append(`ref_photo${index + 1}`, file); });

      if (item) {
        await api.updateItem(item.item_id, formData);
      } else {
        if (!name.trim() || !price || files.some((file) => !file)) {
          setMsg('Complete item name, price, and exactly 3 PNG reference images.');
          setBusy(false);
          return;
        }
        await api.addItemUpload(formData);
      }
      await onSaved();
      onClose();
    } catch (error) {
      setMsg(error.message);
      setBusy(false);
    }
  }

  return (
    <div className="modal-backdrop">
      <div className="modal wide item-editor-modal" aria-busy={busy}>
        <div className="modal-heading compact-modal-heading"><p>{item ? 'Modify Record' : 'New Item'}</p><h2>{item ? 'Edit Item' : 'Add Item'}</h2></div>
        <div className="item-field-stack">
          <label>Item Name<input disabled={busy} value={name} onChange={(e) => setName(e.target.value)} placeholder="Item name" /></label>
          <label>Item Price<input disabled={busy} value={price} onChange={(e) => setPrice(e.target.value)} type="number" step="0.01" placeholder="0.00" /></label>
        </div>

        <div className="upload-row larger-previews">
          {[0, 1, 2].map((index) => (
            <label className="upload-card" key={index}>
              <span>Reference PNG {index + 1}</span>
              <input
                type="file"
                accept="image/png"
                disabled={busy}
                onChange={(e) => setFiles((old) => {
                  const next = [...old];
                  next[index] = e.target.files[0] || null;
                  return next;
                })}
              />
              <div className="upload-preview large-preview">
                {previews[index] ? <img src={previews[index]} alt={`Reference ${index + 1} preview`} /> : <span>Upload preview</span>}
              </div>
              {files[index] && <small className="file-name-note">{files[index].name}</small>}
              {item && !files[index] && existingRefs[index] && <small className="file-name-note">Current reference loaded</small>}
            </label>
          ))}
        </div>

        {item && <p className="hint compact-hint">Current reference previews are shown. To replace references, upload all 3 PNGs; this marks the item as needing model retraining.</p>}
        {msg && <p className="error compact-error">{msg}</p>}

        <div className="modal-actions modal-compact-actions">
          <button type="button" className="secondary" disabled={busy} onClick={onClose}>Cancel</button>
          <button type="button" disabled={busy} onClick={save}>{busy ? 'Saving...' : 'Save'}</button>
        </div>
      </div>
    </div>
  );
}

export default function ItemManager() {
  const [items, setItems] = useState([]);
  const [selected, setSelected] = useState(null);
  const [modal, setModal] = useState(null);
  const [deleteDialog, setDeleteDialog] = useState(null);
  const [query, setQuery] = useState('');
  const [msg, setMsg] = useState('');
  const [loadingItems, setLoadingItems] = useState(false);
  const [deleting, setDeleting] = useState(false);

  async function load() {
    setLoadingItems(true);
    try {
      setItems(await api.listItems(true));
    } finally {
      setLoadingItems(false);
    }
  }
  useEffect(() => { load().catch((error) => setMsg(error.message)); }, []);

  async function confirmSoftDelete() {
    if (!deleteDialog?.item || deleting) return;
    setDeleting(true);
    setMsg('');
    try {
      await api.deleteItem(deleteDialog.item.item_id);
      setSelected(null);
      setDeleteDialog(null);
      setMsg('Item soft-deleted. Reference images were removed and model update is recommended.');
      await load();
    } catch (error) {
      setMsg(error.message);
    } finally {
      setDeleting(false);
    }
  }

  const rows = items.filter((item) => item.item_name.toLowerCase().includes(query.toLowerCase()));

  return (
    <div className="admin-page">
      <TopBar />
      <main className="manager-page">
        <div className="page-heading"><p>Admin Records</p><h1>Items</h1></div>
        {msg && <p className="message">{msg}</p>}
        <div className="toolbar">
          <input placeholder="Search items" value={query} onChange={(e) => setQuery(e.target.value)} />
          <button disabled={loadingItems} onClick={() => setModal({})}>Add Item</button>
          <button disabled={!selected || loadingItems} onClick={() => setModal(selected)}>Edit Selected</button>
          <button className="danger" disabled={!selected || loadingItems} onClick={() => setDeleteDialog({ step: 1, item: selected })}>Soft Delete</button>
        </div>
        <div className="table-wrap elegant">
          <table><thead><tr><th>ID</th><th>Name</th><th>Price</th><th>Confidence</th><th>Model Status</th><th>Deleted</th></tr></thead><tbody>{rows.map((item) => <tr className={selected?.item_id === item.item_id ? 'selected' : ''} onClick={() => setSelected(item)} key={item.item_id}><td>{item.item_id}</td><td>{item.item_name}</td><td>₱{item.item_price}</td><td>{Number(item.item_confidence).toFixed(2)}</td><td><span className="status-pill">{item.model_status}</span></td><td>{item.deleted_at ? 'Yes' : 'No'}</td></tr>)}{loadingItems && <tr><td colSpan="6" className="empty-table-note">Loading items...</td></tr>}</tbody></table>
        </div>
        {modal && <ItemModal item={modal.item_id ? modal : null} onClose={() => setModal(null)} onSaved={load} />}
      </main>

      {deleteDialog?.step === 1 && (
        <CustomConfirmModal
          title="Soft Delete Item"
          eyebrow="First Confirmation"
          message={`Soft delete ${deleteDialog.item.item_name}? The item will be removed from active POS use, but historical transactions will remain available for analytics.`}
          confirmLabel="Continue"
          danger
          onCancel={() => setDeleteDialog(null)}
          onConfirm={() => setDeleteDialog({ ...deleteDialog, step: 2 })}
        />
      )}

      {deleteDialog?.step === 2 && (
        <CustomConfirmModal
          title="Remove Reference Images"
          eyebrow="Second Confirmation"
          message={`This will also remove stored reference PNG files for ${deleteDialog.item.item_name}. This cannot be undone. Continue?`}
          confirmLabel="Soft Delete"
          busyLabel="Deleting..."
          busy={deleting}
          danger
          onCancel={() => setDeleteDialog(null)}
          onConfirm={confirmSoftDelete}
        />
      )}
    </div>
  );
}
