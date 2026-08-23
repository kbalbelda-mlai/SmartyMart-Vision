
import { useEffect, useState } from 'react';
import TopBar from '../components/TopBar.jsx';
import { api } from '../api.js';

export default function Transactions() {
  const [transactions, setTransactions] = useState([]);
  useEffect(() => { api.listTransactions().then(setTransactions).catch(console.error); }, []);

  return (
    <div className="admin-page">
      <TopBar />
      <main className="manager-page">
        <div className="page-heading"><p>Sales Ledger</p><h1>Transaction History</h1></div>
        <div className="table-wrap elegant"><table><thead><tr><th>ID</th><th>Date</th><th>Total</th><th>Count</th><th>Items Purchased</th></tr></thead><tbody>{transactions.map((transaction) => <tr key={transaction.transaction_id}><td>{transaction.transaction_id}</td><td>{transaction.transaction_datetime}</td><td>₱{transaction.total_amount}</td><td>{transaction.total_item_count}</td><td>{transaction.items.map((item) => `${item.item_name_snapshot} x${item.quantity}`).join(', ')}</td></tr>)}</tbody></table></div>
      </main>
    </div>
  );
}
