
import { Routes, Route } from 'react-router-dom';
import LandingPage from './pages/LandingPage.jsx';
import CustomerPOS from './pages/CustomerPOS.jsx';
import AdminDashboard from './pages/AdminDashboard.jsx';
import ItemManager from './pages/ItemManager.jsx';
import UserManager from './pages/UserManager.jsx';
import Transactions from './pages/Transactions.jsx';
import ModelUpdate from './pages/ModelUpdate.jsx';

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<LandingPage />} />
      <Route path="/customer" element={<CustomerPOS />} />
      <Route path="/admin" element={<AdminDashboard />} />
      <Route path="/admin/items" element={<ItemManager />} />
      <Route path="/admin/users" element={<UserManager />} />
      <Route path="/admin/transactions" element={<Transactions />} />
      <Route path="/admin/model-update" element={<ModelUpdate />} />
    </Routes>
  );
}
