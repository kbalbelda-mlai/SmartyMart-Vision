from sqlalchemy import Column, Integer, String, Numeric, Float, DateTime, ForeignKey, Text, Boolean, func
from sqlalchemy.orm import relationship
from backend.app.database import Base

class AdminUser(Base):
    __tablename__ = 'admin_users'
    user_id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(255), nullable=False, index=True)
    password_hash = Column(String(500), nullable=False)
    password_salt = Column(String(255), nullable=False)
    role = Column(String(50), nullable=False, default='admin')
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.current_timestamp())
    updated_at = Column(DateTime(timezone=True), server_default=func.current_timestamp(), onupdate=func.current_timestamp())
    deleted_at = Column(DateTime(timezone=True), nullable=True)

class AdminActionLog(Base):
    __tablename__ = 'admin_action_logs'
    action_id = Column(Integer, primary_key=True, autoincrement=True)
    actor_user_id = Column(Integer, ForeignKey('admin_users.user_id'), nullable=True)
    actor_username = Column(String(255), nullable=False)
    action_type = Column(String(100), nullable=False)
    target_table = Column(String(100), nullable=False)
    target_id = Column(String(100), nullable=True)
    old_values_json = Column(Text, nullable=True)
    new_values_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.current_timestamp())

class Item(Base):
    __tablename__ = 'items'
    item_id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    item_name = Column(String(255), nullable=False, index=True)
    item_price = Column(Numeric(10, 2), nullable=False)
    item_ref_photo1 = Column(String(500), nullable=False)
    item_ref_photo2 = Column(String(500), nullable=False)
    item_ref_photo3 = Column(String(500), nullable=False)
    item_confidence = Column(Float, nullable=False, default=0.0)
    item_status = Column(String(50), nullable=False, default='active')
    model_status = Column(String(50), nullable=False, default='pending_training')
    created_at = Column(DateTime(timezone=True), server_default=func.current_timestamp())
    updated_at = Column(DateTime(timezone=True), server_default=func.current_timestamp(), onupdate=func.current_timestamp())
    deleted_at = Column(DateTime(timezone=True), nullable=True)

class ItemPriceHistory(Base):
    __tablename__ = 'item_price_history'
    price_change_id = Column(Integer, primary_key=True, autoincrement=True)
    item_id = Column(Integer, ForeignKey('items.item_id'), nullable=False)
    old_price = Column(Numeric(10, 2), nullable=False)
    new_price = Column(Numeric(10, 2), nullable=False)
    changed_at = Column(DateTime(timezone=True), server_default=func.current_timestamp())

class Transaction(Base):
    __tablename__ = 'transactions'
    transaction_id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_datetime = Column(DateTime(timezone=True), server_default=func.current_timestamp())
    total_amount = Column(Numeric(10, 2), nullable=False, default=0)
    total_item_count = Column(Integer, nullable=False, default=0)
    cashier_user_id = Column(Integer, ForeignKey('admin_users.user_id'), nullable=True)
    cashier_username_snapshot = Column(String(255), nullable=True)
    payment_status = Column(String(50), nullable=False, default='completed')
    items = relationship('TransactionItem', back_populates='transaction', cascade='all, delete-orphan')

class TransactionItem(Base):
    __tablename__ = 'transaction_items'
    transaction_item_id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_id = Column(Integer, ForeignKey('transactions.transaction_id'), nullable=False)
    item_id = Column(Integer, ForeignKey('items.item_id'), nullable=True)
    item_name_snapshot = Column(String(255), nullable=False)
    item_price_snapshot = Column(Numeric(10, 2), nullable=False)
    quantity = Column(Integer, nullable=False)
    line_total = Column(Numeric(10, 2), nullable=False)
    detection_confidence = Column(Float, nullable=True)
    transaction = relationship('Transaction', back_populates='items')

class ModelVersion(Base):
    __tablename__ = 'model_versions'
    model_version_id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(255), nullable=False)
    model_path = Column(String(500), nullable=False)
    status = Column(String(50), nullable=False, default='inactive')
    global_map50 = Column(Float, nullable=True)
    global_map5095 = Column(Float, nullable=True)
    precision_score = Column(Float, nullable=True)
    recall_score = Column(Float, nullable=True)
    training_run_id = Column(Integer, ForeignKey('training_runs.training_run_id'), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.current_timestamp())

class ModelHealthLog(Base):
    __tablename__ = 'model_health_logs'
    log_id = Column(Integer, primary_key=True, autoincrement=True)
    severity = Column(String(50), nullable=False, default='info')
    message = Column(Text, nullable=False)
    related_item_id = Column(Integer, ForeignKey('items.item_id'), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.current_timestamp())
    resolved_at = Column(DateTime(timezone=True), nullable=True)

class TrainingRun(Base):
    __tablename__ = 'training_runs'
    training_run_id = Column(Integer, primary_key=True, autoincrement=True)
    status = Column(String(80), nullable=False, default='pending')
    started_at = Column(DateTime(timezone=True), server_default=func.current_timestamp())
    completed_at = Column(DateTime(timezone=True), nullable=True)
    metrics_json = Column(Text, nullable=True)
    notes = Column(Text, nullable=True)

class DatasetGenerationRun(Base):
    __tablename__ = 'dataset_generation_runs'
    generation_run_id = Column(Integer, primary_key=True, autoincrement=True)
    training_run_id = Column(Integer, ForeignKey('training_runs.training_run_id'), nullable=False, index=True)
    generated_images = Column(Integer, nullable=False, default=0)
    active_item_count = Column(Integer, nullable=False, default=0)
    images_per_item = Column(Integer, nullable=False, default=0)
    runtime_dataset_path = Column(String(1000), nullable=True)
    documentation_path = Column('drive_docs_path', String(1000), nullable=True)
    summary_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.current_timestamp())

class DatasetItemAppearanceSummary(Base):
    __tablename__ = 'dataset_item_appearance_summary'
    appearance_id = Column(Integer, primary_key=True, autoincrement=True)
    training_run_id = Column(Integer, ForeignKey('training_runs.training_run_id'), nullable=False, index=True)
    item_id = Column(Integer, ForeignKey('items.item_id'), nullable=False)
    item_name = Column(String(255), nullable=False)
    guaranteed_main_scene_count = Column(Integer, nullable=False, default=0)
    extra_sampled_appearance_count = Column(Integer, nullable=False, default=0)
    actual_total_appearance_count = Column(Integer, nullable=False, default=0)

class DatasetBackgroundUsageSummary(Base):
    __tablename__ = 'dataset_background_usage_summary'
    background_usage_id = Column(Integer, primary_key=True, autoincrement=True)
    training_run_id = Column(Integer, ForeignKey('training_runs.training_run_id'), nullable=False, index=True)
    background_pool = Column(String(100), nullable=False)
    background_file = Column(String(1000), nullable=False)
    usage_count = Column(Integer, nullable=False, default=0)

class ModelClassMetric(Base):
    __tablename__ = 'model_class_metrics'
    class_metric_id = Column(Integer, primary_key=True, autoincrement=True)
    training_run_id = Column(Integer, ForeignKey('training_runs.training_run_id'), nullable=False, index=True)
    item_id = Column(Integer, ForeignKey('items.item_id'), nullable=True)
    class_id = Column(Integer, nullable=False)
    class_name = Column(String(255), nullable=False)
    precision_score = Column(Float, nullable=True)
    recall_score = Column(Float, nullable=True)
    map50 = Column(Float, nullable=True)
    map5095 = Column(Float, nullable=True)
    confidence_score = Column(Float, nullable=True)

class ModelTrainingArtifact(Base):
    __tablename__ = 'model_training_artifacts'
    artifact_id = Column(Integer, primary_key=True, autoincrement=True)
    training_run_id = Column(Integer, ForeignKey('training_runs.training_run_id'), nullable=False, index=True)
    artifact_type = Column(String(100), nullable=False)
    artifact_path = Column(String(1000), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.current_timestamp())

class InferenceSetting(Base):
    __tablename__ = 'inference_settings'
    setting_id = Column(Integer, primary_key=True, autoincrement=True)
    setting_key = Column(String(120), nullable=False, unique=True)
    setting_value = Column(String(255), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.current_timestamp(), onupdate=func.current_timestamp())
