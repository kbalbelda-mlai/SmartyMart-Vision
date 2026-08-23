# Database

The application uses SQLite through SQLAlchemy for local development and portfolio demonstration.

The runtime database stores items, users, transactions, model update jobs, training runs, model artifacts, inference settings, and dashboard records.

`schema.sql` is included as a reference. The application initializes and migrates the runtime database through `backend/app/database.py`.
