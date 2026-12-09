-- Executed by the timescaledb container on first start (docker-compose.yml).
CREATE EXTENSION IF NOT EXISTS timescaledb;
CREATE EXTENSION IF NOT EXISTS postgis;
-- Tables are created by SQLAlchemy (data_pipeline/db.py::init_db), which then calls
-- create_hypertable('aqi_readings', 'timestamp', if_not_exists => TRUE).
