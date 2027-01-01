-- 1. Tabel Utama Data Perdagangan Internasional
CREATE TABLE IF NOT EXISTS trade_data (
    id BIGSERIAL PRIMARY KEY,
    reporter VARCHAR(100) NOT NULL,
    partner VARCHAR(100) NOT NULL,
    hs_code VARCHAR(10) NOT NULL,
    product_label TEXT NOT NULL,
    year INTEGER NOT NULL,
    trade_flow VARCHAR(20) NOT NULL CHECK (trade_flow IN ('Export', 'Import')),
    trade_value NUMERIC(18, 2) NOT NULL DEFAULT 0,
    partner_world_trade NUMERIC(18, 2),
    reporter_world_trade NUMERIC(18, 2),
    unit VARCHAR(50) NOT NULL DEFAULT 'Thousand USD',
    source VARCHAR(100) NOT NULL,
    retrieved_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Anti-duplikasi (Idempotency Key)
    CONSTRAINT uq_trade_record UNIQUE (reporter, partner, hs_code, year, trade_flow, source)
);

CREATE INDEX IF NOT EXISTS idx_trade_partner_year ON trade_data (partner, year);
CREATE INDEX IF NOT EXISTS idx_trade_hs_flow ON trade_data (hs_code, trade_flow);

-- 2. Tabel Log Proses Akuisisi & ETL (Keberhasilan & Kegagalan Parsial)
CREATE TABLE IF NOT EXISTS acquisition_logs (
    log_id BIGSERIAL PRIMARY KEY,
    run_id VARCHAR(64) NOT NULL,
    source VARCHAR(100) NOT NULL,
    partner VARCHAR(100),
    year INTEGER,
    trade_flow VARCHAR(20),
    hs_scope VARCHAR(100),
    status VARCHAR(20) NOT NULL CHECK (status IN ('SUCCESS', 'PARTIAL', 'FAILED', 'SKIPPED')),
    rows_fetched INTEGER NOT NULL DEFAULT 0,
    rows_upserted INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    executed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);