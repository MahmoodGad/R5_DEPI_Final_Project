-- Relational schema derived from the single Telco churn CSV.
-- Three tables share the customer_id key (1 customer -> 1 row in each table).
-- Portable SQL: runs on PostgreSQL (the team's target DB) and SQLite (used by the tests).

DROP TABLE IF EXISTS services;
DROP TABLE IF EXISTS contracts;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id    VARCHAR(20) PRIMARY KEY,
    gender         VARCHAR(10),
    senior_citizen VARCHAR(3),
    partner        VARCHAR(3),
    dependents     VARCHAR(3),
    tenure         INT,
    churn          INT            -- 1 = churned, 0 = retained
);

CREATE TABLE services (
    customer_id       VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id),
    phone_service     VARCHAR(3),
    multiple_lines    VARCHAR(3),
    internet_service  VARCHAR(20),
    online_security   VARCHAR(3),
    online_backup     VARCHAR(3),
    device_protection VARCHAR(3),
    tech_support      VARCHAR(3),
    streaming_tv      VARCHAR(3),
    streaming_movies  VARCHAR(3)
);

CREATE TABLE contracts (
    customer_id       VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id),
    contract          VARCHAR(20),
    paperless_billing VARCHAR(3),
    payment_method    VARCHAR(40),
    monthly_charges   DECIMAL(10,2),
    total_charges     DECIMAL(10,2)
);
