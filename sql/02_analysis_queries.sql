-- Churn analysis queries (extracted from notebooks/02_database_sql_analysis.ipynb).
-- Each query starts with a "-- name: <identifier>" marker; tests and helpers split on it.

-- name: overall_churn
SELECT COUNT(*) AS number_of_customers,
       SUM(churn) AS churned,
       ROUND(AVG(churn) * 100, 2) AS churn_rate
FROM customers;

-- name: churn_distribution
SELECT churn, COUNT(*) AS number_of_customers
FROM customers
GROUP BY churn;

-- name: churn_by_contract
SELECT contracts.contract,
       COUNT(*) AS number_of_customers,
       ROUND(AVG(customers.churn) * 100, 2) AS churn_rate
FROM customers JOIN contracts
  ON customers.customer_id = contracts.customer_id
GROUP BY contracts.contract
ORDER BY churn_rate;

-- name: churn_by_internet_service
SELECT services.internet_service,
       COUNT(*) AS number_of_customers,
       ROUND(AVG(customers.churn) * 100, 2) AS churn_rate
FROM customers JOIN services
  ON customers.customer_id = services.customer_id
GROUP BY services.internet_service
ORDER BY churn_rate DESC;

-- name: churn_by_payment_method
SELECT contracts.payment_method,
       COUNT(*) AS customers,
       ROUND(AVG(customers.churn) * 100, 1) AS churn_rate
FROM customers JOIN contracts
  ON customers.customer_id = contracts.customer_id
GROUP BY contracts.payment_method
ORDER BY churn_rate DESC;

-- name: churn_by_tech_support_and_security
SELECT services.tech_support,
       services.online_security,
       COUNT(*) AS number_of_customers,
       ROUND(AVG(customers.churn) * 100, 1) AS churn_rate
FROM customers JOIN services
  ON customers.customer_id = services.customer_id
WHERE services.internet_service != 'No'
GROUP BY services.tech_support, services.online_security
ORDER BY churn_rate DESC;
