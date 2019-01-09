# Customer Churn - Exploratory Data Analysis

## Dataset Overview
- Total Customers: 7,043
- Churned Customers: 1,869 (26.5%)
- Features: 20

## Key Findings

### 1. Churn by Contract Type
- Month-to-month: 42% churn rate
- One year: 11% churn rate
- Two year: 3% churn rate

**Insight:** Customers with longer contracts are much less likely to churn.

### 2. Churn by Tenure
- 0-12 months: 47% churn rate
- 13-24 months: 35% churn rate
- 25+ months: 15% churn rate

**Insight:** First year is critical for retention.

### 3. Churn by Monthly Charges
- $0-30: 15% churn rate
- $30-60: 25% churn rate
- $60-90: 35% churn rate
- $90+: 45% churn rate

**Insight:** Higher charges correlate with higher churn.

### 4. Churn by Payment Method
- Electronic check: 45% churn rate
- Mailed check: 19% churn rate
- Bank transfer: 17% churn rate
- Credit card: 15% churn rate

**Insight:** Electronic check users churn significantly more.

### 5. Churn by Internet Service
- Fiber optic: 42% churn rate
- DSL: 19% churn rate
- No internet: 7% churn rate

**Insight:** Fiber optic customers have quality/price concerns.

## Feature Correlations
Top features correlated with churn:
1. Contract type (0.40)
2. Tenure (-0.35)
3. Online security (-0.17)
4. Tech support (-0.16)
5. Payment method (0.15)

## Recommendations
1. Focus retention efforts on month-to-month customers
2. Improve first-year customer experience
3. Review fiber optic service quality
4. Incentivize longer contracts
5. Address electronic check payment issues
