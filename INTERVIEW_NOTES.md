# Interview Notes - Customer Churn & Revenue Retention

## 1) Problem statement
I wanted to identify customers likely to churn, estimate revenue at risk, and summarize where customer success should focus.

## 2) Pipeline design
- raw CSV landing
- bronze parquet copy
- silver enrichment layer
- gold customer features and segment summary
- churn model training
- prediction output for dashboarding

## 3) Fourteen behavior signals used
- tenure_months
- monthly_fee
- login_days_30d
- avg_session_minutes
- support_tickets_90d
- payment_failures_90d
- plan_downgrades_12m
- plan_upgrades_12m
- feature_adoption_pct
- nps_score
- recent_discount_pct
- days_since_last_login
- contract_type
- engagement_score

## 4) Likely interview questions
### Q: Why logistic regression?
It is strong as a baseline, easy to explain, fast to train, and gives interpretable probability outputs.

### Q: Why at-risk MRR instead of only churn count?
Because finance and customer success teams care about the revenue impact, not just the number of customers.

### Q: What would you improve next?
Add time-based features, survival analysis, uplift modeling, and intervention tracking.
