# Phase 1: Business Understanding and Dataset Understanding

## 1. Introduction
The project, Fraud Analysis Using ML Algorithms, investigates customer purchase information to identify potentially fraudulent transactions and explore customer segmentation.

## 2. Business problem
The business needs to distinguish fraudulent purchases from regular purchases using information such as purchase amount, account registration time, device, source, browser, IP address and product category.

## 3. Objectives
1. Understand the purchase fraud dataset.
2. Identify patterns associated with fraud.
3. Prepare data for machine learning.
4. Develop a supervised fraud classification model in a later phase.
5. Develop customer segments using unsupervised learning in a later phase.
6. communicate findings using visualizations and a BI dashboard.

## 4. Dataset
The supplied CSV contains 151,112 rows and 12 columns:
`user_id`, `signup_time`, `purchase_time`, `purchase_value`, `device_id`, `source`, `browser`, `sex`, `ip_address`, `class`, `category`, and `dob`.

The project brief documents the target as `class`, where 1 means fraud and 0 means regular. The actual CSV contains an additional `sex` field not separately described in the brief.

## 5. Analytical problem types
Fraud detection is binary supervised classification because a labeled target is supplied. Customer segmentation is an unsupervised learning task because customer groups are not pre-labelled.

## 6. Initial target distribution
The actual file contains 14,151 fraud records (9.36%) and 136,961 regular records (90.64%). This imbalance means accuracy alone will not be sufficient for evaluating a future fraud classifier.

## 7. Proposed lifecycle
Business understanding → data acquisition and understanding → data preparation → modelling → evaluation → deployment/reporting.

## 8. Phase 1 conclusion
The dataset contains transaction, customer, device, browser, IP and product-category information relevant to the proposed analyses. It is suitable for further exploratory analysis, subject to data quality checks and careful treatment of the imbalanced target. Phase 1 establishes the business and analytical foundation for Phase 2.
