🚀 **Live Demo:** https://risklens-ai-ippk.onrender.com/dashboard

\# 🛡️ RiskLens AI



\## AI-Powered Transaction Risk Intelligence \& Fraud Detection Platform



RiskLens AI is an AI-powered transaction risk assessment platform designed to identify potentially fraudulent transactions using machine learning, behavioral risk indicators, explainable risk scoring, and AI-assisted investigation.



The system analyzes transaction characteristics and historical behavioral patterns to generate a risk score, classify the transaction into LOW, MEDIUM, or HIGH risk, explain the major risk indicators, and recommend an appropriate action.



\---



\## 🚀 Key Features



\### 1. AI-Powered Risk Scoring



RiskLens AI uses a Random Forest machine learning model to estimate the probability that a transaction is fraudulent.



The resulting probability is converted into a risk score from 0 to 100.



\### 2. Risk Classification



Transactions are classified into:



\- 🟢 LOW RISK

\- 🟡 MEDIUM RISK

\- 🔴 HIGH RISK



\### 3. Explainable Risk Analysis



The system provides human-readable reasons behind a transaction's risk assessment, including:



\- Unusually high transaction amount

\- High transaction velocity

\- Previous terminal fraud history

\- Significant increase compared with previous transaction

\- Unusual transaction timing



\### 4. AI Investigation



After analyzing a transaction, RiskLens AI generates an investigation summary based on the detected risk level.



\### 5. Recommended Action



The system provides an actionable recommendation:



\- APPROVE / MONITOR

\- VERIFY TRANSACTION

\- REVIEW TRANSACTION



\### 6. Risk Intelligence Dashboard



The dashboard provides:



\- Total transaction count

\- Fraudulent transaction count

\- Legitimate transaction count

\- Fraud rate

\- Fraud activity by hour

\- Transaction amount distribution

\- Transaction monitoring



\### 7. Transaction Monitoring



Users can inspect transaction activity through the dashboard and analyze transaction-level information.



\---



\## 🧠 Machine Learning



\### Model



Random Forest Classifier



\### Dataset



The processed dataset contains:



\- 66,976 transactions

\- 20 columns

\- 137 fraudulent transactions



\### Important Features



RiskLens AI uses features including:



\- Transaction amount

\- Previous customer transaction count

\- Previous transaction amount

\- Customer average transaction amount

\- Amount vs customer average

\- Customer transactions in previous 24 hours

\- Transaction hour

\- Day of week

\- Transaction during night

\- Terminal previous transaction count

\- Terminal previous fraud count

\- Terminal previous fraud rate



\---



\## 🛠️ Technology Stack



\### Backend



\- Python

\- Flask

\- Pandas

\- NumPy

\- Scikit-learn



\### Machine Learning



\- Random Forest Classifier

\- SimpleImputer

\- Behavioral risk features



\### Frontend



\- HTML

\- CSS

\- JavaScript

\- Chart.js



\### Development



\- Git

\- GitHub

\- PowerShell



\---



\## 🏗️ System Architecture



```text

User

&#x20; |

&#x20; v

RiskLens AI Web Interface

&#x20; |

&#x20; +-- Transaction Analysis

&#x20; |       |

&#x20; |       v

&#x20; |   Flask API

&#x20; |       |

&#x20; |       v

&#x20; |   Random Forest Model

&#x20; |       |

&#x20; |       +-- Risk Score

&#x20; |       +-- Risk Level

&#x20; |       +-- Risk Reasons

&#x20; |       +-- AI Investigation

&#x20; |       +-- Recommended Action

&#x20; |

&#x20; +-- Risk Intelligence Dashboard

&#x20;         |

&#x20;         +-- Transaction Statistics

&#x20;         +-- Fraud by Hour

&#x20;         +-- Amount Distribution

&#x20;         +-- Transaction Monitoring

