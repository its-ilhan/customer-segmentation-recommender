# Customer Segmentation & Product Recommender

**[Live demo](https://customer-segmentation-recommender-nqnr85uzr8pa9laylvionu.streamlit.app/)**
 
An end-to-end ML project that **groups customers into segments with K-Means**, **recommends 3 products to each customer**, serves both through a **FastAPI** service, and **emails the recommendations automatically with n8n**.
 
**Stack:** Python · pandas · scikit-learn · FastAPI · Streamlit · n8n · Docker
 
![Streamlit app](images/streamlit.png)
 
---
 
## What it does
 
1. **Segments customers.** K-Means groups 2,216 customers into 6 segments from 7 features: age, income, total spending, web purchases, store purchases, web visits and recency.
2. **Recommends products.** For each customer, the recommender scores a product catalog by what they buy, what similar customers buy, what they can afford and whether they like deals. It returns the top 3 products, each with a short reason.
3. **Serves it as an API.** FastAPI exposes the model and the recommender, so other software can use them.
4. **Automates delivery.** An n8n workflow calls the API on a schedule, builds an HTML email for each customer and sends it.
5. **Demos it.** A Streamlit app classifies new customers, looks up existing ones and explains the segments.
 
## Architecture
 
```mermaid
flowchart LR
    A[Customer data CSV] --> B[K-Means model<br/>6 segments]
    B --> C[Recommender<br/>recommender.py]
    P[Product catalog] --> C
    C --> D[FastAPI<br/>api.py]
    C --> S[Streamlit app]
    D -->|GET /campaign| E[n8n workflow]
    E -->|weekly schedule| F[HTML emails<br/>via SMTP]
```
 
## The 6 segments
 
| Segment | Customers | Who they are |
|---|---|---|
| Affluent Big Spenders | 328 | Youngest group (~47), highest income (~$78k), highest spending |
| Affluent Seniors | 330 | ~70 years old, high income (~$73k), big spenders |
| Online Deal Seekers | 417 | Most web purchases and most purchases on deals |
| Active Budget Shoppers | 446 | Low income (~$33k), but bought recently |
| Lapsed Budget Shoppers | 381 | Low income, low spending, no purchase in ~76 days |
| Older Budget Shoppers | 314 | ~69 years old, lower income, low spending |
 
## How the recommender works
 
For each customer, every product gets a score:
 
**score = category preference × price-tier match × deal boost**
 
- **Category preference:** 70% from the customer's own spending share per category, 30% from their segment's average ("people like you"). This lets the recommender suggest categories the customer hasn't bought much yet. A customer with no purchases gets their segment's profile.
- **Price-tier match:** income sets a tier (budget < $40k, mid < $70k, premium ≥ $70k). Products in that tier score 1.0, one tier away 0.5, two tiers away 0.
- **Deal boost:** customers with 3+ deal purchases get discounted products boosted by 1.3×.
- **Variety:** at most one product per category, so the 3 picks are varied.
 
Example output for one customer (Online Deal Seekers, $58k income):
 
| Product | Price | Reason |
|---|---|---|
| Rioja Reserva | $24.00 | Because you enjoy our wines, and it's on sale right now |
| Lamb Chops | $16.99 | Because you enjoy our meat |
| Fresh Salmon Fillet | $14.99 | Popular with Online Deal Seekers like you, and it's on sale right now |
 
## Evaluation
 
**Recommendations fit the customer's budget.** Share of recommended products by price tier:
 
| Segment | Budget | Mid | Premium |
|---|---|---|---|
| Active Budget Shoppers | 72% | 28% | 0% |
| Affluent Big Spenders | 0% | 30% | 70% |
 
**Hide-one-category test.** I hid each customer's favourite category and checked whether the recommender still suggested it, compared with two baselines:
 
| Method | Finds the hidden favourite |
|---|---|
| Random guessing | 50.0% |
| Our recommender | 59.8% |
| Always guess the 3 most popular categories | 95.9% |
 
The popularity baseline wins this test because **69% of customers' favourite category is wine**, so guessing wine, meat and gold is almost always right. With its favourite hidden, the recommender leans on the customer's other purchases. In this dataset, its value is personalisation (price tier, deals, variety), not discovering a hidden favourite. A larger catalog with real product-level purchase data would allow stronger methods such as collaborative filtering.
 
## n8n automation
 
![n8n workflow](images/n8n_workflow.png)
 
| Node | What it does |
|---|---|
| Test run / Every Monday 9am | Starts the workflow manually or on a weekly schedule |
| Settings | Holds the API address, batch size, optional segment filter and test inbox |
| Get customers + picks | `GET /campaign` from the FastAPI service. Each customer becomes one item |
| Build email | JavaScript that turns one customer's 3 picks into an HTML email |
| Send email | Sends each email over SMTP |
| Summary | Records how many emails were sent and to whom |
 
The workflow runs in **test mode**: every email goes to one test inbox and shows which customer it was meant for.
 
![Example email](images/email.png)
 
## API endpoints
 
| Method | Endpoint | Returns |
|---|---|---|
| GET | `/health` | Status and number of customers and products loaded |
| GET | `/segments` | The 6 segments and their sizes |
| GET | `/customers?segment=&limit=` | Customer list, optionally filtered by segment |
| GET | `/recommend/{customer_id}` | One customer's segment and 3 recommended products |
| GET | `/campaign?segment=&limit=` | A batch of customers with their picks (used by n8n) |
| POST | `/predict` | The segment for a new customer from the 7 features |
 
Interactive docs are at `http://127.0.0.1:8000/docs` while the API is running. `test_api.py` has 8 automated tests (`pytest -v`).
 
## Project structure
 
```
Analysis_Model.ipynb               EDA, feature engineering, K-Means training
Step2_Catalog_and_Customers.ipynb  Product catalog and test customer details
Step3_Recommender.ipynb            Recommender demo and evaluation
recommender.py                     Recommendation logic (used by the API and the app)
api.py                             FastAPI service
test_api.py                        API tests
segmentation.py                    Streamlit app
n8n/                               Exported n8n workflow
images/                            Screenshots for this README
kmeans_model.pkl, scaler.pkl       Trained model and scaler
cluster_names.json                 Cluster number → segment name
customers.csv, products.csv        Data used by the recommender
```
 
## How to run
 
```bash
git clone https://github.com/its-ilhan/customer-segmentation-recommender.git
cd customer-segmentation-recommender
pip install -r requirements.txt
```
 
**Streamlit app:**
```bash
python -m streamlit run segmentation.py
```
 
**API:**
```bash
python -m uvicorn api:app --reload --host 0.0.0.0
```
 
**n8n** (needs Docker):
```bash
docker volume create n8n_data
docker run -d --name n8n -p 5678:5678 -v n8n_data:/home/node/.n8n n8nio/n8n
```
Open `http://localhost:5678`, import `n8n/customer_recommendation_emails.json`, set your email in the **Settings** node, add an SMTP credential to **Send email**, and click **Execute workflow**. From inside Docker, n8n reaches the API at `http://host.docker.internal:8000`.
 
## Data
 
Customer data comes from the **Customer Personality Analysis** dataset on Kaggle (2,240 customers, of whom 2,216 remain after cleaning). The product catalog, customer names and email addresses are **generated for this project**. All emails use the reserved `example.com` domain, so no real person is contacted.
 
## What I'd improve next
 
- Product-level purchase history, to enable collaborative filtering and a proper train/test evaluation
- Track email opens and clicks to measure which segments respond
- Deploy the API and n8n to a cloud server so the schedule runs without a local machine
 