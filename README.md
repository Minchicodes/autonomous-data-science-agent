# Autonomous Data Science Agent

An AI-assisted data analysis application that turns a business question and a CSV dataset into an automated statistical workflow. The Streamlit interface runs locally, while analysis runs in AWS Lambda, reads datasets from Amazon S3, and uses Amazon Bedrock by default.

Upload a CSV, ask a business question, and the application will:

- Profile the dataset
- Create a relevant analysis plan
- Execute statistical tools
- Evaluate whether the results answer the question
- Request follow-up analyses when needed
- Generate visualizations
- Produce a downloadable business report

The included Telco customer-churn dataset is available at `data/raw/telco_churn.csv`.

## Architecture

```text
Browser
  │
  ▼
Local Streamlit app (app.py)
  ├── Uploads CSV ───────────────► Amazon S3
  └── Invokes synchronously ────► AWS Lambda
                                      ├── Downloads CSV from S3
                                      ├── Runs the LangGraph workflow
                                      └── Calls Amazon Bedrock
  ◄──── Returns analysis, charts, and report ────┘
```

The Streamlit app uploads the CSV to the `datasets/` prefix in S3, then sends the S3 bucket/key and business question to Lambda. Lambda loads the CSV, runs the workflow, and returns the results to Streamlit. The Lambda handler also accepts API Gateway-style events, but the included Streamlit app invokes Lambda directly.

## Features

- CSV upload to S3 and dataset preview
- Automatic detection of numerical and categorical columns
- Dataset profiling, including missing values and duplicate rows
- Structured analysis plans based on the user's question and dataset schema
- Missing-value, descriptive, categorical, correlation, hypothesis, and outlier analyses
- Automated evaluation and up to two evaluation rounds
- Bar charts and correlation heatmaps
- Structured Markdown reports with findings, recommendations, limitations, and conclusions

## Workflow

The LangGraph workflow proceeds through these stages:

1. **Planner** loads and profiles the dataset, then creates an analysis plan using the configured language model.
2. **Executor** runs each planned statistical tool and records successful results or errors.
3. **Evaluator** checks whether the analysis adequately answers the business question.
4. **Revision** optionally adds up to four follow-up analyses, with at most two evaluation rounds.
5. **Completion** assigns a completed, partially completed, or failed status.
6. **Chart generator** creates JSON-serializable chart specifications.
7. **Report generator** creates and formats the final business-facing report.

## Project Structure

```text
.
├── app.py                         # Streamlit interface; uploads to S3 and invokes Lambda
├── lambda_handler.py              # AWS Lambda entry point
├── Dockerfile                     # Lambda container image
├── main.py                         # Local CSV profiling example
├── requirements.txt               # Development and workflow dependencies
├── requirements-lambda.txt        # Dependencies installed in the Lambda image
├── lambda-test-event.json         # Example Lambda request
├── data/
│   ├── raw/telco_churn.csv        # Sample Telco customer-churn dataset
│   └── uploads/                   # Local copies of files uploaded through Streamlit
├── src/
│   ├── agents/                    # Planner, evaluator, workflow, charts, and reports
│   ├── aws/                       # S3, Lambda, and Bedrock clients
│   ├── ingestion/                 # CSV loading, profiling, and S3 loading
│   ├── llm/                       # Bedrock/Gemini provider configuration
│   └── tools/                     # Statistical analysis tools
└── tests/                          # Ingestion and statistical-tool tests
```

## Requirements

- Python 3.13 recommended (the Lambda container uses the AWS Python 3.13 base image)
- An AWS account with an S3 bucket, an ECR repository, and a Lambda function
- Docker and AWS CLI for building and publishing the Lambda container image
- AWS credentials for the local app and an execution role for Lambda
- Amazon Bedrock model access in the configured AWS region

The app's current configuration uses:

| Setting | Current value | Where it is configured |
|---|---|---|
| AWS region | `us-east-2` | `src/aws/lambda_client.py`; `AWS_REGION` for the LLM |
| Lambda function | `autonomous-ds-agent` | `src/aws/lambda_client.py` |
| S3 bucket | `autonomous-ds-agent-storage-2026` | `app.py` and the Lambda handler default |
| S3 object prefix | `datasets/` | `app.py` |
| Bedrock model | `amazon.nova-lite-v1:0` | Default in `src/llm/llm_factory.py` |

These are code defaults, not all environment-driven settings. Before deploying to a different account, align the bucket in `app.py` and the Lambda configuration, and update the function name and region in `src/aws/lambda_client.py`.

## Local Setup

Create and activate a virtual environment, then install the project and app dependencies.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install streamlit plotly boto3
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install streamlit plotly boto3
```

`requirements-lambda.txt` is installed by the Dockerfile when building the Lambda image; it is not a replacement for the local Streamlit app dependencies.

## AWS Configuration

### Credentials and permissions

Configure local AWS credentials using the AWS CLI or another supported Boto3 credential provider. The identity running Streamlit needs permission to upload objects to the configured S3 bucket and invoke the configured Lambda function.

Configure the Lambda execution role to write logs, read the uploaded S3 objects, and invoke the selected Bedrock model. The Lambda container image also needs to be stored in ECR and available to the Lambda service. Scope permissions to the resources used by your deployment.

### Language model

The default provider is Amazon Bedrock. Set these environment variables on the Lambda function as needed:

```text
LLM_PROVIDER=bedrock
AWS_REGION=us-east-2
BEDROCK_MODEL_ID=amazon.nova-lite-v1:0
```

The factory also supports `LLM_PROVIDER=gemini`; that option requires `GEMINI_API_KEY` and uses Bedrock as a fallback. Keep API keys in a secure environment-variable or secrets-management mechanism; do not commit them to source control.

### Build and deploy the Lambda container

The included Dockerfile packages the handler and `requirements-lambda.txt` using the AWS Lambda Python 3.13 base image. From the project root, build a Linux x86-64 image:

```bash
docker build --platform linux/amd64 -t autonomous-ds-agent .
```

Push the image to an ECR repository in the Lambda's AWS region, then create or update the Lambda function to use that image. Configure the function's execution role, environment variables, memory, and timeout for your workload. The Lambda function name and region must match the values used by the Streamlit app.

The example request in `lambda-test-event.json` shows the expected input fields:

```json
{
  "user_question": "Analyze customer churn by contract type.",
  "dataset_s3_key": "datasets/telco_churn.csv",
  "dataset_bucket": "autonomous-ds-agent-storage-2026"
}
```

## Running the Application

After AWS credentials and the S3 bucket and Lambda function are configured, start Streamlit from the project root:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, typically `http://localhost:8501`, then:

1. Upload a CSV file. The app previews it, saves a local copy under `data/uploads/`, and uploads it to S3 as `datasets/<filename>`.
2. Enter a business question.
3. Select **Run Analysis**.
4. Review the workflow status, charts, analysis plan, execution details, evaluator decision, and final report.
5. Download the report as `data_analysis_report.md`.

The upload key is based on the file name. Uploading another file with the same name to the same bucket replaces the existing S3 object at that key.

Example question:

```text
Identify the factors associated with customer churn and understand which customer segments are more likely to churn.
```

## Other Entry Points

Profile the included dataset locally without invoking AWS:

```bash
python main.py
```

`test.ipynb` contains examples for the statistical tools. The Lambda function can also be tested with the event shape in `lambda-test-event.json`.

## Available Statistical Tools

| Tool | Purpose |
|---|---|
| `missing_value_analysis` | Counts missing values and missing percentages for every column |
| `numerical_analysis` | Returns descriptive statistics for numerical columns |
| `categorical_analysis` | Counts category frequencies and percentages |
| `correlation_analysis` | Calculates Pearson, Spearman, or Kendall correlations |
| `hypothesis_testing` | Uses Welch's ANOVA for a numerical outcome or chi-square testing for categorical variables |
| `outlier_analysis` | Uses the IQR method to identify potential numerical outliers |

The tools do not clean or impute data; missing-value analysis is diagnostic only. Hypothesis tests and correlations identify associations, not causation.

## Running Tests

Run the test suite from the project root:

```bash
pytest
```

The tests cover CSV loading, dataset profiling, missing-value analysis, descriptive statistics, categorical distributions, correlations, hypothesis testing, and outlier detection.

## Data and Privacy

Uploaded CSVs are stored in the configured S3 bucket under `datasets/<filename>`. The Streamlit app also leaves a local copy under `data/uploads/`; neither copy is automatically deleted by the current app. Manage retention and access through your deployment's storage and IAM settings.

The Lambda workflow downloads the CSV for local processing. The raw rows are not sent to the language model; the user question, dataset profile, analysis plan, and statistical execution results are included in model prompts. Review your AWS Bedrock or Gemini provider terms and organizational requirements before processing sensitive data.

## Limitations

- CSV is the only supported input format.
- AWS credentials, S3 access, Lambda availability, and model access are required for cloud analysis.
- The planner and evaluator require a supported language model and network access.
- Statistical operations are primarily descriptive and bivariate.
- Large datasets may increase processing time and model-prompt size.
- Correlations and hypothesis tests do not establish causality or independent predictive effects.
- Missing values are detected but not automatically cleaned or imputed.
- The workflow does not currently provide predictive machine-learning models.
