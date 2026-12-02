# Autonomous Data Science Agent

An AI-assisted data analysis application that turns a business question and a CSV dataset into an automated statistical workflow. Built with Streamlit, LangGraph, LangChain, Google Gemini, Pandas, SciPy, and Plotly.

Upload a CSV in the web interface, ask a business question, and the application will:

- Profile the dataset
- Create a relevant analysis plan
- Execute statistical tools
- Evaluate whether the results answer the question
- Request up to four follow-up analyses if needed
- Generate visualizations
- Produce a downloadable business report

The included Telco customer-churn dataset is available at `data/raw/telco_churn.csv`.

## Features

- CSV upload and table preview
- Automatic detection of numerical and categorical columns
- Dataset profiling, including missing values and duplicate rows
- Structured analysis plans based on the user's question and dataset schema
- Missing-value, descriptive, categorical, correlation, hypothesis, and outlier analyses
- Automated evaluation and a single revision cycle
- Bar charts and correlation heatmaps
- Structured Markdown reports with findings, recommendations, limitations, and conclusions
- Temporary CSV cleanup after each analysis

## Workflow

The LangGraph workflow proceeds through these stages:

1. **Planner** loads and profiles the dataset, then asks Gemini to create an analysis plan.
2. **Executor** runs each planned tool and records successful results or errors.
3. **Evaluator** checks whether the analysis adequately answers the business question.
4. **Revision** optionally adds up to four relevant follow-up analyses, up to a maximum of two evaluation rounds.
5. **Completion** assigns a completed, partially completed, or failed status.
6. **Chart generator** creates JSON-serializable chart specifications.
7. **Report generator** creates and formats the final business-facing report.

## Project Structure

```text
.
├── app.py                         # Streamlit application
├── main.py                        # CSV profiling command-line example
├── test.ipynb                     # Example notebook for statistical tools
├── requirements.txt               # Python dependencies
├── data/
│   └── raw/
│       └── telco_churn.csv        # Sample Telco customer-churn dataset
├── src/
│   ├── ingestion/
│   │   ├── loader.py              # CSV loading and validation
│   │   └── profiler.py            # Dataset profiling
│   ├── agents/
│   │   ├── planner.py             # Gemini-powered analysis planner
│   │   ├── evaluator.py           # Gemini-powered result evaluator
│   │   ├── report_generator.py    # Gemini-powered report generation
│   │   ├── chart_generator.py     # Chart specification generation
│   │   └── workflow.py            # LangGraph workflow
│   └── tools/
│       └── statistical_tools.py   # Statistical analysis tools
└── tests/
    ├── test_ingestion.py
    └── test_statistical_tools.py
```

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or newer
- A Google Gemini API key
- Internet access for Gemini API calls

The project uses Streamlit and Plotly for the interface and visualizations. If they are not already installed, install them as shown below.

## Installation

Create and activate a virtual environment.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install streamlit plotly
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install streamlit plotly
```

## Configuration

Create a `.env` file in the project root:

```dotenv
GEMINI_API_KEY=your_google_gemini_api_key
MODEL_NAME=gemini-3.1-flash-lite
```

`GEMINI_API_KEY` is required for planning, evaluation, and report generation.

`MODEL_NAME` is optional. If omitted, the application uses `gemini-3.1-flash-lite`.

Keep `.env` private and do not commit API keys to source control.

## Running the Application

Start the Streamlit app from the project root:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, typically `http://localhost:8501`.

Then:

1. Upload a CSV file.
2. Review the preview and dimensions in the sidebar.
3. Enter a business question.
4. Select **Run Analysis**.
5. Review execution status, visualizations, plans, and the final report.
6. Download the report as `data_analysis_report.md`.

Example question:

```text
Identify the factors associated with customer churn and understand which customer segments are more likely to churn.
```

## Other Entry Points

Profile the included dataset from the command line:

```bash
python main.py
```

Statistical tool examples are also provided in `test.ipynb`.

## Available Statistical Tools

| Tool | Purpose |
|---|---|
| `missing_value_analysis` | Counts missing values and missing percentages for every column |
| `numerical_analysis` | Returns descriptive statistics for numerical columns |
| `categorical_analysis` | Counts category frequencies and percentages |
| `correlation_analysis` | Calculates Pearson, Spearman, or Kendall correlations |
| `hypothesis_testing` | Uses Welch's t-test for a numerical outcome or chi-square testing for categorical variables |
| `outlier_analysis` | Uses the IQR method to identify potential numerical outliers |

The tools do not clean or impute data; missing-value analysis is diagnostic only. Hypothesis tests and correlations identify associations, not causation.

## Running Tests

Run the test suite from the project root:

```bash
pytest
```

The tests cover CSV loading, dataset profiling, missing-value analysis, descriptive statistics, categorical distributions, correlations, hypothesis testing, and outlier detection.

## Data and Privacy

Uploaded CSVs are copied to a temporary file while the workflow runs. The temporary file is deleted in the `finally` block after processing.

When Gemini models are used, the user question, dataset profile, planned analysis, and execution results are sent to Google's API. Do not upload sensitive or confidential data unless you have permission and your Gemini/API configuration meets your organization's privacy requirements.

## Limitations

- CSV is the only supported input format.
- The planner and evaluator depend on a valid Gemini API key and network access.
- Statistical operations are primarily descriptive and bivariate.
- Large datasets may increase API payload sizes and processing time.
- Correlations and hypothesis tests do not establish causality or independent predictive effects.
- Missing values are detected but not automatically cleaned or imputed.
- The workflow does not currently provide predictive machine-learning models.
