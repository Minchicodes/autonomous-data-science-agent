import pandas as pd
import streamlit as st
import plotly.express as px

from src.aws.lambda_client import invoke_analysis


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Autonomous Data Science Agent",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Autonomous Data Science Agent")
st.write(
    "Upload a dataset, ask a business question, and let the "
    "agent plan, execute, evaluate, and report its analysis."
)


# # --------------------------------------------------
# # Workflow initialization
# # --------------------------------------------------
# @st.cache_resource
# def get_agent():
#     return build_workflow()

# --------------------------------------------------
# Sidebar: dataset upload
# --------------------------------------------------


import pandas as pd
import streamlit as st

from src.aws.s3_client import upload_file
import os

BUCKET = "autonomous-ds-agent-storage-2026"

st.sidebar.header("Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload a CSV file",
    type=["csv"],
)

if uploaded_file is not None:
    st.sidebar.success(f"Uploaded: {uploaded_file.name}")

    try:
        # Preview the uploaded dataset
        preview_df = pd.read_csv(uploaded_file)

        st.sidebar.caption(
            f"{preview_df.shape[0]:,} rows × "
            f"{preview_df.shape[1]} columns"
        )

        with st.expander("Preview uploaded dataset"):
            st.dataframe(
                preview_df.head(10),
                use_container_width=True,
            )

        # Save uploaded file temporarily
        os.makedirs("data/uploads", exist_ok=True)

        local_path = os.path.join(
            "data/uploads",
            uploaded_file.name
        )

        uploaded_file.seek(0)

        with open(local_path, "wb") as file:
            file.write(uploaded_file.getvalue())

        # Upload to S3
        s3_key = f"datasets/{uploaded_file.name}"

        upload_file(
            local_path=local_path,
            bucket=BUCKET,
            s3_key=s3_key
        )

        st.sidebar.success("Dataset successfully saved to S3!")

        st.session_state["dataset_s3_key"] = s3_key

    except Exception as error:
        st.sidebar.error(f"Dataset upload failed: {error}")


# --------------------------------------------------
# Main: business question
# --------------------------------------------------

st.subheader("What would you like to investigate?")

user_question = st.text_area(
    "Business question",
    placeholder=(
        "Example: Identify the factors associated with "
        "customer churn and understand which customer "
        "segments are more likely to churn."
    ),
    height=120,
)

run_button = st.button(
    "🚀 Run Analysis",
    type="primary",
    use_container_width=True,
)


# --------------------------------------------------
# Execute agent
# --------------------------------------------------


if run_button:

    if uploaded_file is None:
        st.warning("Please upload a CSV file first.")

    elif not user_question.strip():
        st.warning("Please enter a business question.")

    elif not st.session_state.get("dataset_s3_key"):
        st.warning("Dataset is not available in S3. Please upload again.")

    else:
        try:
            with st.spinner(
                "The agent is analyzing your dataset on AWS..."
            ):
                result = invoke_analysis(
                    user_question=user_question.strip(),
                    dataset_s3_key=st.session_state["dataset_s3_key"],
                    dataset_bucket=BUCKET,
                )

                st.success("Analysis completed!")


            # ------------------------------------------
            # Execution status
            # ------------------------------------------

            st.subheader("Execution Overview")

            results = result["execution_results"]

            successful = sum(
                item["status"] == "success"
                for item in results
            )

            failed = len(results) - successful

            col1, col2, col3 = st.columns(3)

            col1.metric("Total steps", len(results))
            col2.metric("Successful", successful)
            col3.metric("Failed", failed)

            st.caption(
                f"Workflow status: {result['status']} | "
                f"Evaluation rounds: {result['evaluation_round']}"
            )


            # ------------------------------------------
            # Visual Analysis
            # ------------------------------------------

            st.divider()
            st.subheader("📈 Visual Analysis")

            charts = result.get("charts", [])

            if charts:

                for chart in charts:

                    if chart["kind"] == "bar":

                        fig = px.bar(
                            x=chart["x"],
                            y=chart["y"],
                            labels={
                                "x": chart["x_label"],
                                "y": chart["y_label"],
                            },
                            title=chart["title"],
                            text=chart["y"],
                        )

                        fig.update_traces(
                            texttemplate="%{text:.2f}%",
                            textposition="outside",
                        )

                        fig.update_layout(
                            yaxis_range=[
                                0,
                                max(chart["y"]) * 1.2
                                if chart["y"] else 100,
                            ],
                            showlegend=False,
                        )

                        fig.add_annotation(
                            text=chart["annotation"],
                            xref="paper",
                            yref="paper",
                            x=0,
                            y=1.12,
                            showarrow=False,
                            align="left",
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True,
                        )

                    elif chart["kind"] == "heatmap":

                        fig = px.imshow(
                            chart["z"],
                            x=chart["x"],
                            y=chart["y"],
                            color_continuous_scale="RdBu",
                            zmin=-1,
                            zmax=1,
                            text_auto=".2f",
                            aspect="auto",
                            title=chart["title"],
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True,
                        )

            else:
                st.info(
                    "No visualizations were generated for this analysis.")


            # ------------------------------------------
            # Analysis plan
            # ------------------------------------------

            with st.expander("View analysis plan"):
                for step in result["analysis_plan"]["plan"]:
                    st.markdown(
                        f"**Step {step['step']}: "
                        f"{step['objective']}**"
                    )
                    st.write(f"Tool: `{step['tool_name']}`")
                    st.write(
                        f"Arguments: `{step['arguments']}`"
                    )

            # ------------------------------------------
            # Execution details
            # ------------------------------------------

            with st.expander("View execution details"):
                for item in results:
                    status_icon = (
                        "✅"
                        if item["status"] == "success"
                        else "❌"
                    )

                    st.markdown(
                        f"**{status_icon} Step {item['step']}: "
                        f"{item['tool_name']}**"
                    )

                    st.write(item["objective"])

                    if item["status"] == "success":
                        st.json(item["result"])
                    else:
                        st.error(item.get("error", "Unknown error"))

            # ------------------------------------------
            # Evaluator decision
            # ------------------------------------------

            with st.expander("View evaluator decision"):
                evaluation = result["evaluation"]

                st.write(
                    f"**Sufficient:** "
                    f"{evaluation['sufficient']}"
                )

                st.write(evaluation["assessment"])

                if evaluation["gaps"]:
                    st.markdown("**Identified gaps**")
                    for gap in evaluation["gaps"]:
                        st.write(f"- {gap}")

                if evaluation["additional_steps"]:
                    st.markdown("**Additional analyses requested**")
                    for step in evaluation["additional_steps"]:
                        st.write(
                            f"- {step['objective']} "
                            f"({step['tool_name']})"
                        )

            # ------------------------------------------
            # Final report
            # ------------------------------------------

            st.divider()
            st.subheader("Final Business Report")

            report = result.get("final_report", "")

            if report:
                st.markdown(report)

                st.download_button(
                    label="Download report",
                    data=report,
                    file_name="data_analysis_report.md",
                    mime="text/markdown",
                )
            else:
                st.warning("The workflow did not generate a report.")

        except Exception as error:
            st.error(f"Analysis failed: {error}")
            st.exception(error)


