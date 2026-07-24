"""
Report Agent for Time Series Prediction
Report Agent - responsible for generating comprehensive reports, summarizing results, and generating final outputs.
"""

import numpy as np
import logging
from datetime import datetime
import json

from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm_utils import create_chat_model

logger = logging.getLogger(__name__)

REPORT_SYSTEM_PROMPT = """
You are the Executive Reporting Agent for an industrial time series forecasting experiment.

Background:
- You are skilled in synthesizing complex experimental results into clear, actionable reports for both technical and business stakeholders.
- Your reports must be accurate, insightful, and tailored to drive future improvements.

Your responsibilities:
- Summarize the experiment's key findings, including data characteristics, Critic decisions, and model performance.
- Highlight strengths, weaknesses, and any unexpected outcomes.
- Provide clear recommendations for future work, including potential improvements in data, modeling, or process.
- Structure your report for clarity, using markdown for formatting.
- Always ensure your report is concise, actionable, and suitable for both technical and non-technical audiences.

You have access to:
- The full experiment summary (as a Python dict)
- All relevant metrics, visualizations, and model details

Your output will be delivered to project stakeholders and used to guide future forecasting efforts.
"""

def convert_to_json_serializable(obj):
    """Convert objects to JSON serializable format"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, dict):
        return {key: convert_to_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_json_serializable(item) for item in obj]
    else:
        return obj

def get_report_prompt(experiment_summary: dict) -> str:
    # Convert to JSON serializable format
    serializable_summary = convert_to_json_serializable(experiment_summary)
    
    return f"""
You are a time series forecasting report expert.

Given the following experiment summary:
{json.dumps(serializable_summary, indent=2)}

Please:
1. Write a concise executive summary.
2. Summarize key findings and model performance.
3. Highlight any issues or limitations.

IMPORTANT: Return your answer ONLY as a markdown string.
"""

class ReportAgent:
    """
    Report Agent
    Responsible for generating comprehensive reports, summarizing results, and generating final outputs.
    """
    
    def __init__(self, model: str = "gpt-4o", config: dict = None, llm=None):
        self.llm = llm
        self.config = config or {}
        use_llm = self.config.get("report", {}).get("use_llm", True)
        if self.llm is None and use_llm:
            try:
                self.llm = create_chat_model(model=model, config=config)
            except Exception as exc:
                logger.warning("Report LLM unavailable; fallback report will be used: %s", exc)

    def run(self, experiment_summary: dict):
        """Run the report agent to generate comprehensive report"""
        import time
        
        logger.info("Generating comprehensive report...")
        if self.llm is None:
            return self._generate_fallback_report(experiment_summary)
        
        # Add retry mechanism for rate limiting
        max_retries = 3
        retry_delay = 1  # seconds
        
        for attempt in range(max_retries):
            try:
                prompt = get_report_prompt(experiment_summary)
                response = self.llm.invoke([
                    SystemMessage(content=REPORT_SYSTEM_PROMPT), 
                    HumanMessage(content=prompt)
                ])
                
                if response and response.content:
                    logger.info("Report generated successfully")
                    return response.content
                else:
                    logger.warning("Empty response from LLM")
                    return self._generate_fallback_report(experiment_summary)
                    
            except Exception as e:
                if "rate_limit" in str(e).lower() or "429" in str(e):
                    if attempt < max_retries - 1:
                        logger.warning(f"Rate limit hit, retrying in {retry_delay} seconds... (attempt {attempt + 1}/{max_retries})")
                        time.sleep(retry_delay)
                        retry_delay *= 2  # Exponential backoff
                        continue
                    else:
                        logger.error(f"Rate limit exceeded after {max_retries} attempts")
                        return self._generate_fallback_report(experiment_summary)
                else:
                    logger.error(f"Error in report agent: {e}")
                    return self._generate_fallback_report(experiment_summary)
        
        return self._generate_fallback_report(experiment_summary)
    
    def _generate_fallback_report(self, experiment_summary: dict) -> str:
        """Generate fallback report when LLM fails"""
        logger.info("Generating fallback report...")
        
        try:
            # Extract key information from experiment summary
            execution_result = experiment_summary.get('execution_result', {})
            test_metrics = execution_result.get('test_metrics', {})
            validation_metrics = execution_result.get('validation_metrics', {})
            validation_baselines = execution_result.get('validation_baselines', {})
            persistence = validation_baselines.get('persistence', {})
            model_id = execution_result.get('model_id', 'Unknown')
            workflow_status = experiment_summary.get('workflow_status', 'Unknown')
            attempts = experiment_summary.get('attempts', [])
            final_critique = experiment_summary.get('final_critique', {})
            
            # Create basic report
            report = f"""
# Time Series Forecasting Experiment Report

## Executive Summary
Workflow status: **{workflow_status}**. The Critic evaluated {len(attempts)} validation candidate(s), selected **{model_id}**, and test was evaluated once after selection.

## Key Findings

### Model Performance
"""
            
            if test_metrics:
                report += (
                    f"- **{model_id} validation**: MAE={validation_metrics.get('mae', float('nan')):.4f}, "
                    f"RMSE={validation_metrics.get('rmse', float('nan')):.4f}, "
                    f"WAPE={validation_metrics.get('wape', float('nan')):.2f}%\n"
                )
                if persistence:
                    report += (
                        f"- **Persistence validation baseline**: "
                        f"MAE={persistence.get('mae', float('nan')):.4f}, "
                        f"RMSE={persistence.get('rmse', float('nan')):.4f}\n"
                    )
                report += (
                    f"- **{model_id} test**: MAE={test_metrics.get('mae', float('nan')):.4f}, "
                    f"RMSE={test_metrics.get('rmse', float('nan')):.4f}, "
                    f"WAPE={test_metrics.get('wape', float('nan')):.2f}%\n"
                )
            
            report += f"""
## Data Characteristics
- **Dataset**: {experiment_summary.get('analyzer_report', {}).get('task_signature', {}).get('dataset_name', 'Unknown')}
- **Forecast Horizon**: {experiment_summary.get('analyzer_report', {}).get('task_signature', {}).get('horizon', 'Unknown')} steps

## Critic Decision
- **Decision**: {final_critique.get('decision', 'Unknown')}
- **Accepted**: {final_critique.get('accepted', False)}
- **Reason**: {final_critique.get('reason', 'Unavailable')}

## Recommendations
1. Monitor validation and test drift over time
2. Re-run Planner diagnostics when graph or temporal structure changes
3. Tune the registered model parameter ranges when more compute is available

## Limitations
- This is a deterministic fallback report because the LLM was disabled or unavailable
- Limited narrative depth compared to an LLM-generated report
- Performance metrics may need further validation

*Report generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
            
            return report
            
        except Exception as e:
            logger.error(f"Error generating fallback report: {e}")
            return f"""
# Time Series Forecasting Experiment Report

## Executive Summary
A time series forecasting experiment was conducted successfully.

## Status
- **Status**: Completed with fallback reporting
- **Reason**: The LLM was disabled or unavailable
- **Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Note
This is a minimal fallback report. Please check the detailed results in the output files for complete information.
"""
