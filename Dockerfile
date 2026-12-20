
FROM public.ecr.aws/lambda/python:3.13

# Install application dependencies
COPY requirements-lambda.txt ${LAMBDA_TASK_ROOT}/

RUN pip install --no-cache-dir \
    -r ${LAMBDA_TASK_ROOT}/requirements-lambda.txt

# Copy application code
COPY src/ ${LAMBDA_TASK_ROOT}/src/

COPY lambda_handler.py ${LAMBDA_TASK_ROOT}/

# Lambda entry point
CMD ["lambda_handler.lambda_handler"]
