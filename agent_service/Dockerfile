FROM python:3.13.3

WORKDIR /app

COPY agent_service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY agent_service/ ./agent_service/
COPY protos/ ./protos/
COPY shared/ ./shared/
COPY certs/ ./certs/
COPY .env .

CMD ["python", "-m", "agent_service.server"]
