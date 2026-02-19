# ShelfSense RAG API

A Retrieval-Augmented Generation API for intelligent Minimum Stock Level (MSL) recommendations for automotive parts inventory management.

## Features

- **AI-Powered MSL Calculations**: Uses Ollama LLM for intelligent stock level recommendations
- **Vector Similarity Search**: Finds relevant parts using semantic embeddings
- **RESTful API**: FastAPI-based endpoints for easy integration
- **PostgreSQL Integration**: Robust data storage with JSON support
- **Real-time Processing**: Process transaction data and generate summaries on demand

## Prerequisites

- Python 3.8+
- PostgreSQL 12+
- Ollama with llama3.2 model
- Virtual environment (recommended)

## Installation

1. **Clone the repository**
   ```bash
   cd shelfSense/ai
   ```

2. **Set up virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your database credentials
   ```

5. **Install and start Ollama**
   ```bash
   # Install Ollama (macOS)
   brew install ollama
   
   # Start Ollama service
   ollama serve
   
   # Pull the model (in another terminal)
   ollama pull llama3.2
   ```

## Configuration

Create a `.env` file with your database configuration:

```env
DATABASE_URL=postgresql://username:password@localhost:5432/shelfsense
```

## Usage

### 1. Start the API Server

```bash
python main.py
```

The API will be available at `http://localhost:8000`

### 2. Process Transaction Data

```bash
python data_processor_main.py [data_file.json]
```

This will:
- Analyze transaction patterns
- Generate AI-powered summaries
- Calculate MSL using Ollama
- Store embeddings for similarity search

### 3. API Endpoints

#### Health Check
```bash
GET /health
```

#### Get Part Summaries
```bash
GET /summaries?limit=10&offset=0
```

#### MSL Recommendation
```bash
POST /ask-msl
Content-Type: application/json

{
  "question": "What MSL do you recommend for power supply parts?"
}
```

#### Data Ingestion
```bash
POST /ingest
Content-Type: multipart/form-data

# Upload JSON file with transaction data
```

## Data Format

Input JSON should contain transaction records with the following structure:

```json
[
  {
    "partcode": 1906051,
    "partname": "POWER SUPPLY - 400W",
    "sourceWarehouseName": "Main Warehouse",
    "destinationWarehouseName": "Distribution Center",
    "qty": 25,
    "created": "2023-07-15T10:30:00Z"
  }
]
```

## API Response Examples

### MSL Recommendation Response
```json
{
  "msl": 45,
  "explanation": "Based on historical usage patterns and demand variability, recommended MSL is 45 units...",
  "context_summaries": [
    "Part 1906051 shows consistent demand with 13.7 units monthly average..."
  ]
}
```

### Part Summary Response
```json
{
  "summaries": [
    {
      "id": 1,
      "partcode": 1906051,
      "destination_warehouse_name": "Main Warehouse",
      "summary_text": "Part 1906051 (POWER SUPPLY - 400W) analysis...",
      "msl_calculated": 45.0,
      "created_at": "2025-08-05T10:30:00"
    }
  ],
  "total": 1
}
```

## Development

### Project Structure
```
shelfSense/ai/
├── main.py                 # FastAPI application
├── database.py             # Database models and connection
├── embedding_service.py    # Text embedding service
├── ollama_service.py       # Ollama LLM integration
├── data_processor_main.py  # Data processing script
├── requirements.txt        # Python dependencies
└── README.md
```

### Core Services

- **EmbeddingService**: Handles text vectorization using sentence-transformers
- **OllamaService**: Interfaces with Ollama for MSL calculations
- **NewDataProcessor**: Processes transaction data into summaries with Ollama MSL calculations

## Troubleshooting

### Common Issues

1. **Ollama connection failed**
   - Ensure Ollama service is running: `ollama serve`
   - Verify model is available: `ollama list`

2. **Database connection error**
   - Check PostgreSQL is running
   - Verify credentials in `.env` file
   - Ensure database exists

3. **Embedding model download**
   - First run may take time to download sentence-transformers model
   - Ensure stable internet connection

## License

This project is licensed under the MIT License.
