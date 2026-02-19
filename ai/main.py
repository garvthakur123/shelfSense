from fastapi import FastAPI, HTTPException, Depends, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
import numpy as np
from sqlalchemy.orm import Session
from sqlalchemy import text, func
import json
import logging
import os

from database import create_tables, get_db, PartSummary
from embedding_service import embedding_service
from ollama_service import ollama_service
from data_processor_main import NewDataProcessor

# Configure logging for production
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ShelfSense RAG API",
    description="Retrieval-Augmented Generation API for Minimum Stock Level recommendations",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class MSLQuery(BaseModel):
    question: str

class MSLResponse(BaseModel):
    msl: int
    explanation: str
    context_summaries: List[str]

class IngestResponse(BaseModel):
    message: str
    summaries_created: int

@app.on_event("startup")
async def startup_event():
    """Initialize database and services on startup"""
    try:
        create_tables()
        
        if not ollama_service.check_ollama_running():
            logger.warning("Ollama service is not running. MSL queries will fail.")
        
    except Exception as e:
        logger.error(f"Error during startup: {e}")
        raise

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "ShelfSense RAG API is running",
        "version": "1.0.0",
        "status": "healthy"
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    try:
        # Check database connection
        db = next(get_db())
        db.execute(text("SELECT 1"))
        db_status = "healthy"
    except Exception as e:
        db_status = f"unhealthy: {str(e)}"
    
    # Check Ollama
    ollama_status = "healthy" if ollama_service.check_ollama_running() else "unhealthy"
    
    return {
        "database": db_status,
        "ollama": ollama_status,
        "embedding_service": "healthy"
    }

@app.post("/ingest", response_model=IngestResponse)
async def ingest_data(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Optional: Add /ingest endpoint to ingest fresh JSON data and update summaries
    """
    try:
        # Validate file type
        if not file.filename.endswith('.json'):
            raise HTTPException(status_code=400, detail="File must be a JSON file")
        
        # Save uploaded file temporarily
        temp_file_path = f"temp_{file.filename}"
        with open(temp_file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        logger.info("Processing uploaded JSON data...")
        
        # Use the new data processor
        processor = NewDataProcessor()
        success = processor.process_and_store(temp_file_path)
        
        if not success:
            raise HTTPException(status_code=500, detail="Failed to process data")
        
        # Clean up temp file
        os.remove(temp_file_path)
        
        # Get count of processed summaries from database
        count = db.query(PartSummary).count()
        
        return IngestResponse(
            message="Data ingested successfully",
            summaries_created=count
        )
        
    except Exception as e:
        logger.error(f"Error during data ingestion: {e}")
        if 'temp_file_path' in locals() and os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask-msl", response_model=MSLResponse)
async def ask_msl(query: MSLQuery, db: Session = Depends(get_db)):
    """
    Accept POST requests and return MSL recommendations using RAG
    """
    try:
        count = db.query(PartSummary).count()
        if count == 0:
            raise HTTPException(
                status_code=404, 
                detail="No part summaries found in database. Please ingest data first using /ingest endpoint."
            )
        
        question_embedding = embedding_service.generate_embedding(query.question)
        
        all_summaries = db.query(PartSummary).all()
        
        if not all_summaries:
            raise HTTPException(status_code=404, detail="No summaries found in database")
        
        similarities = []
        for summary in all_summaries:
            try:
                stored_embedding = np.array(json.loads(summary.embedding_json))
                similarity = np.dot(question_embedding, stored_embedding) / (
                    np.linalg.norm(question_embedding) * np.linalg.norm(stored_embedding)
                )
                similarities.append((summary, float(similarity)))
            except Exception as e:
                logger.warning(f"Error calculating similarity for partcode {summary.partcode}: {e}")
                similarities.append((summary, 0.0))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        similar_summaries = similarities[:3]
        
        if not similar_summaries:
            raise HTTPException(status_code=404, detail="No similar summaries found")
        
        context_summaries = [summary_obj.summary_text for summary_obj, score in similar_summaries]
        
        prompt = ollama_service.create_msl_prompt(context_summaries, query.question)
        llm_response = ollama_service.generate_response(prompt)
        parsed_response = ollama_service.parse_msl_response(llm_response)
        
        return MSLResponse(
            msl=parsed_response.get("msl", 0),
            explanation=parsed_response.get("explanation", "Unable to determine MSL"),
            context_summaries=context_summaries
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing MSL query: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/summaries")
async def get_summaries(
    limit: int = 10,
    offset: int = 0,
    db: Session = Depends(get_db)
):
    """Get stored part summaries for inspection"""
    try:
        # Select only the specific columns we need to avoid old column references
        summaries = db.query(
            PartSummary.id,
            PartSummary.partcode,
            PartSummary.destination_warehouse_name,
            PartSummary.state,
            PartSummary.summary_text,
            PartSummary.msl_calculated,
            PartSummary.total_ordered_qty_6months,
            PartSummary.total_current_qty_6months,
            PartSummary.created_at
        ).offset(offset).limit(limit).all()
        
        return {
            "summaries": [
                {
                    "id": summary.id,
                    "partcode": summary.partcode,
                    "destination_warehouse_name": summary.destination_warehouse_name,
                    "state": summary.state,
                    "summary_text": summary.summary_text,
                    "msl_calculated": summary.msl_calculated,
                    "total_ordered_qty_6months": summary.total_ordered_qty_6months,
                    "total_current_qty_6months": summary.total_current_qty_6months,
                    "created_at": summary.created_at
                }
                for summary in summaries
            ],
            "total": db.query(PartSummary).count()
        }
        
    except Exception as e:
        logger.error(f"Error fetching summaries: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/test/{warehouseName}")
async def test_warehouse_route(warehouseName: str):
    """Test route to verify path parameter is working"""
    return {"received": warehouseName, "message": "Route is working"}


@app.get("/summaries/{warehouseName}")
async def get_summaries_by_warehouse(
    warehouseName: str,
    limit: int = 10,
    offset: int = 0,
    db: Session = Depends(get_db)
):
    """Get parts and their MSL for a specific warehouse"""
    try:
        print(f"Fetching summaries for warehouse: {warehouseName}")
        import re
        
        formatted_warehouse_name = re.sub(r'(?<!^)(?=[A-Z])', ' ', warehouseName)    
        print(f"Input: '{warehouseName}' → Formatted: '{formatted_warehouse_name}'")
        existing_warehouses = db.query(PartSummary.destination_warehouse_name).distinct().all()
        existing_warehouse_names = [w[0] for w in existing_warehouses]
        print(f"Available warehouses: {existing_warehouse_names}")
        
        summaries = db.query(
            PartSummary.partcode,
            PartSummary.partname,
            PartSummary.msl_calculated,
            PartSummary.state,
            PartSummary.total_ordered_qty_6months,
            PartSummary.total_current_qty_6months
        ).filter(
            PartSummary.destination_warehouse_name == formatted_warehouse_name
        ).offset(offset).limit(limit).all()
        
        total_count = db.query(PartSummary).filter(
            PartSummary.destination_warehouse_name == formatted_warehouse_name
        ).count()
        
        return {
            "warehouse": formatted_warehouse_name,
            "input_format": warehouseName,  # Show what was sent
            "available_warehouses": existing_warehouse_names,  # Temporary debug info
            "parts": [
                {
                    "partcode": summary.partcode,
                    "msl_calculated": summary.msl_calculated,
                    "partName": summary.partname,
                    "state": summary.state,
                    "total_ordered_qty_6months": summary.total_ordered_qty_6months,
                    "total_current_qty_6months": summary.total_current_qty_6months
                }
                for summary in summaries
            ],
            "total": total_count
        }
        
    except Exception as e:
        logger.error(f"Error fetching summaries for warehouse {warehouseName}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/warehouses")
async def get_all_warehouses(db: Session = Depends(get_db)):
    """Get all warehouses with their details and statistics"""
    try:
        # Get all warehouse data with part codes
        warehouse_parts = db.query(
            PartSummary.destination_warehouse_name,
            PartSummary.state,
            PartSummary.partcode,
            PartSummary.total_ordered_qty_6months,
            PartSummary.total_current_qty_6months,
            PartSummary.msl_calculated
        ).all()
        
        # Group by warehouse name to make them unique
        warehouse_dict = {}
        
        for row in warehouse_parts:
            warehouse_name = row.destination_warehouse_name
            
            if warehouse_name not in warehouse_dict:
                warehouse_dict[warehouse_name] = {
                    "warehouse_name": warehouse_name,
                    "state": row.state,
                    "part_codes": [],
                    "total_parts": 0,
                    "total_ordered_qty_6months": 0,
                    "total_current_qty_6months": 0,
                    "msl_values": []
                }
            
            # Add part code and aggregate data
            warehouse_dict[warehouse_name]["part_codes"].append(row.partcode)
            warehouse_dict[warehouse_name]["total_parts"] += 1
            warehouse_dict[warehouse_name]["total_ordered_qty_6months"] += row.total_ordered_qty_6months or 0
            warehouse_dict[warehouse_name]["total_current_qty_6months"] += row.total_current_qty_6months or 0
            if row.msl_calculated:
                warehouse_dict[warehouse_name]["msl_values"].append(row.msl_calculated)
        
        # Process warehouses and calculate final metrics
        warehouses = []
        for warehouse_name, data in warehouse_dict.items():
            # Calculate average MSL
            avg_msl = sum(data["msl_values"]) / len(data["msl_values"]) if data["msl_values"] else 0
            
            # Calculate inventory utilization
            inventory_utilization = (
                (data["total_current_qty_6months"] / max(data["total_ordered_qty_6months"], 1)) * 100
            ) if data["total_ordered_qty_6months"] > 0 else 0
            
            warehouse_info = {
                "warehouse_name": warehouse_name,
                "state": data["state"],
                "part_codes": data["part_codes"],
                "total_parts": data["total_parts"],
                "total_ordered_qty_6months": data["total_ordered_qty_6months"],
                "total_current_qty_6months": data["total_current_qty_6months"],
                "average_msl": round(avg_msl, 2),
                "inventory_utilization": round(inventory_utilization, 2)
            }
            warehouses.append(warehouse_info)
        
        # Sort warehouses by total parts (descending)
        warehouses.sort(key=lambda x: x['total_parts'], reverse=True)
        
        # Calculate summary statistics
        total_warehouses = len(warehouses)
        total_parts_across_all = sum(w['total_parts'] for w in warehouses)
        total_ordered_all = sum(w['total_ordered_qty_6months'] for w in warehouses)
        total_current_all = sum(w['total_current_qty_6months'] for w in warehouses)
        
        return {
            "summary": {
                "total_warehouses": total_warehouses,
                "total_parts_tracked": total_parts_across_all,
                "total_ordered_qty_6months": total_ordered_all,
                "total_current_qty_6months": total_current_all,
                "overall_utilization": round(
                    (total_current_all / max(total_ordered_all, 1)) * 100, 2
                )
            },
            "warehouses": warehouses
        }
        
    except Exception as e:
        logger.error(f"Error fetching warehouse details: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
