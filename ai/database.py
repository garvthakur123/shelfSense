from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text, Float, JSON
from sqlalchemy.orm import declarative_base, sessionmaker
import os
from dotenv import load_dotenv

load_dotenv()

# Database configuration
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://username:password@localhost:5432/shelfsense")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class PartSummary(Base):
    """
    Table to store part usage summaries with embeddings
    """
    __tablename__ = "part_summaries"
    
    id = Column(Integer, primary_key=True, index=True)
    partcode = Column(Integer, nullable=False, index=True)
    partname = Column(String(255), nullable=True)  # Part name field
    destination_warehouse_name = Column(String(255), nullable=False, index=True)
    state = Column(String(50), nullable=True, index=True)  # New field for state
    summary_text = Column(Text, nullable=False)
    embedding_json = Column(JSON, nullable=False) 
    msl_calculated = Column(Float, nullable=True) 
    total_ordered_qty_6months = Column(Integer, nullable=True)  # Updated from total_qty_6months
    total_current_qty_6months = Column(Integer, nullable=True)   # New field for currentQty
    avg_ordered_qty_3months = Column(Float, nullable=True)      # Updated from avg_qty_3months
    avg_current_qty_3months = Column(Float, nullable=True)      # New field for currentQty
    peak_month_ordered_qty = Column(Integer, nullable=True)     # Updated from peak_month_qty
    peak_month_current_qty = Column(Integer, nullable=True)     # New field for currentQty
    peak_month = Column(String(20), nullable=True)
    created_at = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, nullable=True)

def create_tables():
    """Create all tables"""
    Base.metadata.create_all(bind=engine)

def get_db():
    """Dependency to get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
