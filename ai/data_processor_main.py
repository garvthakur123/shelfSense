#!/usr/bin/env python3
"""
Process transaction data to generate summaries and store in database with Ollama-calculated MSL
"""

import json
import os
import sys
from datetime import datetime
from collections import defaultdict
import pandas as pd
from tqdm import tqdm
import logging

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from database import SessionLocal, PartSummary, create_tables
from sqlalchemy import text
from sentence_transformers import SentenceTransformer
from ollama_service import ollama_service

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

class NewDataProcessor:
    def __init__(self):
        """Initialize the data processor"""
        self.model = None
        self.load_embedding_model()
        
        if not ollama_service.check_ollama_running():
            print("Warning: Ollama service not running. MSL calculations will use fallback method.")
        else:
            print("Ollama service ready for MSL calculations")
    
    def load_embedding_model(self):
        """Load the sentence transformer model"""
        try:
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise

    def analyze_transaction_data(self, data):
        """Analyze raw transaction data to generate part summaries by destination warehouse"""
        
        # Group by (partcode, destination_warehouse) combination
        part_warehouse_stats = defaultdict(lambda: {
            'partcode': None,
            'partname': None,
            'destination_warehouse': None,
            'state': None,
            'transactions': [],
            'total_ordered_qty': 0,
            'total_current_qty': 0,
            'source_warehouses': set(),
            'months': set()
        })
        
        for transaction in data:
            partcode = transaction.get('partcode')
            destination_warehouse = transaction.get('destinationWarehouseName', '')
            
            if not partcode or not destination_warehouse:
                continue
                
            # Create unique key for partcode + destination warehouse
            key = (partcode, destination_warehouse)
            
            part_warehouse_stats[key]['partcode'] = partcode
            part_warehouse_stats[key]['partname'] = transaction.get('partname', f'Part {partcode}')
            part_warehouse_stats[key]['destination_warehouse'] = destination_warehouse
            part_warehouse_stats[key]['state'] = transaction.get('State', '')  # New field
            part_warehouse_stats[key]['transactions'].append(transaction)
            
            # Handle new quantity fields
            ordered_qty = int(transaction.get('orderedQty', 0))
            current_qty = int(transaction.get('currentQty', 0))
            part_warehouse_stats[key]['total_ordered_qty'] += ordered_qty
            part_warehouse_stats[key]['total_current_qty'] += current_qty
            
            # Track source warehouses for this destination
            src_warehouse = transaction.get('sourceWarehouseName', '')
            if src_warehouse:
                part_warehouse_stats[key]['source_warehouses'].add(src_warehouse)
            
            # Track months
            created_date = transaction.get('created', '')
            if created_date:
                try:
                    date_obj = datetime.fromisoformat(created_date.replace('Z', '+00:00'))
                    month_key = f"{date_obj.year}-{date_obj.month:02d}"
                    part_warehouse_stats[key]['months'].add(month_key)
                except:
                    pass
        
        # Calculate derived metrics for each part-warehouse combination
        processed_parts = []
        for (partcode, destination_warehouse), stats in part_warehouse_stats.items():
            num_transactions = len(stats['transactions'])
            num_months = len(stats['months'])
            avg_ordered_qty_per_transaction = stats['total_ordered_qty'] / max(num_transactions, 1)
            avg_current_qty_per_transaction = stats['total_current_qty'] / max(num_transactions, 1)
            
            # Calculate monthly quantities for both ordered and current
            monthly_ordered_quantities = defaultdict(int)
            monthly_current_quantities = defaultdict(int)
            for transaction in stats['transactions']:
                created_date = transaction.get('created', '')
                if created_date:
                    try:
                        date_obj = datetime.fromisoformat(created_date.replace('Z', '+00:00'))
                        month_key = f"{date_obj.year}-{date_obj.month:02d}"
                        monthly_ordered_quantities[month_key] += int(transaction.get('orderedQty', 0))
                        monthly_current_quantities[month_key] += int(transaction.get('currentQty', 0))
                    except:
                        pass
            
            # Find peak months for both ordered and current quantities
            peak_ordered_month = max(monthly_ordered_quantities.items(), key=lambda x: x[1]) if monthly_ordered_quantities else ('Unknown', 0)
            peak_current_month = max(monthly_current_quantities.items(), key=lambda x: x[1]) if monthly_current_quantities else ('Unknown', 0)
            
            avg_monthly_ordered_qty = sum(monthly_ordered_quantities.values()) / max(len(monthly_ordered_quantities), 1)
            avg_monthly_current_qty = sum(monthly_current_quantities.values()) / max(len(monthly_current_quantities), 1)
            
            processed_part = {
                'partcode': partcode,
                'partname': stats['partname'],
                'destination_warehouse': destination_warehouse,
                'state': stats['state'],
                'total_ordered_qty': stats['total_ordered_qty'],
                'total_current_qty': stats['total_current_qty'],
                'num_transactions': num_transactions,
                'num_months': num_months,
                'avg_ordered_qty_per_transaction': avg_ordered_qty_per_transaction,
                'avg_current_qty_per_transaction': avg_current_qty_per_transaction,
                'avg_monthly_ordered_qty': avg_monthly_ordered_qty,
                'avg_monthly_current_qty': avg_monthly_current_qty,
                'peak_ordered_month': peak_ordered_month[0],
                'peak_ordered_month_qty': peak_ordered_month[1],
                'peak_current_month': peak_current_month[0],
                'peak_current_month_qty': peak_current_month[1],
                'source_warehouses': list(stats['source_warehouses']),
                'monthly_ordered_quantities': dict(monthly_ordered_quantities),
                'monthly_current_quantities': dict(monthly_current_quantities)
            }
            processed_parts.append(processed_part)
        
        return processed_parts

    def calculate_msl_with_ollama(self, part_data):
        """Calculate MSL using Ollama LLM based on part data"""
        try:
            prompt = f"""You are an expert in inventory management for gaming/wagering machine repair parts. Calculate the optimal Minimum Stock Level (MSL) for warehouse inventory.

CONTEXT: This part is used to repair gaming machines deployed nationwide. When machines break down, quick repairs are critical for business operations.

Part Code: {part_data['partcode']}
Part Name: {part_data['partname']}
Destination Warehouse: {part_data['destination_warehouse']}
State: {part_data['state']}
Total Ordered Quantity (6 months): {part_data['total_ordered_qty']} units
Total Current Quantity (6 months): {part_data['total_current_qty']} units
Average Monthly Ordered: {part_data['avg_monthly_ordered_qty']:.1f} units
Average Monthly Current: {part_data['avg_monthly_current_qty']:.1f} units
Peak Ordered Month: {part_data['peak_ordered_month_qty']} units in {part_data['peak_ordered_month']}
Peak Current Month: {part_data['peak_current_month_qty']} units in {part_data['peak_current_month']}
Number of Active Months: {part_data['num_months']} months
Number of Transactions: {part_data['num_transactions']}
Source Warehouses: {len(part_data['source_warehouses'])} locations

SUPPLY CHAIN CONSTRAINTS:
- If stock available at another warehouse: 1-3 days turnaround (picking + shipping)
- If stock needs ordering from supplier: 2-3 weeks lead time (includes MTS approval process)
- Machine downtime = lost revenue, so stockouts are costly

CRITICAL CONSIDERATIONS:
- Low usage might indicate stockouts preventing repairs (hidden demand)
- Transaction frequency patterns show actual repair demand
- Peak usage months may indicate seasonal machine stress or deployment cycles
- Multi-warehouse network provides backup stock options

Calculate MSL to minimize machine downtime while optimizing inventory costs. Consider both visible demand (transactions) and potential hidden demand (stockouts).

Respond with ONLY a single integer number representing the recommended MSL in units.

MSL:"""
            response = ollama_service.generate_response(prompt)
            
            # Extract the MSL number from response
            import re
            numbers = re.findall(r'\d+', response.strip())
            if numbers:
                msl = int(numbers[0])
                # Apply reasonable bounds based on ordered quantity
                min_msl = max(5, int(part_data['avg_monthly_ordered_qty'] * 0.5))
                max_msl = int(part_data['avg_monthly_ordered_qty'] * 6) if part_data['avg_monthly_ordered_qty'] > 0 else 50
                msl = max(min_msl, min(msl, max_msl))
                return msl
            else:
                # Fallback to simple calculation if parsing fails
                return max(10, int(part_data['avg_monthly_ordered_qty'] * 1.5))
                
        except Exception as e:
            logger.warning(f"Error calculating MSL with Ollama for part {part_data['partcode']}: {e}")
            # Fallback to simple calculation
            return max(10, int(part_data['avg_monthly_ordered_qty'] * 1.5))

    def generate_part_summary(self, part_data):
        """Generate a comprehensive summary for a part"""
        
        partcode = part_data['partcode']
        partname = part_data['partname']
        destination_warehouse = part_data['destination_warehouse']
        state = part_data['state']
        total_ordered_qty = part_data['total_ordered_qty']
        total_current_qty = part_data['total_current_qty']
        num_transactions = part_data['num_transactions']
        num_months = part_data['num_months']
        avg_monthly_ordered_qty = part_data['avg_monthly_ordered_qty']
        avg_monthly_current_qty = part_data['avg_monthly_current_qty']
        peak_ordered_month = part_data['peak_ordered_month']
        peak_ordered_month_qty = part_data['peak_ordered_month_qty']
        peak_current_month = part_data['peak_current_month']
        peak_current_month_qty = part_data['peak_current_month_qty']
        source_warehouses = part_data['source_warehouses']
        
        # Calculate MSL using Ollama
        calculated_msl = self.calculate_msl_with_ollama(part_data)
        
        # Performance classification based on ordered quantity
        if avg_monthly_ordered_qty >= 100:
            performance = "high-volume"
        elif avg_monthly_ordered_qty >= 50:
            performance = "medium-volume"
        elif avg_monthly_ordered_qty >= 20:
            performance = "regular-volume"
        else:
            performance = "low-volume"
        
        # Activity level
        if num_months >= 6:
            activity = "highly active"
        elif num_months >= 3:
            activity = "moderately active"
        else:
            activity = "limited activity"
        
        # Generate comprehensive summary
        summary = f"""Part {partcode} ({partname}) at {destination_warehouse} warehouse ({state}) is a {performance} gaming machine component with {activity} in repair operations.

Transaction Profile:
- Total ordered quantity: {total_ordered_qty:,} units
- Total current quantity: {total_current_qty:,} units
- Transaction frequency: {num_transactions} transactions over {num_months} months
- Average monthly ordered: {avg_monthly_ordered_qty:.1f} units
- Average monthly current: {avg_monthly_current_qty:.1f} units
- Peak ordered performance: {peak_ordered_month_qty} units in {peak_ordered_month}
- Peak current performance: {peak_current_month_qty} units in {peak_current_month}

Supply Chain Details:
- Location: {destination_warehouse} warehouse, {state}
- Source warehouses: {len(source_warehouses)} locations
- Supply network: {', '.join(source_warehouses[:3])}{'...' if len(source_warehouses) > 3 else ''}

MSL Recommendation:
- Calculated MSL: {calculated_msl} units
- Based on: Average ordered usage ({avg_monthly_ordered_qty:.1f}/month) + safety stock + demand variability
- Justification: {'High priority - consistent demand pattern' if avg_monthly_ordered_qty >= 50 else 'Medium priority - regular usage' if avg_monthly_ordered_qty >= 20 else 'Low priority - limited usage but still requires minimum stock'}

Performance Analysis:
This part shows {'consistent' if num_months >= 6 else 'seasonal' if num_months >= 3 else 'irregular'} demand patterns with 
{'excellent' if avg_monthly_ordered_qty >= 100 else 'good' if avg_monthly_ordered_qty >= 50 else 'moderate'} movement velocity.

Key Metrics:
- Movement consistency: {'High' if num_months >= 6 else 'Medium' if num_months >= 3 else 'Low'}
- Volume stability: {(peak_ordered_month_qty / max(avg_monthly_ordered_qty, 1)):.1f}x peak-to-average ratio
- Supply chain integration: {'Extensive' if len(source_warehouses) >= 5 else 'Moderate' if len(source_warehouses) >= 3 else 'Limited'}
- Recommended stock level: {calculated_msl} units for optimal inventory management
"""
        
        return summary.strip()

    def create_embedding(self, text):
        """Create embedding for text using SentenceTransformer"""
        try:
            embedding = self.model.encode(text, convert_to_tensor=False)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Failed to create embedding: {e}")
            return [0.0] * 384  # Return zero vector as fallback

    def process_and_store(self, json_file):
        """Main processing function"""
        
        if not os.path.exists(json_file):
            print(f"Error: File not found: {json_file}")
            return False
        
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            print(f"Loaded {len(data)} transactions")
        except Exception as e:
            logger.error(f"Failed to load data: {e}")
            return False
        
        # Analyze data to get part summaries
        part_summaries = self.analyze_transaction_data(data)
        
        try:
            create_tables()
            session = SessionLocal()
            session.execute(text("SELECT 1"))
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
            return False
        
        # Process and store each part
        processed_count = 0
        skipped_count = 0
        
        try:
            for part_data in tqdm(part_summaries, desc="Processing parts"):
                partcode = part_data['partcode']
                destination_warehouse = part_data['destination_warehouse']
                
                existing = session.query(PartSummary).filter_by(
                    partcode=partcode, 
                    destination_warehouse_name=destination_warehouse
                ).first()
                if existing:
                    skipped_count += 1
                    continue
                
                calculated_msl = self.calculate_msl_with_ollama(part_data)
                summary_text = self.generate_part_summary(part_data)
                embedding = self.create_embedding(summary_text)
                
                destination_warehouse = part_data['destination_warehouse']
                
                part_summary = PartSummary(
                    partcode=int(partcode),
                    destination_warehouse_name=destination_warehouse,
                    state=part_data['state'],
                    summary_text=summary_text,
                    total_ordered_qty_6months=int(part_data['total_ordered_qty']),
                    total_current_qty_6months=int(part_data['total_current_qty']),
                    avg_ordered_qty_3months=float(part_data['avg_monthly_ordered_qty']),
                    avg_current_qty_3months=float(part_data['avg_monthly_current_qty']),
                    peak_month_ordered_qty=int(part_data['peak_ordered_month_qty']),
                    peak_month=part_data['peak_ordered_month'],
                    peak_month_current_qty=int(part_data['peak_current_month_qty']),
                    msl_calculated=float(calculated_msl),
                    embedding_json=embedding,
                    created_at=datetime.now()
                )
                
                session.add(part_summary)
                processed_count += 1
                
                if processed_count % 50 == 0:
                    session.commit()
            
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Error during processing: {e}")
            return False
        finally:
            session.close()
        
        try:
            session = SessionLocal()
            total_count = session.query(PartSummary).count()
            session.close()
            print(f"Processing completed: {processed_count} processed, {skipped_count} skipped, {total_count} total records")
        except Exception as e:
            logger.error(f"Database verification failed: {e}")
        
        return True

def main():
    """Main function"""
    
    json_file = "new_data.json"
    
    if len(sys.argv) > 1:
        json_file = sys.argv[1]
    
    processor = NewDataProcessor()
    success = processor.process_and_store(json_file)
    
    if success:
        print("\nData processing completed successfully!")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
