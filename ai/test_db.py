#!/usr/bin/env python3
"""
Test script to create database tables and verify structure
"""

from database import create_tables, SessionLocal, PartSummary
from sqlalchemy import text

def main():
    print('🔧 Creating/updating database tables...')
    try:
        # Create tables with new schema
        create_tables()
        print('✅ Database tables created/updated successfully')
        
        # Test database connection
        session = SessionLocal()
        result = session.execute(text('SELECT 1')).scalar()
        print('✅ Database connection test passed')
        
        # Check table structure
        result = session.execute(text("""
            SELECT column_name, data_type, is_nullable 
            FROM information_schema.columns 
            WHERE table_name = 'part_summaries' 
            ORDER BY ordinal_position
        """))
        
        print('\n📋 Current table structure for part_summaries:')
        columns = result.fetchall()
        for col in columns:
            print(f'  📄 {col[0]}: {col[1]} (nullable: {col[2]})')
        
        # Verify new columns exist
        new_columns = [
            'state', 
            'total_ordered_qty_6months', 
            'total_current_qty_6months',
            'avg_ordered_qty_3months',
            'avg_current_qty_3months', 
            'peak_month_ordered_qty',
            'peak_month_current_qty'
        ]
        
        existing_columns = [col[0] for col in columns]
        print('\n🔍 Checking for new columns:')
        for col in new_columns:
            if col in existing_columns:
                print(f'  ✅ {col}: EXISTS')
            else:
                print(f'  ❌ {col}: MISSING')
        
        session.close()
        print('\n🎉 Database setup completed!')
        
    except Exception as e:
        print(f'❌ Error: {e}')
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
