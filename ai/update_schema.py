#!/usr/bin/env python3
"""
Add new columns to existing part_summaries table for the updated schema
"""

from database import SessionLocal
from sqlalchemy import text

def add_new_columns():
    """Add new columns to the part_summaries table"""
    session = SessionLocal()
    
    try:
        print("🔧 Adding new columns to part_summaries table...")
        
        # List of new columns to add
        new_columns = [
            "ALTER TABLE part_summaries ADD COLUMN IF NOT EXISTS state VARCHAR(50)",
            "ALTER TABLE part_summaries ADD COLUMN IF NOT EXISTS total_ordered_qty_6months INTEGER",
            "ALTER TABLE part_summaries ADD COLUMN IF NOT EXISTS total_current_qty_6months INTEGER", 
            "ALTER TABLE part_summaries ADD COLUMN IF NOT EXISTS avg_ordered_qty_3months FLOAT",
            "ALTER TABLE part_summaries ADD COLUMN IF NOT EXISTS avg_current_qty_3months FLOAT",
            "ALTER TABLE part_summaries ADD COLUMN IF NOT EXISTS peak_month_ordered_qty INTEGER",
            "ALTER TABLE part_summaries ADD COLUMN IF NOT EXISTS peak_month_current_qty INTEGER"
        ]
        
        # Execute each ALTER TABLE statement
        for sql in new_columns:
            try:
                session.execute(text(sql))
                column_name = sql.split()[-2]  # Extract column name
                print(f"  ✅ Added column: {column_name}")
            except Exception as e:
                print(f"  ⚠️  Column may already exist or error: {e}")
        
        session.commit()
        print("✅ All new columns added successfully!")
        
        # Verify the updated table structure
        result = session.execute(text("""
            SELECT column_name, data_type, is_nullable 
            FROM information_schema.columns 
            WHERE table_name = 'part_summaries' 
            ORDER BY ordinal_position
        """))
        
        print("\n📋 Updated table structure:")
        columns = result.fetchall()
        for col in columns:
            print(f"  📄 {col[0]}: {col[1]} (nullable: {col[2]})")
            
        # Check specifically for our new columns
        new_column_names = [
            'state', 
            'total_ordered_qty_6months', 
            'total_current_qty_6months',
            'avg_ordered_qty_3months',
            'avg_current_qty_3months', 
            'peak_month_ordered_qty',
            'peak_month_current_qty'
        ]
        
        existing_columns = [col[0] for col in columns]
        print('\n🔍 Verification of new columns:')
        all_good = True
        for col in new_column_names:
            if col in existing_columns:
                print(f'  ✅ {col}: EXISTS')
            else:
                print(f'  ❌ {col}: MISSING')
                all_good = False
        
        if all_good:
            print('\n🎉 Database schema update completed successfully!')
        else:
            print('\n⚠️  Some columns are still missing. Please check the errors above.')
            
    except Exception as e:
        session.rollback()
        print(f"❌ Error updating database schema: {e}")
        import traceback
        traceback.print_exc()
    finally:
        session.close()

if __name__ == "__main__":
    add_new_columns()
