import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.models import init_db, Trader, Session as DBSess

DB_URL = 'sqlite:///nevup_memory.db'
SessionLocal = init_db(DB_URL)
db = SessionLocal()

print('Connected to DB:', DB_URL)
count = 0
for t in db.query(Trader).all():
    count += 1
    print('\nTRADER', t.id, getattr(t, 'name', None))
    sesss = db.query(DBSess).filter(DBSess.trader_id == t.id).order_by(DBSess.session_date).all()
    if not sesss:
        print('  (no sessions)')
    for s in sesss:
        print('  SESSION', s.id)

if count == 0:
    print('No traders found in DB')

db.close()
