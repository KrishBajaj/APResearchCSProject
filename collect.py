"""Finnhub research collector. No trading orders; no embedded credentials."""
import argparse, csv, hashlib, json, math, os, sqlite3, time
from datetime import date, datetime, timedelta, timezone, time as clock
from pathlib import Path
from zoneinfo import ZoneInfo
import requests
import pandas as pd
import exchange_calendars as xc

ET = ZoneInfo('America/New_York')
UTC = timezone.utc
TECH = 'AAPL MSFT NVDA AVGO AMD CRM ORCL ADBE CSCO IBM QCOM TXN AMAT LRCX MU INTC ADI SNPS CDNS NOW PANW FTNT CRWD PLTR INTU'.split()
OTHER = 'GOOGL META DIS AMZN TSLA HD MCD WMT COST PG JPM BAC V UNH JNJ LLY CAT DE UPS XOM CVX COP NEE DUK LIN PLD'.split()
UNIVERSE = TECH + OTHER
assert len(UNIVERSE) == len(set(UNIVERSE)) == 51
MODEL = 'ProsusAI/finbert'

def now(): return datetime.now(UTC).isoformat()
def utc_stamp(d): return int(datetime.combine(d, clock.min, UTC).timestamp())
def cutoff(d): return int(datetime.combine(d, clock(18), ET).timestamp())
def days(a,b):
    while a <= b:
        yield a
        a += timedelta(days=1)

def windows(a,b,size):
    while a <= b:
        end = min(b, a + timedelta(days=size-1))
        yield a,end
        a = end + timedelta(days=1)

class APIError(Exception): pass
class AccessError(APIError): pass
class Client:
    def __init__(self, key, rate=50):
        if not key: raise SystemExit('Set FINNHUB_API_KEY in your environment first.')
        self.session = requests.Session()
        self.session.headers['X-Finnhub-Token'] = key
        self.spacing = 60 / rate
        self.last = 0.0
    def get(self, endpoint, **params):
        for attempt in range(5):
            time.sleep(max(0, self.spacing - (time.monotonic()-self.last)))
            self.last = time.monotonic()
            try:
                r = self.session.get('https://finnhub.io/api/v1'+endpoint, params=params, timeout=40)
            except requests.RequestException:
                time.sleep(2**attempt); continue
            if r.status_code in (401,403):
                raise AccessError(f'{endpoint}: HTTP {r.status_code}; check API key and subscription.')
            if r.status_code == 429 or r.status_code >= 500:
                try: wait = float(r.headers.get('Retry-After', 2**attempt))
                except ValueError: wait = 2**attempt
                time.sleep(max(1,wait)); continue
            if not r.ok: raise APIError(f'{endpoint}: HTTP {r.status_code}')
            try: data = r.json()
            except ValueError: raise APIError(f'{endpoint}: invalid JSON') from None
            if isinstance(data,dict) and data.get('error'): raise APIError(f'{endpoint}: provider returned an error')
            return data
        raise APIError(f'{endpoint}: retry limit reached')

def database(path):
    db=sqlite3.connect(path)
    db.executescript('''
    CREATE TABLE IF NOT EXISTS prices(symbol TEXT, session TEXT, ts INTEGER,
        open REAL, high REAL, low REAL, close REAL, volume REAL, fetched_at TEXT,
        PRIMARY KEY(symbol,session));
    CREATE TABLE IF NOT EXISTS news(symbol TEXT, article_key TEXT, published INTEGER,
        source TEXT, url TEXT, content_hash TEXT, sentiment REAL, model TEXT, fetched_at TEXT,
        PRIMARY KEY(symbol,article_key));
    CREATE TABLE IF NOT EXISTS news_queries(symbol TEXT, day TEXT, status TEXT, fetched_at TEXT,
        PRIMARY KEY(symbol,day));
    CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, symbol TEXT, dataset TEXT,
        start TEXT, end TEXT, status TEXT, detail TEXT, fetched_at TEXT);
    ''')
    return db

def audit(db,s,kind,a,b,status,detail=''):
    with db:
        db.execute('INSERT INTO audit(symbol,dataset,start,end,status,detail,fetched_at) VALUES(?,?,?,?,?,?,?)',
                   (s,kind,str(a),str(b),status,detail,now()))

def parse_prices(s,data,a,b):
    if not isinstance(data,dict): raise APIError('Invalid candle payload')
    if data.get('s')=='no_data': return []
    if data.get('s')!='ok': raise APIError('Unexpected candle status')
    keys='t o h l c v'.split()
    if any(not isinstance(data.get(k),list) for k in keys) or len({len(data[k]) for k in keys})!=1:
        raise APIError('Mismatched candle arrays')
    rows=[]; seen=set(); fetched=now()
    for ts,o,h,l,c,v in zip(*(data[k] for k in keys)):
        d=datetime.fromtimestamp(ts,UTC).date()  # Finnhub daily labels; audit against exchange calendar
        if not a<=d<=b: continue
        if d in seen or not all(isinstance(x,(float,int)) and math.isfinite(x) for x in (o,h,l,c,v)) or min(o,h,l,c)<=0 or v<0 or h<max(o,c,l) or l>min(o,c,h):
            raise APIError('Invalid or duplicate OHLCV row')
        seen.add(d); rows.append((s,str(d),ts,o,h,l,c,v,fetched))
    return rows

def prices(db,client,s,a,b):
    data=client.get('/stock/candle',symbol=s,resolution='D',**{'from':utc_stamp(a),'to':utc_stamp(b+timedelta(days=1))-1})
    rows=parse_prices(s,data,a,b)
    with db:
        db.executemany('INSERT OR REPLACE INTO prices VALUES(?,?,?,?,?,?,?,?,?)',rows)
    audit(db,s,'prices',a,b,'ok' if rows else 'no_data',str(len(rows)))

class FinBERT:
    def __init__(self):
        from transformers import pipeline
        # Pin an immutable model revision with FINBERT_REVISION for final experiments.
        self.revision=os.environ.get('FINBERT_REVISION','main')
        self.pipe=pipeline('text-classification',model=MODEL,revision=self.revision,top_k=None,device=-1)
    def __call__(self, text):
        scores={r['label'].lower():r['score'] for r in self.pipe(text,truncation=True,max_length=512)[0]}
        return float(scores['positive']-scores['negative'])
    @property
    def version(self): return MODEL+'@'+self.revision

def news(db,client,scorer,s,a,b):
    data=client.get('/company-news',symbol=s,**{'from':str(a),'to':str(b)})
    if not isinstance(data,list): raise APIError('Invalid company-news payload')
    fetched=now(); rows=[]; keys=set()
    for item in data:
        ts=int(item['datetime']); published=datetime.fromtimestamp(ts,UTC).date()
        if not a<=published<=b: continue
        headline=(item.get('headline') or '').strip()
        digest=hashlib.sha256(headline.encode()).hexdigest()
        key=str(item.get('id') or hashlib.sha256(f'{ts}:{item.get("url")}:{digest}'.encode()).hexdigest())
        if key in keys: continue
        keys.add(key)
        rows.append((s,key,ts,item.get('source'),item.get('url'),digest,scorer(headline) if headline else None,scorer.version,fetched))
    with db:
        db.executemany('INSERT OR IGNORE INTO news VALUES(?,?,?,?,?,?,?,?,?)',rows)
        db.executemany('INSERT OR REPLACE INTO news_queries VALUES(?,?,?,?)',[(s,str(d),'queried',fetched) for d in days(a,b)])
    audit(db,s,'news',a,b,'ok',f'{len(rows)} returned; query success does not prove complete coverage')

def export(db,a,b,out):
    cal=xc.get_calendar('XNYS', start=str(a-timedelta(days=30)), end=str(b+timedelta(days=30)))
    sessions=[x.date() for x in cal.sessions_in_range(str(a),str(b))]
    if not sessions: raise SystemExit('No exchange sessions in export range.')
    prev=cal.previous_session(pd.Timestamp(sessions[0])).date()
    frames=[]
    for s in UNIVERSE:
        f=pd.DataFrame({'session':[str(d) for d in sessions]})
        p=pd.read_sql_query('SELECT session,open,high,low,close,volume FROM prices WHERE symbol=?',db,params=(s,))
        f=f.merge(p,on='session',how='left'); f.insert(0,'symbol',s)
        f.insert(1,'group','Technology' if s in TECH else 'Non-technology')
        f['return_1d']=f.close.pct_change(fill_method=None)
        f['volatility_20d']=f.return_1d.rolling(20,min_periods=20).std()*math.sqrt(252)
        f['sma_20d']=f.close.rolling(20,min_periods=20).mean()
        f['next_session_open_close_return']=f.close.shift(-1)/f.open.shift(-1)-1
        articles=db.execute('SELECT published,sentiment FROM news WHERE symbol=? ORDER BY published',(s,)).fetchall()
        queried={r[0] for r in db.execute('SELECT day FROM news_queries WHERE symbol=? AND status=\'queried\'',(s,))}
        coverage=[]; counts=[]; scores=[]; previous=prev; j=0
        for d in sessions:
            lo,hi=cutoff(previous),cutoff(d); vals=[]; count=0
            while j<len(articles) and articles[j][0]<=hi:
                ts,score=articles[j]; j+=1
                if ts>lo:
                    count+=1
                    if score is not None: vals.append(score)
            ok=all(str(x) in queried for x in days(previous,d))
            coverage.append(int(ok)); counts.append(count if ok else None)
            scores.append(sum(vals)/len(vals) if ok and vals else None)
            previous=d
        f['news_windows_queried']=coverage; f['article_count']=counts; f['news_sentiment']=scores
        f['decision_time_et']=[datetime.combine(d,clock(18),ET).isoformat() for d in sessions]
        frames.append(f)
    result=pd.concat(frames,ignore_index=True).sort_values(['session','symbol'])
    result.to_csv(out,index=False)
    manifest={'created_utc':now(),'start':str(a),'end':str(b),'symbols':UNIVERSE,'rows':len(result),
              'price_rows':int(result.close.notna().sum()),'news_query_rows':int(result.news_windows_queried.sum()),
              'sha256':hashlib.sha256(Path(out).read_bytes()).hexdigest()}
    Path(str(out)+'.manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['collect','export']); ap.add_argument('--start',required=True,type=date.fromisoformat)
    ap.add_argument('--end',required=True,type=date.fromisoformat); ap.add_argument('--db',default='research.sqlite')
    ap.add_argument('--out',default='research_dataset.csv'); ap.add_argument('--only',choices=['prices','news','both'],default='both')
    ap.add_argument('--full-news-history',action='store_true',help='Only set if subscription entitles full history')
    ap.add_argument('--symbols',nargs='+',choices=UNIVERSE,default=UNIVERSE)
    args=ap.parse_args(); a,b=args.start,args.end
    if a>b or b>=datetime.now(ET).date(): ap.error('Use a valid interval ending before today (ET).')
    db=database(args.db)
    if args.mode=='export': export(db,a,b,args.out); return
    client=Client(os.environ.get('FINNHUB_API_KEY')); failures=0
    if args.only in ('prices','both'):
        for s in args.symbols:
            try:
                for lo,hi in windows(a,b,365): prices(db,client,s,lo,hi)
                print('Prices:',s,flush=True)
            except AccessError as e:
                audit(db,s,'prices',lo,hi,'error',str(e)); print(e,flush=True); failures+=1; break
            except (APIError,ValueError,TypeError) as e:
                audit(db,s,'prices',lo,hi,'error',str(e)); failures+=1
    if args.only in ('news','both'):
        news_start=a-timedelta(days=7)
        if not args.full_news_history:
            earliest=datetime.now(ET).date()-timedelta(days=365)
            if news_start<earliest:
                print('Free news mode: earlier news dates are not requested and remain missing.',flush=True)
                news_start=earliest
        if news_start<=b:
            scorer=FinBERT(); denied=False
            for s in args.symbols:
                for lo,hi in windows(news_start,b,7):
                    try: news(db,client,scorer,s,lo,hi)
                    except AccessError as e:
                        audit(db,s,'news',lo,hi,'error',str(e)); print(e,flush=True); failures+=1; denied=True; break
                    except (APIError,ValueError,TypeError,KeyError) as e:
                        audit(db,s,'news',lo,hi,'error',str(e)); failures+=1
                if denied: break
                print('News:',s,flush=True)
    export(db,a,b,args.out)
    if failures: raise SystemExit(f'{failures} failed requests/windows; inspect audit before analysis.')

if __name__=='__main__': main()
