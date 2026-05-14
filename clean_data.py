import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv('Data/SIMPLII.csv')

# ── Clean column names (strip whitespace) ────────────────────────────────────
df.columns = df.columns.str.strip()

# ── Drop credit card column ───────────────────────────────────────────────────
df = df.drop('Credit Card', axis=1)

# ── Fill missing values ───────────────────────────────────────────────────────
df['Funds In'] = df['Funds In'].fillna(0)
df['Funds Out'] = df['Funds Out'].fillna(0)

# ── Remove non-expense rows ───────────────────────────────────────────────────
# Card payment credits and cash back are not real expenses
df = df[df['Transaction Details'] != 'PAYMENT THANK YOU/PAIEMEN T MERCI']
df = df[~df['Transaction Details'].isin(['CASH BACK CREDIT', 'CREDIT ADJUSTMENT'])]

# ── Parse dates and extract time features ─────────────────────────────────────
df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
df['DayOfWeek'] = df['Date'].dt.dayofweek  # 0=Monday, 6=Sunday
df['Week'] = df['Date'].dt.isocalendar().week.astype(int)

# ── Categorise transactions ───────────────────────────────────────────────────
def categorize(transaction):
    t = transaction.upper()

    if any(x in t for x in ['REAL CANADIAN', 'FRESHCO', 'WAL-MART', 'WALMART', 'SOBEYS', 'SAFEWAY',
                              "ANDY'S NO FRILLS", 'INDIA MARKET', 'NEW ASIAN GROCERY', 'EAST INDIAN GROCERY',
                              'PC EXPRESS', 'SHERWOOD CO-OP', 'BULK BARN', "AMADO'S HALAL", 'SS REGINA']):
        return 'Groceries'

    elif any(x in t for x in ['TIM HORTONS', 'MCDONALD', 'A & W', 'A&W', 'KFC', 'SUBWAY', 'BURGER KING',
                               'TACO TIME', 'POPEYES', 'PIZZA PIZZA', 'PIZZA HUT', 'DOMINOS', 'PAPA JOHNS',
                               "KOOKO'S PIZZA", 'RED SWAN PIZZA', 'BARBURRITO', 'EXTREME PITA']):
        return 'Fast Food'

    elif any(x in t for x in ["CHICK'N", 'RAMEN', 'MARHABA', 'SAMOSA', 'BOMBAY SPICES', 'CURRY',
                               'INDIA CURRY', 'LITTLE NEPAL', 'CHIMNEY INDIAN', 'FLAVOURS OF INDIA',
                               'DAWAT INDIA', 'GINGER GARLIC', 'GWALIA SWEETS', 'ULTIMATE ROTISSERIE',
                               'BLANCO CANTINA', 'BOSTON PIZZA', 'THAI EXPRESS', 'TRIFON PIZZA',
                               'WINGO', "WING'O", 'INDRIA XPRESS', 'TAMARIND', 'ROYAL PAAN',
                               'NORTHGATE BAKERY', 'COBS BREAD', 'BOOSTER JUICE', 'OH DELHI',
                               'VICTORIAS TAVERN', 'TRACKS CAFE', 'JAVA JUNCTION', 'DRIP CAFE',
                               'DAIRY QUEEN', 'POUTINE KING', 'FAMOUS WOK', 'BK #',
                               'CHICK N TENDEES', 'LIN REMAN', 'INDIAN FOOD PALACE',
                               'VARIEDADES Y DELICIAS']):
        return 'Restaurants'

    elif any(x in t for x in ['STARBUCKS', 'GONGCHA', 'GONG CHA', 'COCA COLA', 'ROBINS']):
        return 'Cafes & Drinks'

    elif any(x in t for x in ['SKIPTHEDISHES', 'UBEREATS', 'DOORDASH', 'UBER EATS']):
        return 'Food Delivery'

    elif any(x in t for x in ['UBER CANADA/UBERTRIP', 'UBER* TRIP', 'UBER RIDES', 'LYFT',
                               'REGINA CABS', 'TRANSIT', 'PARKING', 'IMPARK', 'SKYXE',
                               'UBER CANADA', 'UBER* CASH', 'YQR PPC', 'METER']):
        return 'Transport'

    elif any(x in t for x in ['SHELL', 'ESSO', 'PETRO', 'PETRO-CANADA', 'GAS', 'GOLDEN ESSO',
                               'RIVERBEND COOP']):
        return 'Fuel'

    elif any(x in t for x in ['TEMU', 'AMAZON', 'AMZN', 'EBAY', 'COMEWEL', 'SHEIN']):
        return 'Online Shopping'

    elif any(x in t for x in ['APPLE.COM/BILL', 'NETFLIX', 'SPOTIFY', 'PRIME MEMBER', 'YOUTUBE',
                               'ADOBE', 'CANVA', 'ELEVENLABS', 'ANTHROPIC', 'BLENDERKIT',
                               'PREPRESET', 'STARAPPS', 'LIVESTREAMING', 'UBER* ONE',
                               'DOORDASHDASHPASS', 'HP *INSTANT INK']):
        return 'Subscriptions & Software'

    elif any(x in t for x in ['SUPERCELL', 'APPCHARGE', 'FS *SUPERCELL']):
        return 'Gaming'

    elif any(x in t for x in ['U OF R', 'UOFR', 'UNIVERSITY OF REGINA', 'UNIV OF REGINA',
                               'CACONNECT', 'MACMILLAN', 'COURSERA', 'UDEMY',
                               'CANADASAFETYTRAINING', 'MYCREDSMESCERTIF']):
        return 'University & Education'

    elif any(x in t for x in ['SHOPPERS DRUG MART', 'REXALL', 'FYIDOCTORS',
                               'ACCESS TO THERAPY', 'NEURONCA']):
        return 'Healthcare'

    elif any(x in t for x in ['DOLLARAMA', 'GIANT TIGER', 'CANADIAN TIRE', 'STAPLES',
                               'WINNERS', 'HOMESENSE', 'BEST BUY', 'OLD NAVY', 'SEPHORA',
                               'BATH & BODY', 'AMERICAN EAGLE', 'HOME DEPOT', 'CORNWALL CENTRE',
                               'YOYOSO', 'TOMMY GUN', 'CHATTERS', '7-ELEVEN', '7 ELEVEN',
                               'HM CA', 'BIANCA AMORS', 'GOLDEN SKYBRIDGE', 'RAZ*', 'SP TWS',
                               'GOLDEN TOUCH BARBER', 'GOLDEN-TOUCHH']):
        return 'Retail & Shopping'

    elif any(x in t for x in ['CINEPLEX', 'GALAXY CINEMAS', 'LANDMARK', 'REALITY ENTERTAINMENT',
                               'JOLLY ROGER', 'SOBEYS LIQUOR', 'SHWD @ ROCHDALE LIQUOR']):
        return 'Entertainment'

    elif any(x in t for x in ['SGI', 'SASK JUSTICE', 'RECORD CHECKS', 'CSRA',
                               'KHALSA ACCOUNTAX', 'CHARGEPOINT']):
        return 'Government & Services'

    elif any(x in t for x in ['FACEBK', 'FACEBOOK']):
        return 'Ads & Marketing'

    elif any(x in t for x in ['SHOPIFY', 'PAYPAL', 'REMITLY', 'AIRALO', 'BYTESIM',
                               'AUTODS', 'RESUME-NOW', 'NAYAX', '1832_YYZ']):
        return 'Online Services'

    elif any(x in t for x in ['HODELPA', 'DUTY FREE', 'UBER RIDES-W']):
        return 'Travel'

    elif any(x in t for x in ['CASH INTEREST', 'CASH ADV', 'MISC CHARGE']):
        return 'Bank Fees'

    elif any(x in t for x in ['REAL CDN SUPERSTORE', 'SHERWOOD @ ALBERT']):
        return 'Groceries'

    elif any(x in t for x in ['VENDING', 'SH VENDING', 'LM REGINA', 'RWCO', 'FGP', 'STORE REGINA']):
        return 'Miscellaneous'

    else:
        return 'Other'

df['Category'] = df['Transaction Details'].apply(categorize)

df = pd.get_dummies(df, columns=['Category'], dtype=int)
# ── Remove Occasional, expenses: University Fee, Tickets etc. ────────────────
occasional_mask = (
    df['Transaction Details'].str.contains('UNIVERSITY OF REGINA|U OF R|UOFR|UNIV OF REGINA', case=False, na=False, regex=True)
    | df['Transaction Details'].str.contains('SASK JUSTICE', case=False, na=False)
    | (df['Transaction Details'].str.contains('SGI-MY SGI', case=False, na=False) & (df['Funds Out'] <= 50))
    | df['Transaction Details'].str.contains('IMPARK', case=False, na=False, regex=True)
    | df['Transaction Details'].str.contains('CSRA|RECORD CHECKS', case=False, na=False, regex=True)
    | df['Transaction Details'].str.contains('Amazon.ca',case=False, na=False, regex=True) & (df['Funds Out'] >= 625)
    | df['Transaction Details'].str.contains('SAMOSA',case=False, na=False, regex=True) & (df['Funds Out'] > 100)
    | df['Transaction Details'].str.contains('FYIDOCTORS',case=False, na=False, regex=True)
    | df['Transaction Details'].str.contains('COMEWEL',case=False, na=False, regex=True)
    | df['Transaction Details'].str.contains('BESTBUY',case=False, na=False, regex=True) & (df['Funds Out'] > 500)
    | df['Transaction Details'].str.contains('TEMU',case=False, na=False, regex=True)
    | df['Transaction Details'].str.contains('TAMARIND',case=False, na=False, regex=True) & (df['Funds Out']  > 80)
)

df = df[~occasional_mask].reset_index(drop=True)
# ── Save ──────────────────────────────────────────────────────────────────────
df.to_csv('SIMPLII_clean.csv', index=False)
top_5_rows = df.nlargest(10, 'Funds Out')

print(top_5_rows['Funds Out'])
print(f"Saved {len(df)} rows to SIMPLII_clean.csv")