"""Merchant catalog used to synthesize descriptors.

Each entry: (canonical_name, category, descriptor_stems, region).
Stems are the "core" strings a merchant tends to put in the card-network
merchant-name field. The generator adds the realistic noise around them.

Same-brand / different-category pairs are deliberate (Uber vs Uber Eats,
Amazon vs AWS, Google Ads vs Google Workspace, Emirates vs Emirates Palace):
these are the cases where naive string matching fails.
"""

from __future__ import annotations

from dataclasses import dataclass

CATEGORIES: list[str] = [
    "groceries",
    "restaurants",
    "coffee",
    "food_delivery",
    "ride_hailing",
    "transport",
    "airlines",
    "lodging",
    "travel_booking",
    "fuel",
    "ecommerce",
    "retail",
    "software_saas",
    "cloud_infra",
    "advertising",
    "streaming_media",
    "telecom",
    "utilities",
    "office_supplies",
    "pharmacy_health",
    "government",
    "other",
]


@dataclass(frozen=True)
class Merchant:
    name: str
    category: str
    stems: tuple[str, ...]
    region: str  # AE, US, UK or GL (global)


_RAW: list[tuple[str, str, list[str], str]] = [
    # groceries
    ("Carrefour", "groceries", ["CARREFOUR", "CARREFOUR HYPERMARKET", "MAF CARREFOUR"], "AE"),
    ("Lulu Hypermarket", "groceries", ["LULU HYPERMARKET", "LULU HYPER", "LULU EXPRESS"], "AE"),
    ("Spinneys", "groceries", ["SPINNEYS", "SPINNEYS DUBAI LLC"], "AE"),
    ("Choithrams", "groceries", ["CHOITHRAMS", "T CHOITHRAM & SONS"], "AE"),
    ("Waitrose", "groceries", ["WAITROSE", "WAITROSE & PARTNERS"], "UK"),
    ("Tesco", "groceries", ["TESCO STORES", "TESCO EXPRESS", "TESCO"], "UK"),
    ("Whole Foods Market", "groceries", ["WHOLEFDS", "WHOLE FOODS MKT", "WFM"], "US"),
    ("Trader Joe's", "groceries", ["TRADER JOE S", "TRADER JOES"], "US"),
    ("Kroger", "groceries", ["KROGER", "KROGER #"], "US"),
    # restaurants
    ("McDonald's", "restaurants", ["MCDONALD'S", "MCDONALDS", "MC DONALDS"], "GL"),
    ("Shake Shack", "restaurants", ["SHAKE SHACK", "SHAKESHACK"], "GL"),
    ("Five Guys", "restaurants", ["FIVE GUYS", "5GUYS"], "GL"),
    ("Nando's", "restaurants", ["NANDOS", "NANDO'S"], "GL"),
    ("Zuma", "restaurants", ["ZUMA DUBAI", "ZUMA RESTAURANT"], "AE"),
    ("Operation Falafel", "restaurants", ["OPERATION FALAFEL", "OP FALAFEL"], "AE"),
    ("Pret A Manger", "restaurants", ["PRET A MANGER", "PRET"], "UK"),
    ("Chipotle", "restaurants", ["CHIPOTLE", "CHIPOTLE ONLINE"], "US"),
    ("Sweetgreen", "restaurants", ["SWEETGREEN", "SWEETGREEN INC"], "US"),
    # coffee
    ("Starbucks", "coffee", ["STARBUCKS", "STARBUCKS STORE", "STARBUCKS CARD RELOAD"], "GL"),
    ("Tim Hortons", "coffee", ["TIM HORTONS", "TIMHORTONS"], "GL"),
    ("Costa Coffee", "coffee", ["COSTA COFFEE", "COSTA"], "GL"),
    ("%Arabica", "coffee", ["ARABICA", "% ARABICA"], "AE"),
    ("Common Grounds", "coffee", ["COMMON GROUNDS", "COMMON GROUNDS CAFE"], "AE"),
    ("Blue Bottle Coffee", "coffee", ["BLUE BOTTLE COFFEE", "BLUE BOTTLE"], "US"),
    ("Dunkin'", "coffee", ["DUNKIN", "DUNKIN #"], "US"),
    # food delivery
    ("Talabat", "food_delivery", ["TALABAT", "TALABAT.COM", "TALABAT MART"], "AE"),
    ("Deliveroo", "food_delivery", ["DELIVEROO", "DELIVEROO.AE", "DELIVEROO.CO.UK"], "GL"),
    ("Careem Food", "food_delivery", ["CAREEM FOOD", "CAREEM *FOOD"], "AE"),
    ("Noon Food", "food_delivery", ["NOON FOOD", "NOONFOOD"], "AE"),
    ("Uber Eats", "food_delivery", ["UBER EATS", "UBER *EATS", "UBEREATS"], "GL"),
    ("DoorDash", "food_delivery", ["DOORDASH", "DD DOORDASH"], "US"),
    ("Grubhub", "food_delivery", ["GRUBHUB", "GRUBHUB*"], "US"),
    # ride hailing
    ("Uber", "ride_hailing", ["UBER *TRIP", "UBER TRIP", "UBER BV", "UBER *RIDE"], "GL"),
    ("Careem", "ride_hailing", ["CAREEM", "CAREEM *RIDE", "CAREEM HALA"], "AE"),
    ("Lyft", "ride_hailing", ["LYFT *RIDE", "LYFT"], "US"),
    ("Bolt", "ride_hailing", ["BOLT.EU", "BOLT"], "GL"),
    ("Dubai Taxi", "ride_hailing", ["DUBAI TAXI", "DTC TAXI"], "AE"),
    # transport (transit, tolls, parking)
    ("Salik", "transport", ["SALIK", "SALIK RECHARGE"], "AE"),
    ("RTA Dubai", "transport", ["RTA", "RTA NOL", "ROADS & TRANSPORT AUTH"], "AE"),
    ("Transport for London", "transport", ["TFL TRAVEL CH", "TFL.GOV.UK/CP"], "UK"),
    ("MTA", "transport", ["MTA*NYCT PAYGO", "MTA MVM"], "US"),
    # airlines
    ("Emirates", "airlines", ["EMIRATES", "EMIRATES AIRLINE", "EK DXB"], "AE"),
    ("Etihad Airways", "airlines", ["ETIHAD AIRWAYS", "ETIHAD AIR"], "AE"),
    ("flydubai", "airlines", ["FLYDUBAI", "FLY DUBAI"], "AE"),
    ("Air Arabia", "airlines", ["AIR ARABIA", "AIRARABIA"], "AE"),
    ("Qatar Airways", "airlines", ["QATAR AIRWAYS", "QATAR AIR"], "GL"),
    ("British Airways", "airlines", ["BRITISH AIRWAYS", "BRIT AIRWAYS"], "UK"),
    ("Delta Air Lines", "airlines", ["DELTA AIR", "DELTA AIR LINES"], "US"),
    ("United Airlines", "airlines", ["UNITED AIRLINES", "UNITED"], "US"),
    ("IndiGo", "airlines", ["INDIGO", "INTERGLOBE AVIATION"], "GL"),
    # lodging
    ("Marriott", "lodging", ["MARRIOTT", "MARRIOTT HOTELS", "JW MARRIOTT"], "GL"),
    ("Hilton", "lodging", ["HILTON HOTELS", "HILTON"], "GL"),
    ("Airbnb", "lodging", ["AIRBNB", "AIRBNB * HM"], "GL"),
    ("Rove Hotels", "lodging", ["ROVE HOTELS", "ROVE DOWNTOWN"], "AE"),
    ("Emirates Palace", "lodging", ["EMIRATES PALACE", "EMIRATES PALACE MANDARIN"], "AE"),
    ("Atlantis The Palm", "lodging", ["ATLANTIS THE PALM", "ATLANTIS DUBAI"], "AE"),
    ("Premier Inn", "lodging", ["PREMIER INN", "PREMIER INN HOTELS"], "UK"),
    # travel booking
    ("Booking.com", "travel_booking", ["BOOKING.COM", "HOTEL AT BOOKING.COM"], "GL"),
    ("Expedia", "travel_booking", ["EXPEDIA", "EXPEDIA.COM"], "GL"),
    ("Trip.com", "travel_booking", ["TRIP.COM", "TRIPCOM"], "GL"),
    ("Musafir", "travel_booking", ["MUSAFIR.COM", "MUSAFIR"], "AE"),
    # fuel
    ("ADNOC Distribution", "fuel", ["ADNOC", "ADNOC DISTRIBUTION", "ADNOC STATION"], "AE"),
    ("ENOC", "fuel", ["ENOC", "ENOC SERVICE STATION", "EPPCO"], "AE"),
    ("Emarat", "fuel", ["EMARAT", "EMARAT PETROL"], "AE"),
    ("Shell", "fuel", ["SHELL OIL", "SHELL"], "GL"),
    ("BP", "fuel", ["BP", "BP OIL"], "UK"),
    ("Chevron", "fuel", ["CHEVRON", "CHEVRON #"], "US"),
    # ecommerce
    ("Amazon", "ecommerce", ["AMZN MKTP", "AMAZON.COM", "AMAZON MKTPL", "AMZN.COM/BILL", "AMAZON.AE"], "GL"),
    ("Noon", "ecommerce", ["NOON.COM", "NOON E COMMERCE", "NOON"], "AE"),
    ("eBay", "ecommerce", ["EBAY", "EBAY O*"], "GL"),
    ("AliExpress", "ecommerce", ["ALIEXPRESS", "ALIPAY ALIEXPRESS"], "GL"),
    ("Etsy", "ecommerce", ["ETSY.COM", "ETSY INC"], "GL"),
    # retail (physical / electronics / home)
    ("IKEA", "retail", ["IKEA", "IKEA DUBAI"], "GL"),
    ("Apple Store", "retail", ["APPLE STORE", "APPLE STORE R"], "GL"),
    ("Sharaf DG", "retail", ["SHARAF DG", "SHARAF DG LLC"], "AE"),
    ("Virgin Megastore", "retail", ["VIRGIN MEGASTORE", "VIRGIN MEGA"], "AE"),
    ("Jumbo Electronics", "retail", ["JUMBO ELECTRONICS", "JUMBO ELEC"], "AE"),
    ("Best Buy", "retail", ["BEST BUY", "BESTBUY"], "US"),
    # software / SaaS
    ("Slack", "software_saas", ["SLACK TECHNOLOGIES", "SLACK"], "GL"),
    ("Notion", "software_saas", ["NOTION LABS", "NOTION.SO"], "GL"),
    ("Atlassian", "software_saas", ["ATLASSIAN", "ATLASSIAN PTY"], "GL"),
    ("GitHub", "software_saas", ["GITHUB", "GITHUB INC"], "GL"),
    ("Figma", "software_saas", ["FIGMA", "FIGMA MONTHLY"], "GL"),
    ("Zoom", "software_saas", ["ZOOM.US", "ZOOM VIDEO COMM"], "GL"),
    ("Google Workspace", "software_saas", ["GOOGLE *GSUITE", "GOOGLE WORKSPACE", "GOOGLE *GOOGLE WORKSPACE"], "GL"),
    ("Microsoft 365", "software_saas", ["MSFT *OFFICE 365", "MICROSOFT 365", "MSFT*MICROSOFT 365"], "GL"),
    ("Adobe", "software_saas", ["ADOBE", "ADOBE *CREATIVE CLD", "ADOBE SYSTEMS"], "GL"),
    ("OpenAI", "software_saas", ["OPENAI", "OPENAI *CHATGPT SUBSCR"], "GL"),
    ("Canva", "software_saas", ["CANVA", "CANVA* PTY"], "GL"),
    ("HubSpot", "software_saas", ["HUBSPOT", "HUBSPOT INC"], "GL"),
    ("Salesforce", "software_saas", ["SALESFORCE.COM", "SFDC"], "GL"),
    ("Linear", "software_saas", ["LINEAR.APP", "LINEAR ORBIT"], "GL"),
    # cloud / infra
    ("Amazon Web Services", "cloud_infra", ["AWS", "AMAZON WEB SERVICES", "AWS EMEA"], "GL"),
    ("Google Cloud", "cloud_infra", ["GOOGLE *CLOUD", "GOOGLE CLOUD"], "GL"),
    ("Microsoft Azure", "cloud_infra", ["MSFT *AZURE", "MICROSOFT AZURE"], "GL"),
    ("DigitalOcean", "cloud_infra", ["DIGITALOCEAN.COM", "DIGITALOCEAN"], "GL"),
    ("Vercel", "cloud_infra", ["VERCEL INC", "VERCEL"], "GL"),
    ("Cloudflare", "cloud_infra", ["CLOUDFLARE", "CLOUDFLARE INC"], "GL"),
    ("Snowflake", "cloud_infra", ["SNOWFLAKE INC", "SNOWFLAKE COMPUTING"], "GL"),
    ("Heroku", "cloud_infra", ["HEROKU", "HEROKU*"], "GL"),
    # advertising
    ("Google Ads", "advertising", ["GOOGLE *ADS", "GOOGLE ADS"], "GL"),
    ("Meta Ads", "advertising", ["FACEBK *ADS", "FACEBK", "META ADS"], "GL"),
    ("LinkedIn Ads", "advertising", ["LINKEDIN ADS", "LNKD *ADS"], "GL"),
    ("TikTok Ads", "advertising", ["TIKTOK ADS", "TIKTOK FOR BUSINESS"], "GL"),
    ("X Ads", "advertising", ["TWITTER ADS", "X CORP ADS"], "GL"),
    # streaming / media
    ("Netflix", "streaming_media", ["NETFLIX.COM", "NETFLIX"], "GL"),
    ("Spotify", "streaming_media", ["SPOTIFY", "SPOTIFY AB", "SPOTIFY P"], "GL"),
    ("YouTube Premium", "streaming_media", ["GOOGLE *YOUTUBE PREMIUM", "YOUTUBE PREMIUM", "GOOGLE *YOUTUBEPREMIUM"], "GL"),
    ("Apple Services", "streaming_media", ["APPLE.COM/BILL", "APPLE.COM BILL", "ITUNES.COM/BILL"], "GL"),
    ("Amazon Prime", "streaming_media", ["AMAZON PRIME", "AMZN PRIME", "PRIME VIDEO"], "GL"),
    ("OSN+", "streaming_media", ["OSN+", "OSN PLUS"], "AE"),
    ("Shahid", "streaming_media", ["SHAHID", "SHAHID VIP"], "AE"),
    # telecom
    ("Etisalat", "telecom", ["ETISALAT", "EMIRATES TELECOMMUNICATIONS", "E& UAE"], "AE"),
    ("du", "telecom", ["DU", "EMIRATES INTEGRATED TELECOM", "DU PREPAID"], "AE"),
    ("Vodafone", "telecom", ["VODAFONE", "VODAFONE LTD"], "UK"),
    ("Verizon", "telecom", ["VERIZON WRLS", "VZWRLSS*APOCC VISE", "VERIZON"], "US"),
    ("AT&T", "telecom", ["AT&T", "ATT*BILL PAYMENT"], "US"),
    # utilities
    ("DEWA", "utilities", ["DEWA", "DUBAI ELECTRICITY & WATER", "DEWA SMART"], "AE"),
    ("ADDC", "utilities", ["ADDC", "ABU DHABI DISTRIBUTION CO"], "AE"),
    ("Empower", "utilities", ["EMPOWER", "EMIRATES CENTRAL COOLING"], "AE"),
    ("British Gas", "utilities", ["BRITISH GAS", "BRITISHGAS"], "UK"),
    ("Con Edison", "utilities", ["CON ED", "CONEDISON"], "US"),
    # office supplies
    ("Staples", "office_supplies", ["STAPLES", "STAPLES DIRECT"], "US"),
    ("Office Depot", "office_supplies", ["OFFICE DEPOT", "OFFICEDEPOT"], "US"),
    ("Viking Direct", "office_supplies", ["VIKING DIRECT", "VIKING"], "UK"),
    # pharmacy / health
    ("Aster Pharmacy", "pharmacy_health", ["ASTER PHARMACY", "ASTER PHARMACIES GROUP"], "AE"),
    ("Life Pharmacy", "pharmacy_health", ["LIFE PHARMACY", "LIFE PHARMACY LLC"], "AE"),
    ("Mediclinic", "pharmacy_health", ["MEDICLINIC", "MEDICLINIC MIDDLE EAST"], "AE"),
    ("Boots", "pharmacy_health", ["BOOTS", "BOOTS UK"], "UK"),
    ("CVS Pharmacy", "pharmacy_health", ["CVS/PHARMACY", "CVS PHARMACY"], "US"),
    ("Walgreens", "pharmacy_health", ["WALGREENS", "WALGREENS #"], "US"),
    # government / fees
    ("GDRFA Dubai", "government", ["GDRFA DUBAI", "GDRFA"], "AE"),
    ("ICP UAE", "government", ["ICP", "FEDERAL AUTH FOR IDENTITY"], "AE"),
    ("Dubai Municipality", "government", ["DUBAI MUNICIPALITY", "DM SERVICES"], "AE"),
    ("HMRC", "government", ["HMRC", "HMRC GOV.UK"], "UK"),
    ("DMV", "government", ["DMV", "CA DMV"], "US"),
]

CATALOG: list[Merchant] = [Merchant(n, c, tuple(s), r) for n, c, s, r in _RAW]

assert all(m.category in CATEGORIES for m in CATALOG), "unknown category in catalog"
assert len({m.name for m in CATALOG}) == len(CATALOG), "duplicate merchant name"
