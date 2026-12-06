from pymongo import MongoClient
from datetime import datetime
import pprint
import time
import config

client = MongoClient(config.MONGO_URI)
db = client[config.db_name]


query_times = {}

# ---------
# QUERY 3.a
# ---------
def query_3a_shared_terminals():
    pipeline = [
        {"$lookup": {
            "from": "customers",
            "let": {
                "m_id": "$_id", 
                "m_terms": "$visited_terminal_ids", 
                "m_count": "$total_tx_count"
            },
            "pipeline": [
                {"$match": {"$expr": {"$and": [
                    {"$gt": ["$_id", "$$m_id"]}, 
                    {"$lte": [{"$abs": {"$subtract": ["$$m_count", "$total_tx_count"]}}, 2]}
                ]}}},
                {"$project": {
                    "customer_id": "$_id",
                    "total_tx_count": 1,
                    "shared_terminals": {"$setIntersection": ["$visited_terminal_ids", "$$m_terms"]}
                }},
                {"$match": {"$expr": {"$gte": [{"$size": { "$ifNull": ["$shared_terminals", []] }}, 4]}}}
            ],
            "as": "matches"
        }},
        {"$unwind": "$matches"},
        {"$project": {
            "_id": 0,
            "Customer_M": "$_id",
            "Customer_N": "$matches.customer_id",
            "Shared_Terminals_Count": {"$size": "$matches.shared_terminals"},
            "TX_Count_M": "$total_tx_count",
            "TX_Count_N": "$matches.total_tx_count"
        }}
    ]
    
    results = list(db.customers.aggregate(pipeline))
    print("\n--- RISULTATI QUERY 3.a (Terminali Comuni) ---")
    pprint.pprint(results[:5]) # Mostriamo solo i primi 5 per brevità
    return len(results)

# ---------
# QUERY 3.b
# ---------
def query_3b_potential_outliers(year, month):
    start_date = datetime(year, month, 1)
    end_date = datetime(year, month + 1, 1) if month < 12 else datetime(year + 1, 1, 1)

    pipeline = [
        {"$match": {
            "is_outlier": True,
            "tx_datetime": {"$gte": start_date, "$lt": end_date}
        }},
        {"$project": {
            "_id": 1,
            "customer_id": 1,
            "terminal_id": 1,
            "tx_amount": 1,
            "tx_datetime": 1
        }},
        {"$limit": 20}
    ]

    results = list(db.transactions.aggregate(pipeline))
    print(f"\n--- RISULTATI QUERY 3.b (Outliers {month}/{year}) ---")
    for tx in results[:5]:
        print(f"ID: {tx['_id']} | Amt: {tx['tx_amount']} | Date: {tx['tx_datetime']}")
    return len(results)

# ---------
# QUERY 3.c
# ---------
def query_3c_network_k3(start_customer_id):
    pipeline = [
        {"$match": {"_id": start_customer_id}},
        {"$graphLookup": {
            "from": "customers",
            "startWith": "$visited_terminal_ids",
            "connectFromField": "visited_terminal_ids",
            "connectToField": "visited_terminal_ids",
            "as": "network_chain",
            "maxDepth": 2,
            "depthField": "hops"
        }},
        {"$project": {
            "start_user": "$_id",
            "network_size": {"$size": "$network_chain"},
            "connected_users": "$network_chain._id"
        }}
    ]
    
    result = list(db.customers.aggregate(pipeline))
    print(f"\n--- RISULTATI QUERY 3.c (Network CC3 per {start_customer_id}) ---")
    pprint.pprint(result)
    return len(result)

# ------------
# QUERY 3.d.ii
# ------------
def query_3d_frequent_collaborators(customer_id):
    result = db.customers.find_one({"_id": customer_id}, {"collaborator_ids": 1})
    print(f"\n--- RISULTATI QUERY 3.d.ii (Collaboratori di {customer_id}) ---")
    if result and "collaborator_ids" in result:
        print(f"Collaboratori trovati: {len(result['collaborator_ids'])}")
    else:
        print("Nessun collaboratore trovato.")
    return 1

# ---------
# QUERY 3.e
# ---------
def query_3e_weekly_report():
    pipeline = [
        {"$project": {
            "dayOfWeek": {"$dayOfWeek": "$tx_datetime"},
            "is_outlier_val": {"$cond": [{"$eq": ["$is_outlier", True]}, 1, 0]}
        }},
        {"$group": {
            "_id": "$dayOfWeek",
            "total_transactions": {"$sum": 1},
            "outliers_count": {"$sum": "$is_outlier_val"}
        }},
        {"$project": {
            "Giorno_Settimana": "$_id",
            "Totale_Transazioni": "$total_transactions",
            "Proporzione_Outliers": {
                "$cond": [
                    {"$gt": ["$total_transactions", 0]},
                    {"$divide": ["$outliers_count", "$total_transactions"]},
                    0
                ]
            }
        }},
        {"$sort": {"Giorno_Settimana": 1}}
    ]
    
    report = list(db.transactions.aggregate(pipeline))
    print("\n--- RISULTATI QUERY 3.e (Report Giornaliero) ---")
    giorni = ["N/A", "Dom", "Lun", "Mar", "Mer", "Gio", "Ven", "Sab"]
    for r in report:
        nome_giorno = giorni[r['Giorno_Settimana']]
        print(f"{nome_giorno:<10} | TX: {r['Totale_Transazioni']:<8} | Outlier: {r['Proporzione_Outliers']:.4f}")
    return len(report)



if __name__ == "__main__":
    tasks = [
        ("Query 3.a", lambda: query_3a_shared_terminals()),
        ("Query 3.b", lambda: query_3b_potential_outliers(2022, 12)),
        ("Query 3.c", lambda: query_3c_network_k3(8)),
        ("Query 3.d.ii", lambda: query_3d_frequent_collaborators(8)),
        ("Query 3.e", lambda: query_3e_weekly_report())
    ]

    print("Inizio esecuzione query operative...")
    
    for name, func in tasks:
        start_time = time.perf_counter()
        func()
        end_time = time.perf_counter()
        query_times[name] = end_time - start_time

    print("\n" + "="*50)
    print(f"{'QUERY':<35} | {'TEMPO (secondi)':<12}")
    print("-" * 50)
    for q_name, duration in query_times.items():
        print(f"{q_name:<35} | {duration:>12.4f} s")
    print("="*50)