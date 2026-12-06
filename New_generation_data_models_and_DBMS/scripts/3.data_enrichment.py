import time
from collections import defaultdict
from pymongo import MongoClient, UpdateOne, UpdateMany
from tqdm import tqdm
import config

client = MongoClient(config.MONGO_URI)
db = client[config.db_name]
perf_report = {}


def track_time(task_name, func, *args, **kwargs):
    print(f"\n>>> Esecuzione: {task_name}...")
    start = time.perf_counter()
    result = func(*args, **kwargs)
    end = time.perf_counter()
    duration = end - start
    perf_report[task_name] = duration
    print(f"--- Completato in {duration:.4f}s ---")
    return result


# --- 1. INDICI ---

def create_indexes():
    db.transactions.create_index("customer_id")
    db.transactions.create_index("terminal_id")
    db.transactions.create_index("tx_datetime")
    db.transactions.create_index([("terminal_id", 1), ("is_outlier", 1)])
    db.transactions.create_index([("customer_id", 1), ("terminal_id", 1)])
    db.customers.create_index("visited_terminal_ids")


# --- 2. ARRICCHIMENTO ---
def phase_3d_enrichment():
    print("Aggiornamento campi casuali (single update_many)...")
    db.transactions.update_many({}, [
        {"$set": {
            "payment_method": {
                "$arrayElemAt": [
                    ["credit card", "mobile payment", "paypal"],
                    {"$floor": {"$multiply": [{"$rand": {}}, 3]}}
                ]
            },
            "is_promotional": {"$lt": [{"$rand": {}}, 0.5]},
            "satisfaction_rating": {
                "$add": [1, {"$floor": {"$multiply": [{"$rand": {}}, 5]}}]
            }
        }}
    ])
    print("Campi casuali aggiornati.")

    print("Calcolo Mediane e Outlier...")
    pipeline = [
        {"$group": {
            "_id": "$terminal_id",
            "median": {
                "$percentile": {"input": "$tx_amount", "p": [0.5], "method": "approximate"}
            }
        }}
    ]

    terminal_updates = []
    transaction_updates = []
    BATCH_SIZE = 1000

    for doc in tqdm(db.transactions.aggregate(pipeline, allowDiskUse=True),
        desc="Processing Terminals"):
        t_id    = doc["_id"]
        median    = doc["median"][0]
        threshold = median * 1.3

        terminal_updates.append(
            UpdateOne(
                {"_id": t_id},
                {"$set": {"prev_quarter_median": median}}
            )
        )
        transaction_updates.append(
            UpdateMany(
                {"terminal_id": t_id},
                [{"$set": {"is_outlier": {"$gt": ["$tx_amount", threshold]}}}]
            )
        )

        if len(terminal_updates) >= BATCH_SIZE:
            db.terminals.bulk_write(terminal_updates, ordered=False)
            terminal_updates = []
        if len(transaction_updates) >= BATCH_SIZE:
            db.transactions.bulk_write(transaction_updates, ordered=False)
            transaction_updates = []

    if terminal_updates:
        db.terminals.bulk_write(terminal_updates, ordered=False)
    if transaction_updates:
        db.transactions.bulk_write(transaction_updates, ordered=False)


def phase_customer_enrichment():
    print("Arricchimento Customer...")
    pipeline = [
        {"$group": {
            "_id": "$customer_id",
            "total_tx":  {"$sum": 1},
            "avg_rating": {"$avg": "$satisfaction_rating"},
            "terminals":  {"$addToSet": "$terminal_id"}
        }}
    ]

    updates    = []
    BATCH_SIZE = 1000

    for doc in tqdm(db.transactions.aggregate(pipeline, allowDiskUse=True),
                    desc="Processing Customers"):
        updates.append(
            UpdateOne(
                {"_id": doc["_id"]},
                {"$set": {
                    "total_tx_count":          doc["total_tx"],
                    "avg_satisfaction_rating": round(doc["avg_rating"] or 0, 2),
                    "visited_terminal_ids":    doc["terminals"]
                }}
            )
        )
        if len(updates) >= BATCH_SIZE:
            db.customers.bulk_write(updates, ordered=False)
            updates = []
    if updates:
        db.customers.bulk_write(updates, ordered=False)


def phase_connect_collaborators():
    print("Aggregazione coppie qualificate (cnt >= 5)...")
    pipeline = [
        {"$group": {
            "_id": {"cid": "$customer_id", "tid": "$terminal_id"},
            "cnt": {"$sum": 1}
        }},
        {"$match": {"cnt": {"$gte": 5}}}
    ]

    terminal_to_customers: dict[str, set] = defaultdict(set)
    customer_terminals:    dict[str, set] = defaultdict(set)

    for p in tqdm(db.transactions.aggregate(pipeline, allowDiskUse=True),
                  desc="Loading qualified pairs"):
        cid = p["_id"]["cid"]
        tid = p["_id"]["tid"]
        terminal_to_customers[tid].add(cid)
        customer_terminals[cid].add(tid)

    ratings: dict = {
        c["_id"]: c.get("avg_satisfaction_rating", 0)
        for c in db.customers.find({}, {"avg_satisfaction_rating": 1})
    }

    print("Linking collaboratori...")
    updates    = []
    BATCH_SIZE = 1000

    for cid, terminals in tqdm(customer_terminals.items(),
                                desc="Connecting Collaborators"):
        collabs = set()
        r_m = ratings.get(cid, 0)

        for tid in terminals:
            for other_cid in terminal_to_customers[tid]:
                if other_cid == cid:
                    continue
                if abs(r_m - ratings.get(other_cid, 0)) <= 0.5:
                    collabs.add(other_cid)

        updates.append(
            UpdateOne({"_id": cid}, {"$set": {"collaborator_ids": list(collabs)}})
        )
        if len(updates) >= BATCH_SIZE:
            db.customers.bulk_write(updates, ordered=False)
            updates = []

    if updates:
        db.customers.bulk_write(updates, ordered=False)




if __name__ == "__main__":
    print("=== INIZIO PROCESSO DI ANALISI PERFORMANCE ===")

    track_time("Creazione Indici",                        create_indexes)
    track_time("Arricchimento Transazioni e Outlier",     phase_3d_enrichment)
    track_time("Arricchimento Profili Customer",          phase_customer_enrichment)
    track_time("Connessione Collaboratori",               phase_connect_collaborators)

    print("\n" + "=" * 45)
    print("         REPORT PERFORMANCE FINALE")
    print("=" * 45)
    for task, duration in perf_report.items():
        print(f"{task:<45} : {duration:>10.4f}s")
    print("=" * 45)
