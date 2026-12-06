from pymongo import MongoClient
import pandas as pd
import time
import config

def load_to_mongo(file_path, collection_name, id_column_name):
    
    client = MongoClient(config.MONGO_URI) 
    db = client[config.db_name]
    collection = db[collection_name]
    collection.drop()
    
    print(f"Caricamento di {file_path} in corso...")
    
    chunksize = 100000 
    start_time = time.time()
    
    for chunk in pd.read_csv(file_path, chunksize=chunksize):
        chunk.columns = chunk.columns.str.lower()
        target_id = id_column_name.lower()
        if target_id in chunk.columns:
            chunk = chunk.rename(columns={target_id: '_id'})
        if 'tx_datetime' in chunk.columns:
            chunk['tx_datetime'] = pd.to_datetime(chunk['tx_datetime'])
        records = chunk.to_dict('records')
        collection.insert_many(records)
    end_time = time.time()
    print(f"Completato in {end_time - start_time:.2f} secondi.\n")


load_to_mongo(f"{config.file_path}/{config.users_file}", "customers", "customer_id")
load_to_mongo(f"{config.file_path}/{config.terminals_file}", "terminals", "terminal_id")
load_to_mongo(f"{config.file_path}/{config.transactions_file}", "transactions", "transaction_id")