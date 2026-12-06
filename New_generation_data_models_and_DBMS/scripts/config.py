MONGO_URI = "mongodb://localhost:27017/"
db_name = "fraud_detection"

# 1.dataset_generator.py

# Parametri di configurazione per la generazione del dataset
N_CUSTOMERS = 1000
N_TERMINALS = 200
NB_DAYS = 2400
START_DATE = "2018-04-01"
RADIUS = 5

#nomi dei file generati
UTENTI_FILE = "utenti.csv"
TERMINALI_FILE = "terminali.csv"
TRANSAZIONI_FILE = "transazioni.csv"

# Random seed per riproducibilità
CUSTOMER_RANDOM_STATE = 0
TERMINAL_RANDOM_STATE = 1



#2.mongo_loader.py

# Locazione dei file CSV da caricare in MongoDB
file_path = ""
users_file = "utenti.csv"
terminals_file = "terminali.csv"
transactions_file = "transazioni.csv"

