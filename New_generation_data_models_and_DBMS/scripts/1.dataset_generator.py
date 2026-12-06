import numpy as np
import pandas as pd
import datetime
import random
import config

# --- 1. GENERAZIONE PROFILI CLIENTI ---
def generate_customer_profiles_table(n_customers, random_state=0):
    np.random.seed(random_state)
    customer_id_properties=[]
    for customer_id in range(n_customers):
        x_customer_id = np.random.uniform(0,100)
        y_customer_id = np.random.uniform(0,100)
        mean_amount = np.random.uniform(5,100)
        std_amount = mean_amount/2
        mean_nb_tx_per_day = np.random.uniform(0,4)
        customer_id_properties.append([customer_id, x_customer_id, y_customer_id, 
                                       mean_amount, std_amount, mean_nb_tx_per_day])
    customer_profiles_table = pd.DataFrame(customer_id_properties, 
                                           columns=['CUSTOMER_ID', 'x_customer_id', 'y_customer_id', 
                                                    'mean_amount', 'std_amount', 'mean_nb_tx_per_day'])
    return customer_profiles_table

# --- 2. GENERAZIONE PROFILI TERMINALI ---
def generate_terminal_profiles_table(n_terminals, random_state=0):
    np.random.seed(random_state)
    terminal_id_properties=[]
    for terminal_id in range(n_terminals):
        x_terminal_id = np.random.uniform(0,100)
        y_terminal_id = np.random.uniform(0,100)
        terminal_id_properties.append([terminal_id, x_terminal_id, y_terminal_id])
    terminal_profiles_table = pd.DataFrame(terminal_id_properties, 
                                           columns=['TERMINAL_ID', 'x_terminal_id', 'y_terminal_id'])
    return terminal_profiles_table

# --- 3. ASSOCIAZIONE ---
def get_list_terminals_within_radius(customer_profile, x_y_terminals, r):
    x_y_customer = customer_profile[['x_customer_id','y_customer_id']].values.astype(float)
    squared_diff_x_y = np.square(x_y_customer - x_y_terminals)
    dist_x_y = np.sqrt(np.sum(squared_diff_x_y, axis=1))
    available_terminals = list(np.where(dist_x_y < r)[0])
    return available_terminals

# --- 4. GENERAZIONE TRANSAZIONI ---
def generate_transactions_table(customer_profile, start_date, nb_days):
    customer_transactions = []
    random.seed(int(customer_profile.CUSTOMER_ID))
    np.random.seed(int(customer_profile.CUSTOMER_ID))
    
    if len(customer_profile.available_terminals) == 0:
        return pd.DataFrame(columns=['TX_TIME_SECONDS', 'TX_TIME_DAYS', 'CUSTOMER_ID', 'TERMINAL_ID', 'TX_AMOUNT'])
        
    for day in range(nb_days):
        nb_tx = np.random.poisson(customer_profile.mean_nb_tx_per_day)
        if nb_tx > 0:
            for tx in range(nb_tx):
                time_tx = int(np.random.uniform(86400*day, 86400*(day+1)))
                amount = np.random.normal(customer_profile.mean_amount, customer_profile.std_amount)
                if amount < 0:
                    amount = np.random.uniform(0, customer_profile.mean_amount*2)
                
                terminal_id = random.choice(customer_profile.available_terminals)
                customer_transactions.append([time_tx, day, customer_profile.CUSTOMER_ID, 
                                              terminal_id, amount])
                                              
    customer_transactions = pd.DataFrame(customer_transactions, 
                                         columns=['TX_TIME_SECONDS', 'TX_TIME_DAYS', 'CUSTOMER_ID', 
                                                  'TERMINAL_ID', 'TX_AMOUNT'])
    return customer_transactions

# --- 5. SCENARI DI FRODE ---
def add_frauds(customer_profiles_table, terminal_profiles_table, transactions_df):
    transactions_df['TX_FRAUD'] = 0
    transactions_df['TX_FRAUD_SCENARIO'] = 0
    
    # Scenario 1
    transactions_df.loc[transactions_df.TX_AMOUNT > 220, 'TX_FRAUD'] = 1
    transactions_df.loc[transactions_df.TX_AMOUNT > 220, 'TX_FRAUD_SCENARIO'] = 1
    
    # Scenario 2
    for day in range(int(transactions_df.TX_TIME_DAYS.max())+1):
        compromised_terminals = terminal_profiles_table.TERMINAL_ID.sample(n=2, random_state=day)
        compromised_transactions = transactions_df[(transactions_df.TX_TIME_DAYS >= day) & 
                                                    (transactions_df.TX_TIME_DAYS < day+28) & 
                                                    (transactions_df.TERMINAL_ID.isin(compromised_terminals))]
        transactions_df.loc[compromised_transactions.index, 'TX_FRAUD'] = 1
        transactions_df.loc[compromised_transactions.index, 'TX_FRAUD_SCENARIO'] = 2
        
    # Scenario 3
    for day in range(int(transactions_df.TX_TIME_DAYS.max())+1):
        compromised_customers = customer_profiles_table.CUSTOMER_ID.sample(n=3, random_state=day).values
        compromised_transactions = transactions_df[(transactions_df.TX_TIME_DAYS >= day) & 
                                                    (transactions_df.TX_TIME_DAYS < day+14) & 
                                                    (transactions_df.CUSTOMER_ID.isin(compromised_customers))]
        nb_compromised_transactions = len(compromised_transactions)
        random.seed(day)
        if nb_compromised_transactions > 0:
            index_fauds = random.sample(list(compromised_transactions.index.values), k=int(nb_compromised_transactions/3))
            transactions_df.loc[index_fauds, 'TX_AMOUNT'] = transactions_df.loc[index_fauds, 'TX_AMOUNT'] * 5
            transactions_df.loc[index_fauds, 'TX_FRAUD'] = 1
            transactions_df.loc[index_fauds, 'TX_FRAUD_SCENARIO'] = 3
            
    return transactions_df




if __name__ == "__main__":
    print("Avvio generazione dataset")

    customer_profiles_table = generate_customer_profiles_table(
        config.N_CUSTOMERS,
        random_state=config.CUSTOMER_RANDOM_STATE
    )

    terminal_profiles_table = generate_terminal_profiles_table(
        config.N_TERMINALS,
        random_state=config.TERMINAL_RANDOM_STATE
    )

    x_y_terminals = terminal_profiles_table[['x_terminal_id','y_terminal_id']].values.astype(float)

    customer_profiles_table['available_terminals'] = customer_profiles_table.apply(
        lambda x: get_list_terminals_within_radius(
            x,
            x_y_terminals=x_y_terminals,
            r=config.RADIUS
        ),
        axis=1
    )

    all_transactions = []
    for i in range(len(customer_profiles_table)):
        tx = generate_transactions_table(
            customer_profiles_table.iloc[i],
            start_date=config.START_DATE,
            nb_days=config.NB_DAYS
        )
        if not tx.empty:
            all_transactions.append(tx)

    transactions_df = pd.concat(all_transactions)
    transactions_df = transactions_df.sort_values('TX_TIME_SECONDS')
    transactions_df.reset_index(drop=True, inplace=True)
    transactions_df.insert(0, 'TRANSACTION_ID', range(len(transactions_df)))

    start_date_dt = datetime.datetime.strptime(config.START_DATE, "%Y-%m-%d")

    transactions_df['TX_DATETIME'] = transactions_df.TX_TIME_SECONDS.apply(
        lambda x: start_date_dt + datetime.timedelta(seconds=x)
    )

    transactions_df = add_frauds(
        customer_profiles_table,
        terminal_profiles_table,
        transactions_df
    )

    transactions_df['TX_AMOUNT'] = transactions_df['TX_AMOUNT'].apply(lambda x: round(x, 2))
    customer_profiles_table_save = customer_profiles_table.drop(columns=['available_terminals']).round(2)
    terminal_profiles_table = terminal_profiles_table.round(2)

    customer_profiles_table_save.to_csv(config.UTENTI_FILE, index=False)
    terminal_profiles_table.to_csv(config.TERMINALI_FILE, index=False)
    transactions_df.to_csv(config.TRANSAZIONI_FILE, index=False)

    print(f"Fine generazione dataset. Totale transazioni generate: {len(transactions_df)}")