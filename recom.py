import pandas as pd
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Ganti dengan jalur file dataset produk Anda
df = pd.read_csv('data.csv')

# Mengisi nilai kosong dengan 0 atau nilai rata-rata
df.fillna({
    'Critic_Score': 0,
    'User_Score': 0,
    'Sales': 0,
    'Brand': '',
    'Category': '',
    'Rating': ''
}, inplace=True)

# Konversi kolom 'User _Score' dari string ke float
df['User_Score'] = pd.to_numeric(df['User_Score'], errors='coerce').fillna(0)
df['User_Score'] = df['User_Score'] * 10  # Karena User_Score asli pada skala 0-10, bukan 0-1

# Mengisi nilai kosong pada 'Critic_Score' dan 'User _Score' dengan nilai rata-rata
df['Critic_Score'] = df['Critic_Score'].replace(0, df['Critic_Score'].mean())
df['User_Score'] = df['User_Score'].replace(0, df['User_Score'].mean())

# Definisikan variabel input dan output
category = ctrl.Antecedent(np.arange(0, 2, 1), 'category')
recommendation = ctrl.Consequent(np.arange(0, 11, 1), 'recommendation')

# Definisikan fungsi keanggotaan fuzzy untuk Kategori (binary untuk kesederhanaan)
category['match'] = fuzz.trimf(category.universe, [1, 1, 1])
category['not_match'] = fuzz.trimf(category.universe, [0, 0, 0])

# Definisikan fungsi keanggotaan fuzzy untuk Recommendation
recommendation['low'] = fuzz.trimf(recommendation.universe, [0, 0, 5])
recommendation['medium'] = fuzz.trimf(recommendation.universe, [0, 5, 10])
recommendation['high'] = fuzz.trimf(recommendation.universe, [5, 10, 10])

# Aturan fuzzy
rule1 = ctrl.Rule(category['match'], recommendation['high'])
rule2 = ctrl.Rule(category['not_match'], recommendation['low'])

# Membuat sistem kontrol
recommendation_ctrl = ctrl.ControlSystem([rule1, rule2])
recommendation_sim = ctrl.ControlSystemSimulation(recommendation_ctrl)

def get_category_match(product_category, input_category):
    if isinstance(product_category, str) and isinstance(input_category, str):
        return 1 if product_category.lower() == input_category.lower() else 0
    return 0

def get_recommendation(category_match_val):
    recommendation_sim.input['category'] = category_match_val
    
    try:
        recommendation_sim.compute()
        return recommendation_sim.output['recommendation']
    except:
        return 0  # Nilai default jika ada kesalahan

def recommend_products_by_category(input_category, threshold=5):
    df['Category_Match'] = df['Category'].apply(lambda x: get_category_match(x, input_category))
    
    df['Recommendation'] = df.apply(lambda row: get_recommendation(row['Category_Match']), axis=1)
    
    recommendations = df[df['Recommendation'] >= threshold]
    return recommendations[['Nama', 'Critic_Score', 'User_Score', 'Sales', 'Brand', 'Category', 'Rating', 'Recommendation']]


def get_user_input():
    input_category = input("Masukkan kategori produk yang diinginkan: ")
    return input_category

def main():
    while True:
        input_category = get_user_input()
        recommended_products = recommend_products_by_category(input_category)
        print("Produk yang direkomendasikan berdasarkan kategori yang diinginkan:")
        print(recommended_products)

     # Menanyakan apakah pengguna ingin melanjutkan atau keluar
        continue_choice = input("Apakah Anda ingin mencari produk lain? (ya/tidak): ").lower()
        if continue_choice != 'ya':
            print("Terima kasih telah menggunakan sistem rekomendasi.")
            break  # Menghent
        
if __name__ == "__main__":
    main()