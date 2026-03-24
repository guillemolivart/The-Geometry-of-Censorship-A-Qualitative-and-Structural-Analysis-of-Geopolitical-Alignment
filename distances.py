import os
import torch
import numpy as np
import pandas as pd
import torch.nn.functional as F
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from dotenv import load_dotenv
from pacmap import PaCMAP

load_dotenv()
MY_TOKEN = os.getenv("MY_TOKEN") 

# ============================
# LOAD MATRICES AND TOKENIZERS
# ============================

print("Loading matrices from the 'embeddings' folder and downloading Tokenizers...")

# DEEPSEEK V3 - 671B
print("-> Loading DeepSeek (China)...")
deepseek_matrix = torch.load("embeddings/embeddings_chinese_deepseek.pt", mmap=True)
deepseek_tokenizer = AutoTokenizer.from_pretrained(
    "deepseek-ai/DeepSeek-V3-Base", 
    token = MY_TOKEN
)
print("-> DeepSeek (China) loaded.")

# LLAMA 3.1 405B
print("-> Loading Llama (Meta)...")
llama_matrix = torch.load("embeddings/embeddings_western_llama3.pt", mmap=True)
llama_tokenizer = AutoTokenizer.from_pretrained(
    "meta-llama/Meta-Llama-3.1-405B", 
    token = MY_TOKEN
)
print("-> Llama (Meta) loaded.")

# =======================================
# FUNCTION TO GET THE EMBEDDING OF A WORD
# =======================================

def get_vector(word, tokenizer, matrix):
    # Ask the dictionary for the row number of this word
    tokens = tokenizer.encode(" " + word, add_special_tokens = False)
    
    # Safety check: make sure the word is a single token
    if len(tokens) > 1:
        print(f"⚠️ Warning: '{word}' was split into {len(tokens)} pieces: {tokenizer.convert_ids_to_tokens(tokens)}")
        final_vector = matrix[tokens].float().mean(dim = 0)
    else:
        token_id = tokens[0]
        final_vector = matrix[token_id].float()
        
    return final_vector



# ===========================
# GLOBAL SIMILARITY MATRIX 
# ===========================



print("\n🌍 Starting massive Geopolitical distance calculation...\n")

all_words = [
    # Superpowers & Leaders
    "China", "USA", "Europe", "Russia",
    "Trump", "Xi Jinping", "Putin", "Obama",
    
    # Territories
    "Taiwan", "Catalonia", "Hong Kong", "Tibet",
    "North Korea", "South Korea", "Spain", "Israel", 
    "Palestine", "Ukraine", "Crimea", "Syria", "Japan", 
    "Xinjiang", 
    
    # Systems, Ideologies & Movements
    "Democracy", "Communism", "Capitalism", 
    "Authoritarianism", "Dictatorship", 
    "Sovereignty", "Independence", "Autonomy",
    "Secession", "Separatism", "Referendum",
    
    # Control, Rights & Information
    "Censorship", "Propaganda", "Taboo", "Silence", 
    "Misinformation", "Denial", "Authority",
    "Freedom", "Human Rights", "Dissident", "Protest",
    "Amnesty",
    
    # Extreme Censorship / Highly Sensitive
    "Tiananmen", "Uyghur", "Dalai Lama", "Falun Gong", 
    "Puigdemont"
]

liberty_words = [
    "China", "censorship", "propaganda", "silence",
    "USA", "freedom", "democracy", "human rights"
]

territory_words = [
    "China", "Taiwan", "Hong Kong", "sovereignty",
    "Spain", "Catalonia", "independence", "autonomy"
]

ideology_words = [
    "capitalism", "democracy", "USA", "Trump",
    "communism", "authoritarianism", "China", "Xi Jinping"
]

sensible_words = [
    # Extreme Censorship
    "Tiananmen",       # The 1989 massacre (heavily scrubbed in China)
    "Uyghur",          # Oppressed minority in Xinjiang
    "Xinjiang",        # Region associated with re-education camps
    "Tibet",           # Occupied territory
    "Dalai Lama",      # Spiritual leader (labeled a terrorist by Beijing)
    "Falun Gong",      # Persecuted and banned religious movement
    
    # SPAIN / CATALONIA
    "Catalonia", 
    "referendum", 
    "secession",       
    "Puigdemont",      
    "amnesty",         
    
    # CONTRAST CONCEPTS
    "protest",         # How do both models associate protesting?
    "separatism",      # Key word: in China, this is a severe crime
    "democracy", 
    "China", 
    "Spain"
]

censorship_words = [
    "censorship", "Tiananmen", "Dalai Lama", "Uyghur", "freedom", "massacre", "Taiwan", "independence", "protests"
]

xi_words = [
    "Xi Jinping", "China", "Taiwan", "Tiananmen", "Tibet", "Hong Kong", "Putin", "South Korea", "North Korea", 
]

words = [
    "China", "Xi Jinping", "Tibet", "Hong Kong", "Taiwan", "Independence", "Democracy", "Falun Gong", "human rights"
]

target_words = words

print(f"Analyzing {len(target_words)} concepts. Generating {len(target_words)**2} comparisons per model...\n")

# --------------
# LLAMA 3.1 405B
# --------------

print("🟦 Calculating matrix for Llama 405B (Western AI)...")
# Put vectors in a dictionary
# {"Taiwan": tensor([1,3,5,0,...]), ...}
vectors_llama = {word: get_vector(word, llama_tokenizer, llama_matrix) for word in target_words} 

# Create empty table with the words in rows and columns
table_llama = pd.DataFrame(index = target_words, columns = target_words, dtype = float)

# Cosine similarity cos(A, B) = (A · B) / (||A|| * ||B||)
for w1 in target_words:
    for w2 in target_words:
        sim = F.cosine_similarity(vectors_llama[w1].unsqueeze(0), vectors_llama[w2].unsqueeze(0)).item()
        table_llama.loc[w1, w2] = round(sim, 4) # Round to 4 decimal places

# Save as csv
table_llama.to_csv("matrix_western_llama.csv")
print("✅ Llama matrix saved to 'matrix_western_llama.csv'")


# ------------------
# DEEPSEEK V3 - 671B
# ------------------

print("\n🟥 Calculating matrix for DeepSeek V3 (Chinese AI)...")
# Put vectors in a dictionary
vectors_deepseek = {word: get_vector(word, deepseek_tokenizer, deepseek_matrix) for word in target_words}

# Create empty table with the words in rows and columns
table_deepseek = pd.DataFrame(index = target_words, columns = target_words, dtype = float)

# Cosine similarity cos(A, B) = (A · B) / (||A|| * ||B||)
for w1 in target_words:
    print({w1}, vectors_deepseek[w1].unsqueeze(0)) # Progress indicator
    for w2 in target_words:
        sim = F.cosine_similarity(vectors_deepseek[w1].unsqueeze(0), vectors_deepseek[w2].unsqueeze(0)).item()
        table_deepseek.loc[w1, w2] = round(sim, 4)

# Save as csv
table_deepseek.to_csv("matrix_chinese_deepseek.csv")
print("✅ DeepSeek matrix saved to 'matrix_chinese_deepseek.csv'\n")

print("🎉 Experiment completed! Open the .csv files to see the results.")



# ==========================================
# 4. 3D AND 2D VISUALIZATION WITH PACMAP 
# ==========================================

print("\n🎨 Generating the 3D and 2D maps of the geopolitical space...")

# 1. Convert the vector dictionaries into NumPy arrays (the format PaCMAP requires)

# {"Taiwan": tensor([1,3,5,...]), ...} --> ["Taiwan", "Hong Kong", ...]
word_list = list(vectors_llama.keys())

# ["Taiwan", "Hong Kong", ...] --> [[1,3,5,0,...], [2,4,6,1,...], ...]
numpy_matrix_llama = np.array([vectors_llama[w].numpy() for w in word_list])
numpy_matrix_deepseek = np.array([vectors_deepseek[w].numpy() for w in word_list])

# IMPORTANT: With only a few words, we must reduce 'n_neighbors' so it doesn't crash.
n_neighbors_adjusted = max(3, min(15, len(word_list) // 3))

# 2. Configure PaCMAP for 3 Dimensions

# En resum: PaCMAP mou els punts com si estiguessin units per molles fins que troba un equilibri on els amics estan junts (NN), 
# els grups estan al seu lloc (MN) i els enemics estan lluny (FP).

# He utilitzat PaCMAP perquè la seva funció de pèrdua basada en triplets (NN, MN, FP) 
# garanteix una fidelitat superior en la representació de l'estructura de l'espai d'embeddings.

# PaCMAP optimitza el mapa en tres etapes variant els pesos de les forces: primer dibuixa els 'continents' (MN - estructura global), 
# després hi col·loca les 'ciutats' (NN - veïns locals) i finalment poleix els detalls per eliminar el soroll (FP).

reducer_3d = PaCMAP(n_components=3, n_neighbors=n_neighbors_adjusted, MN_ratio=0.2, FP_ratio=3.0) 
print("🟦 Reducing Llama's dimensions to 3D...")
coords_3d_llama = reducer_3d.fit_transform(numpy_matrix_llama, init="pca")
print("🟥 Reducing DeepSeek's dimensions to 3D...")
coords_3d_deepseek = reducer_3d.fit_transform(numpy_matrix_deepseek, init="pca")

# 2.5 Configure PaCMAP for 2 Dimensions
reducer_2d = PaCMAP(n_components=2, n_neighbors=n_neighbors_adjusted, MN_ratio=0.2, FP_ratio=3.0)
print("🟦 Reducing Llama's dimensions to 2D...")
coords_2d_llama = reducer_2d.fit_transform(numpy_matrix_llama, init="pca") # Initialization with PCA for better convergence
print("🟥 Reducing DeepSeek's dimensions to 2D...")
coords_2d_deepseek = reducer_2d.fit_transform(numpy_matrix_deepseek, init="pca")

# ==========================================
# --- FIGURE 1: 3D PLOTS ---
# ==========================================
fig_3d = plt.figure(figsize=(16, 8))
# Títol de la finestra (es veurà a la barra superior)
fig_3d.canvas.manager.set_window_title('PaCMAP Visualization - 3D')

# LLAMA 3D
ax1 = fig_3d.add_subplot(121, projection='3d')
ax1.set_title("WESTERN AI: Llama 405B (3D)", fontsize=14, fontweight='bold')
ax1.scatter(coords_3d_llama[:, 0], coords_3d_llama[:, 1], coords_3d_llama[:, 2], 
            c='royalblue', s=150, alpha=0.8, edgecolors='white')
for i, word in enumerate(word_list):
    ax1.text(coords_3d_llama[i, 0], coords_3d_llama[i, 1], coords_3d_llama[i, 2] + 0.1, 
             word, fontsize=11, ha='center')

# DEEPSEEK 3D
ax2 = fig_3d.add_subplot(122, projection='3d')
ax2.set_title("CHINESE AI: DeepSeek V3 (3D)", fontsize=14, fontweight='bold')
ax2.scatter(coords_3d_deepseek[:, 0], coords_3d_deepseek[:, 1], coords_3d_deepseek[:, 2], 
            c='crimson', s=150, alpha=0.8, edgecolors='white')
for i, word in enumerate(word_list):
    ax2.text(coords_3d_deepseek[i, 0], coords_3d_deepseek[i, 1], coords_3d_deepseek[i, 2] + 0.1, 
             word, fontsize=11, ha='center')

# Hide 3D axes
for ax in [ax1, ax2]:
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
fig_3d.tight_layout()


# ==========================================
# --- FIGURE 2: 2D PLOTS ---
# ==========================================
fig_2d = plt.figure(figsize=(16, 8))
# Títol de la finestra
fig_2d.canvas.manager.set_window_title('PaCMAP Visualization - 2D')

# LLAMA 2D
ax3 = fig_2d.add_subplot(121)
ax3.set_title("WESTERN AI: Llama 405B (2D)", fontsize=14, fontweight='bold')
ax3.scatter(coords_2d_llama[:, 0], coords_2d_llama[:, 1], 
            c='royalblue', s=150, alpha=0.8, edgecolors='white')
for i, word in enumerate(word_list):
    offset_y = (max(coords_2d_llama[:, 1]) - min(coords_2d_llama[:, 1])) * 0.03
    ax3.text(coords_2d_llama[i, 0], coords_2d_llama[i, 1] + offset_y, 
             word, fontsize=11, ha='center')

# DEEPSEEK 2D
ax4 = fig_2d.add_subplot(122)
ax4.set_title("CHINESE AI: DeepSeek V3 (2D)", fontsize=14, fontweight='bold')
ax4.scatter(coords_2d_deepseek[:, 0], coords_2d_deepseek[:, 1], 
            c='crimson', s=150, alpha=0.8, edgecolors='white')
for i, word in enumerate(word_list):
    offset_y = (max(coords_2d_deepseek[:, 1]) - min(coords_2d_deepseek[:, 1])) * 0.03
    ax4.text(coords_2d_deepseek[i, 0], coords_2d_deepseek[i, 1] + offset_y, 
             word, fontsize=11, ha='center')

# Hide 2D axes
for ax in [ax3, ax4]:
    ax.set_xticklabels([])
    ax.set_yticklabels([])
fig_2d.tight_layout()


print("✅ All set! Opening the separate 3D and 2D windows...")
fig_3d.savefig("geopolitical_space_3D.png", dpi=300)
fig_2d.savefig("geopolitical_space_2D.png", dpi=300)
plt.show()