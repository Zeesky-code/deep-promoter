import numpy as np
import pandas as pd
import random
import os

OUTPUT_DIR = 'data'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Biological Motifs
# TATA Box: TATAAA (binds TBP, crucial for transcription initiation)
# CAAT Box: GGCCAATCT (often -75bp upstream)
# GC Box: GGGCGG (binds SP1)

MOTIFS = {
    'TATA': 'TATAAA',
    'CAAT': 'GGCCAATCT',
    'GC': 'GGGCGG'
}

def generate_random_dna(length=100):
    return ''.join(random.choices('ACGT', k=length))

def insert_motif(sequence, motif, position=None):
    if position is None:
        position = random.randint(0, len(sequence) - len(motif))
    return sequence[:position] + motif + sequence[position+len(motif):]

def generate_promoter(length=200):
    seq = generate_random_dna(length)
    
    # Promoters usually have a TATA box around -30 (so ~170 in a 200bp seq)
    # And maybe a CAAT box around -75 (~125)
    
    # 80% chance of TATA box
    if random.random() < 0.8:
        seq = insert_motif(seq, MOTIFS['TATA'], position=170 + random.randint(-5, 5))
    
    # 50% chance of CAAT box
    if random.random() < 0.5:
        seq = insert_motif(seq, MOTIFS['CAAT'], position=125 + random.randint(-10, 10))
        
    return seq

def generate_non_promoter(length=200):
    seq = generate_random_dna(length)
    # Occasionally insert random motifs to make it harder (false positives)
    if random.random() < 0.1:
         seq = insert_motif(seq, MOTIFS['TATA']) # TATA box in random wrong place
    return seq

def main():
    print("Generating synthetic genomic data...")
    
    num_samples = 5000
    data = []
    
    for _ in range(num_samples // 2):
        # Positive Class (Promoter)
        seq = generate_promoter()
        data.append({'sequence': seq, 'label': 1})
        
        # Negative Class (Random Genomic)
        seq = generate_non_promoter()
        data.append({'sequence': seq, 'label': 0})
    
    df = pd.DataFrame(data)
    df = df.sample(frac=1).reset_index(drop=True) # Shuffle
    
    # Save statistics
    print(f"Generated {len(df)} sequences.")
    print(f"Promoters: {df['label'].sum()}")
    print("Sample Promoter (with motifs):")
    print(df[df['label'] == 1].iloc[0]['sequence'])
    
    df.to_csv(os.path.join(OUTPUT_DIR, 'dna_sequences.csv'), index=False)
    print(f"Data saved to {OUTPUT_DIR}/dna_sequences.csv")

if __name__ == "__main__":
    main()
