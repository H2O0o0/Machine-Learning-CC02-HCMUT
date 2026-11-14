import pandas as pd

df = pd.read_csv("split.csv")

df['original_filename'] = df['filename'].str.replace('_augmented', '')

train_originals = set(df[df['split'] == 'train']['original_filename'])
val_originals = set(df[df['split'] == 'val']['original_filename'])
test_originals = set(df[df['split'] == 'test']['original_filename'])

leak_train_val = train_originals.intersection(val_originals)
leak_train_test = train_originals.intersection(test_originals)
leak_val_test = val_originals.intersection(test_originals)

print("--- DATA LEAKAGE CHECK ---")
print(f"Leak train - val: {len(leak_train_val)}")
print(f"Leak train - test: {len(leak_train_test)}")
print(f"Leak val - test: {len(leak_val_test)}")

if len(leak_train_val) == 0 and len(leak_train_test) == 0 and len(leak_val_test) == 0:
    print("=> No leak\n")
else:
    print("=> WARNING: DATA LEAKED\n")

df_orig = df[~df['filename'].str.contains('_augmented')]
orig_dist = pd.crosstab(df_orig['class'], df_orig['split'], margins=True)
print("--- ORIGINAL DISTRIBUTION AFTER SPLIT ---")
print(orig_dist)

total_dist = pd.crosstab(df['class'], df['split'], margins=True)
print("\n--- DISTRIBUTION (ORIGINAL + AUGMENT) ---")
print(total_dist)

total_dist.to_csv("distribution_after_split.csv")
print("\n=> Saved at: 'distribution_after_split.csv'")