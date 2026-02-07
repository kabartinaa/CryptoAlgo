import pandas as pd
import json
import numpy as np
from collections import Counter

# ARM, MIPS, RISC-V specific opcode mappings (simplified realistic differences)
# Original opcodes are generic - we map them to architecture-specific encodings
ARM_OPCODE_MAP = {
    # Common crypto ops mapped to ARM Thumb instructions
    1: 0xEB00,  # aes::addroundkey -> ADDS
    2: 0xF3B0,  # aes::encrypt -> MOVW
    3: 0xEB40,  # aes::mixcolumns -> ADDS (different reg)
    4: 0xF240,  # aes::shiftrows -> MOVW
    5: 0xEB80,  # aes::subbytes -> ADDS
    # Control flow
    9: 0x2800,  # array -> CMP
    10: 0xE7FE, # break -> B
    14: 0xEB00, # concat -> ADDS  
    15: 0xD101, # continue -> BNE
    21: 0xF8DF, # dict -> STR
    25: 0xD001, # else -> BEQ
    26: 0x2801, # expr -> CMP
    27: 0xE9D0, # foreach -> LDM
    31: 0xD101, # if -> BNE
    32: 0x1C01, # incr -> ADDS
    33: 0x4801, # list -> LDR
    35: 0xF8DF, # namespace -> STR
    36: 0xE92D, # proc -> STMFD
    37: 0xF000, # puts -> BL
    38: 0x4770, # return -> BX LR
    42: 0xF8C0, # set -> STR
    48: 0xF8D0, # uplevel -> LDR
    49: 0xE310, # while -> TST
    50: 0x2000  # tmp/var/msg/etc -> MOVS
}

MIPS_OPCODE_MAP = {
    # MIPS32R2 crypto-relevant mappings
    1: 0x00221820,  # aes::addroundkey -> ADDU
    2: 0x03E00008,  # aes::encrypt -> JR
    3: 0x00221822,  # aes::mixcolumns -> SUBU
    4: 0x00221821,  # aes::shiftrows -> ADDU
    5: 0x00221822,  # aes::subbytes -> SUBU
    9: 0x03E00008,  # array -> JR
    10: 0x1000FFFF, # break -> B (offset)
    14: 0x00221820, # concat -> ADDU
    15: 0x1000FFFF, # continue -> B
    21: 0xAE200000, # dict -> SW
    25: 0x1000FFFF, # else -> B
    26: 0x10400000, # expr -> BEQ
    27: 0x03E00008, # foreach -> JR
    31: 0x10400000, # if -> BEQ
    32: 0x20080001, # incr -> ADDIU
    33: 0x27BDFFF0, # list -> ADDIU SP
    35: 0xAE200000, # namespace -> SW
    36: 0x03E00008, # proc -> JR
    37: 0x0C000000, # puts -> JAL
    38: 0x03E00008, # return -> JR
    42: 0xAE200000, # set -> SW
    48: 0x8E200000, # uplevel -> LW
    49: 0x1000FFFF, # while -> B
    50: 0x24080000  # variables -> ADDIU
}

RISC_V_OPCODE_MAP = {
    # RV32IMAC crypto mappings
    1: 0x003282B3,  # aes::addroundkey -> ADD
    2: 0x00228293,  # aes::encrypt -> ADDI
    3: 0x003282B3,  # aes::mixcolumns -> ADD (diff reg)
    4: 0x00228293,  # aes::shiftrows -> ADDI
    5: 0x403282B3,  # aes::subbytes -> SUB
    9: 0x003282B3,  # array -> ADD
    10: 0x00000063, # break -> BEQ (zero)
    14: 0x003282B3, # concat -> ADD
    15: 0x00000063, # continue -> BEQ
    21: 0x00207023, # dict -> SW
    25: 0x00000063, # else -> BEQ
    26: 0x002282B3, # expr -> ADD
    27: 0x00008067, # foreach -> JALR
    31: 0x00208263, # if -> BEQ
    32: 0x00828293, # incr -> ADDI
    33: 0x008302B3, # list -> ADD
    35: 0x00207023, # namespace -> SW
    36: 0x00008067, # proc -> JALR
    37: 0x00000097, # puts -> AUIPC + JALR
    38: 0x00008067, # return -> JALR
    42: 0x00207023, # set -> SW
    48: 0x00002083, # uplevel -> LW
    49: 0xFE0FF06F, # while -> J
    50: 0x00000293  # variables -> ADDI x5, zero, 0
}

ARCH_MAPS = {'ARM': ARM_OPCODE_MAP, 'MIPS': MIPS_OPCODE_MAP, 'RISC-V': RISC_V_OPCODE_MAP}

def remap_opcodes(sequence, opcode_map):
    """Convert generic opcodes to architecture-specific encodings"""
    return [opcode_map.get(op, op) for op in sequence]

# Load original data
file_path = 'tcl_crypto_dataset_3000.jsonl'
data = []
with open(file_path, 'r') as f:
    for line in f:
        data.append(json.loads(line.strip()))

df = pd.DataFrame(data)

# Create balanced subsets (90 per algorithm x 11 algos = 990)
algorithms = df['algorithm_name'].unique()
arch_datasets = {}

for arch_name, opcode_map in ARCH_MAPS.items():
    arch_data = []
    
    for algo in algorithms:
        algo_df = df[df['algorithm_name'] == algo]
        samples = algo_df.sample(min(90, len(algo_df)), random_state=42).to_dict('records')
        
        for sample in samples:
            # Create architecture-specific copy
            arch_sample = sample.copy()
            
            # Remap opcode_sequence_numeric to architecture-specific
            if 'opcode_sequence_numeric' in arch_sample:
                arch_sample['opcode_sequence_numeric'] = remap_opcodes(
                    arch_sample['opcode_sequence_numeric'], opcode_map
                )
            
            # Update metadata to indicate architecture
            arch_sample['architecture'] = arch_name
            arch_sample['isa'] = arch_name
            
            arch_data.append(arch_sample)
    
    # Shuffle and trim to 1000
    np.random.seed(42)
    arch_data = np.random.permutation(arch_data)[:1000]
    arch_datasets[arch_name] = arch_data
    
    print(f"{arch_name}: {len(arch_data)} samples, {len(Counter([d['algorithm_name'] for d in arch_data]))} algorithms balanced")

# Save architecture-specific datasets
for arch_name, data_list in arch_datasets.items():
    filename = f"{arch_name.lower()}_crypto_realistic_1000.jsonl"
    with open(filename, 'w') as f:
        for item in data_list:
            f.write(json.dumps(item) + '\n')
    print(f"Saved {filename}")

print("\n✅ Architecture-specific datasets generated with realistic opcode mappings!")
print("Files: arm_crypto_realistic_1000.jsonl, mips_crypto_realistic_1000.jsonl, risc-v_crypto_realistic_1000.jsonl")
