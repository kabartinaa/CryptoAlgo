# ghidra_extractor.py (Executed by Ghidra)

#@category Analysis

import json
import sys

from ghidra.program.flatapi import FlatProgramAPI
from ghidra.util.task import ConsoleTaskMonitor
from ghidra.program.model.block import BasicBlockModel
from ghidra.program.model.symbol import RefType

# Get the paths passed from the command line (via -scriptParam)
# sys.argv[0] is the script name; sys.argv[1] is the input file path; sys.argv[2] is the output JSON path
if len(sys.argv) < 3:
    print("Error: Missing file path or output path argument.")
    sys.exit(1)

input_file_path = sys.argv[1]
output_json_path = sys.argv[2]


def extract_features():
    """Extracts ML features from the current Ghidra program."""

    # 1. Initialize data structures
    extracted_data = {
        "graph": {"nodes": [], "edges": []},
        "opcode_sequence_numeric": [],
        "basic_features": {
            "num_basic_blocks": 0,
            "num_edges": 0,
            "crypto_calls": 0,
            "data_flow_complexity": 0.0,
            "branch_density": 0.0,
            "loop_count": 0,
            "unique_opcodes": 0,
        },
        "function_list": [],
        "protocol_hint": "None",
    }

    # Prepare helpers
    flatAPI = FlatProgramAPI(currentProgram)
    listing = currentProgram.getListing()
    monitor = ConsoleTaskMonitor()
    bb_model = BasicBlockModel(currentProgram)

    # Opcode mapping: stable numeric IDs per mnemonic
    opcode_to_id = {}
    next_opcode_id = 1

    # --- Feature Collection ---
    basic_block_count = 0
    edge_count = 0
    total_instructions = 0
    unique_opcodes_set = set()
    crypto_call_count = 0

    # Iterate through all functions in the program
    fm = currentProgram.getFunctionManager()
    funcs = fm.getFunctions(True)  # True: forward order

    for function in funcs:
        body = function.getBody()
        if body is None or body.isEmpty():
            continue

        # Build CFG nodes for each basic block within the function
        block_to_index = {}
        current_node_index = len(extracted_data["graph"]["nodes"])

        block_iter = bb_model.getCodeBlocksContaining(body, monitor)
        while block_iter.hasNext() and not monitor.isCancelled():
            block = block_iter.next()
            block_addr_set = block.getAddresses(True)

            # Collect opcodes for this block
            block_instructions = []
            inst_iter = listing.getInstructions(block_addr_set, True)
            while inst_iter.hasNext() and not monitor.isCancelled():
                inst = inst_iter.next()
                mnemonic = inst.getMnemonicString()

                # Stable opcode ID assignment
                if mnemonic not in opcode_to_id:
                    opcode_to_id[mnemonic] = next_opcode_id
                    next_opcode_id += 1
                opcode_id = opcode_to_id[mnemonic]

                block_instructions.append(opcode_id)
                extracted_data["opcode_sequence_numeric"].append(opcode_id)
                unique_opcodes_set.add(opcode_id)
                total_instructions += 1

            # Store node data
            node_data = {
                "basic_block": [str(block.getMinAddress())],
                "functions_used": [function.getName()] if function.getName() != "entry" else [],
                "opcode_ids": block_instructions,
            }
            extracted_data["graph"]["nodes"].append(node_data)

            block_to_index[str(block.getMinAddress())] = current_node_index
            current_node_index += 1
            basic_block_count += 1

        # Build CFG edges by following block destinations
        block_iter = bb_model.getCodeBlocksContaining(body, monitor)
        while block_iter.hasNext() and not monitor.isCancelled():
            block = block_iter.next()
            src_key = str(block.getMinAddress())
            src_index = block_to_index.get(src_key)
            if src_index is None:
                continue

            dest_iter = bb_model.getDestinations(block, monitor)
            while dest_iter.hasNext() and not monitor.isCancelled():
                ref = dest_iter.next()
                dest_block = ref.getDestinationBlock()
                if dest_block is None:
                    continue
                dest_key = str(dest_block.getMinAddress())
                dest_index = block_to_index.get(dest_key)
                if dest_index is None:
                    continue
                extracted_data["graph"]["edges"].append([src_index, dest_index])
                edge_count += 1

        # Simple crypto call detection: scan calls within the function
        # Count if any called function name contains common crypto keywords
        crypto_keywords = ("AES", "SHA", "RSA", "ECB", "CBC")
        has_crypto_call = False

        inst_iter = listing.getInstructions(body, True)
        while inst_iter.hasNext() and not monitor.isCancelled():
            inst = inst_iter.next()
            flow = inst.getFlowType()
            if flow is not None and flow.isCall():
                # Follow references from this instruction and try to resolve function names
                refs = inst.getReferencesFrom()
                if refs:
                    for r in refs:
                        if r.getReferenceType() == RefType.UNCONDITIONAL_CALL or r.getReferenceType().isCall():
                            dest = r.getToAddress()
                            callee = fm.getFunctionAt(dest)
                            if callee:
                                name = callee.getName()
                                if any(k in name for k in crypto_keywords):
                                    has_crypto_call = True
                                    extracted_data["function_list"].append(name)
                                    # Count each distinct function once
        if has_crypto_call:
            crypto_call_count += 1

    # 3. XGBoost/OC-SVM Structural Features
    branch_density = (float(edge_count) / float(max(1, basic_block_count)))

    extracted_data["basic_features"] = {
        "num_basic_blocks": basic_block_count,
        "num_edges": edge_count,
        "crypto_calls": crypto_call_count,
        # NOTE: Calculating these precisely requires advanced analysis (data flow, loop detection).
        "data_flow_complexity": 5.0,  # Placeholder
        "branch_density": branch_density,
        "loop_count": 0,  # Placeholder
        "unique_opcodes": len(unique_opcodes_set),
    }

    return extracted_data


# --- Execution ---
try:
    analysis_data = extract_features()

    # Write the results to the output JSON file
    with open(output_json_path, 'w') as f:
        json.dump(analysis_data, f, indent=4)

    print("Successfully extracted features to: {}".format(output_json_path))

except Exception as e:
    print("Ghidra extraction failed: {}".format(e))

sys.exit(0)
