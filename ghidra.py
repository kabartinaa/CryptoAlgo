import sys
import os

try:
    # This will succeed ONLY if Ghidra is running the script
    if currentProgram:
        print("✅ SUCCESS: Script is running inside the Ghidra environment.")
        # Proceed with feature extraction logic (e.g., calling ghidra.program.flatapi...)
    else:
        # This branch is usually unreachable if Ghidra successfully launches the script, 
        # but it serves as a safety check.
        print("⚠️ WARNING: Ghidra environment initialized, but 'currentProgram' is not set.")
except NameError:
    # This will succeed ONLY if standard Python is running the script
    print("❌ FAILURE: Script is NOT running inside Ghidra (NameError: 'currentProgram' is undefined).")
    # You could raise an error or exit here if this script should never run standalone.
    sys.exit(1)