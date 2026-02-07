import json

dataset = []
with open("tcl_crypto_dataset_3000.jsonl", "r") as f:
    for line in f:
        dataset.append(json.loads(line))

print(len(dataset))   # should be 3000
print(type(dataset))
print(dataset[0].keys())

#<class 'list'>
#dict_keys(['algorithm_name', 'standard', 'graph', 'opcode_sequence_numeric', 'raw_opcode_tokens', 'function_list', 'xgboost_features', 'standard_signature'])

print(dataset[0]["algorithm_name"])   

print("\nstandard examples:\n")  
print(dataset[0]["standard"])     
print("\nraw_opcode_tokens examples:\n")
print(dataset[0]["raw_opcode_tokens"])  
print("\ngraph examples:\n")   
print(dataset[0]["graph"])  
print("\nopcode_sequence_numeric examples:\n")   
print(dataset[0]["opcode_sequence_numeric"])  
print("\nfunction_list examples:\n")
print(dataset[0]["function_list"])  
print("\nxgboost_features examples:\n")  
print(dataset[0]["xgboost_features"])  
print("\nstandard_signature examples:\n")   
print(dataset[0]["standard_signature"])     

print(list(dataset[0]["graph"].keys()))



#training
# gnn -> graph


