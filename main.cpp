#include <iostream>
#include <string>
#include <fstream>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <unordered_map>

using json = nlohmann::json;

void loadWeights(){
    std::ifstream safetensors_file("model.safetensors", std::ios_base::binary);
    uint32_t header_size;
    safetensors_file.read((char*) &header_size, 8);
    
    // DEBUG - print header length
    std::cout << header_size << std::endl;

    std::string header_raw(header_size, '\0');
    safetensors_file.read(header_raw.data(), header_size);

    // DEBUG - print header
    // std::cout << header_raw << std::endl;

    json header = json::parse(header_raw);
    std::cout << header.dump(4);

    uint64_t max_offset;
    std::unordered_map<std::string, uint64_t> offsets;
    for(const auto &[key, value] : header.items()){
        if(key == "__metadata__"){
            continue;
        }

        uint64_t offset_end = value["data_offsets"].at(1).get<uint64_t>();

        if(offset_end > max_offset){
            max_offset = offset_end;
        }

        offsets[key] = value["data_offsets"].at(0).get<uint64_t>();
    }

    void* modelWeights;
    cudaMalloc(&modelWeights, max_offset);

    std::vector<char> modelWeightsCpu;
    modelWeightsCpu.resize(max_offset);

    safetensors_file.read(modelWeightsCpu.data(), max_offset);
    cudaMemcpy(modelWeights, modelWeightsCpu.data(), max_offset, cudaMemcpyHostToDevice);
    safetensors_file.close();
}

int main(){
    loadWeights();
}