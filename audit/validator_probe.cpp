#include "gemm_validation.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <vector>

int main() {
    using namespace cuda_lab;
    const GemmShape s{4096,4096,4096};
    // Exactly A*B=1 everywhere: 4096*(1/64)*(1/64)=1.
    std::vector<float> a(s.a_elements(),1.0f/64),b(s.b_elements(),1.0f/64);
    const auto sampled=make_reference(a,b,s,false);
    std::vector<float> correct(s.c_elements(),1),corrupted=correct;
    std::size_t index=0;
    while (std::find(sampled.indices.begin(),sampled.indices.end(),index)!=sampled.indices.end()) ++index;
    corrupted[index]+=0.1f;
    const auto cpu=compare_reference(corrupted,sampled,s);
    const auto gpu=compare_gpu_outputs(corrupted,correct,s);
    std::cout<<"Known wrong entry "<<index<<": expected 1, got "<<corrupted[index]<<'\n'
             <<"Old sampled CPU check: "<<describe(cpu)<<'\n'
             <<"Old full GPU check: "<<describe(gpu)<<'\n';
    corrupted[index]=std::numeric_limits<float>::quiet_NaN();
    std::cout<<"NaN rejected: "<<!compare_reference(corrupted,sampled,s).passed<<'\n';
    corrupted[index]=std::numeric_limits<float>::infinity();
    std::cout<<"Inf rejected: "<<!compare_gpu_outputs(corrupted,correct,s).passed<<'\n';
    std::cout<<"A no-op timed launch after a correct precheck would retain a matching finite output: "
             <<compare_gpu_outputs(correct,correct,s).passed<<'\n';
    return 0;
}
