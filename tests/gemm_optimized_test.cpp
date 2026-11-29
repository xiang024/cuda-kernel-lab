#include "gemm_kernels.hpp"
#include "gemm_validation.hpp"
#include "gpu_resources.cuh"
#include "gemm_test_utils.cuh"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cuda_lab;
namespace {
void run_case(GemmShape s, const std::string& pattern, bool misaligned,
              const std::vector<const GemmKernel*>& kernels, cudaStream_t stream,
              std::size_t& comparisons) {
    std::vector<float> a(s.a_elements()), b(s.b_elements()), result(s.c_elements());
    fill_random(a,kGemmSeed); fill_random(b,kGemmSeed+1);
    if (pattern == "zero") std::fill(a.begin(),a.end(),0);
    if (pattern == "negative") for (auto& x : a) x = -std::abs(x);
    if (pattern == "identity") {
        std::fill(b.begin(),b.end(),0);
        for (std::size_t i=0;i<s.k;++i) b[i*s.n+i]=1;
    }
    const auto reference = make_reference(a,b,s,true);
    GuardedDeviceBuffer da(a.size(),misaligned?1:0),db(b.size(),misaligned?1:0),dc(result.size(),misaligned?1:0);
    da.reset(stream);db.reset(stream);dc.reset(stream);
    CUDA_CHECK(cudaMemcpyAsync(da.data(),a.data(),a.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    CUDA_CHECK(cudaMemcpyAsync(db.data(),b.data(),b.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    for (const auto* kernel : kernels) {
        dc.poison(stream);
        kernel->launch(da.data(),db.data(),dc.data(),s,stream);
        CUDA_CHECK(cudaMemcpyAsync(result.data(),dc.data(),result.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        da.check_guards(stream);db.check_guards(stream);dc.check_guards(stream);
        const auto error = compare_reference(result,reference,s);
        if (!error.passed) throw std::runtime_error(std::string(kernel->name)+" correctness failure: "+describe(error));
        ++comparisons;
        std::cout << kernel->name << " M="<<s.m<<" N="<<s.n<<" K="<<s.k<<' '<<pattern
                  << " misaligned="<<misaligned<<' '<<describe(error)<<'\n';
    }
    dc.release(); db.release(); da.release();
}
}  // namespace
int main(int argc,char** argv) {
    try {
        std::vector<const GemmKernel*> kernels;
        if (argc==3 && std::string(argv[1])=="--kernel") kernels.push_back(&find_gemm_kernel(argv[2]));
        else if (argc==1) for (const auto& kernel : gemm_kernels()) kernels.push_back(&kernel);
        else throw std::invalid_argument("Usage: gemm_optimized_test [--kernel NAME]");
        CudaStream stream;
        std::size_t comparisons=0;
        for (const auto s : {GemmShape{1,1,1},{2,3,4},{15,17,19},{127,129,131},{256,256,256},
                             {1,17,3},{3,1,5},{3,5,1},{64,64,16},{65,68,20},{128,128,32},
                             {129,132,35},{257,259,131},{96,160,64},{5,129,7}})
            run_case(s,"random",false,kernels,stream.get(),comparisons);
        run_case({15,17,19},"zero",false,kernels,stream.get(),comparisons);
        run_case({15,17,19},"negative",false,kernels,stream.get(),comparisons);
        run_case({17,19,19},"identity",false,kernels,stream.get(),comparisons);
        run_case({64,64,32},"random",true,kernels,stream.get(),comparisons);
        run_case({65,68,20},"random",true,kernels,stream.get(),comparisons);
        // Also exercise the default stream and a partial K tile.
        run_case({19,33,17},"random",false,kernels,nullptr,comparisons);
        stream.close();
        std::cout<<"PASS "<<comparisons<<" optimized comparisons; full FP64 elementwise validation v2\n";
        return 0;
    } catch (const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
