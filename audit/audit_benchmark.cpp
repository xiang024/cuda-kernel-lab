#include "gemm_kernels.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(cudaError_t status,const char* call) {
    if(status!=cudaSuccess) throw std::runtime_error(std::string(call)+": "+cudaGetErrorString(status));
}
void check(cublasStatus_t status,const char* call) {
    if(status!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(call)+": "+cublasGetStatusString(status));
}
#define AUDIT(call) check((call),#call)

struct Stream {
    cudaStream_t value{};
    Stream(){AUDIT(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking));}
    ~Stream(){if(value) {const auto s=cudaStreamDestroy(value);if(s!=cudaSuccess)std::fprintf(stderr,"stream cleanup: %s\n",cudaGetErrorString(s));}}
    void close(){AUDIT(cudaStreamDestroy(value));value=nullptr;}
};
struct Event {
    cudaEvent_t value{};
    Event(){AUDIT(cudaEventCreate(&value));}
    ~Event(){if(value){const auto s=cudaEventDestroy(value);if(s!=cudaSuccess)std::fprintf(stderr,"event cleanup: %s\n",cudaGetErrorString(s));}}
    void close(){AUDIT(cudaEventDestroy(value));value=nullptr;}
};
struct Buffer {
    static constexpr std::size_t Guard=64;
    float* allocation=nullptr;
    std::size_t count;
    explicit Buffer(std::size_t n):count(n){
        if(!n || n>std::numeric_limits<std::size_t>::max()/sizeof(float)-2*Guard)throw std::invalid_argument("Buffer size overflow");
        AUDIT(cudaMalloc(reinterpret_cast<void**>(&allocation),(n+2*Guard)*sizeof(float)));
    }
    ~Buffer(){if(allocation){const auto s=cudaFree(allocation);if(s!=cudaSuccess)std::fprintf(stderr,"buffer cleanup: %s\n",cudaGetErrorString(s));}}
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    float* data() const{return allocation+Guard;}
    void poison(cudaStream_t stream){AUDIT(cudaMemsetAsync(allocation,0xff,(count+2*Guard)*sizeof(float),stream));}
    void close(){AUDIT(cudaFree(allocation));allocation=nullptr;}
};

struct Shape {
    int m,n,k;
    std::size_t a_count()const{return std::size_t(m)*k;}
    std::size_t b_count()const{return std::size_t(k)*n;}
    std::size_t c_count()const{return std::size_t(m)*n;}
    cuda_lab::GemmShape original()const{return {std::size_t(m),std::size_t(n),std::size_t(k)};}
};

enum Kind {Naive,Bank,Pedantic,Strict,Default,Tf32};
const std::array<const char*,6> Names{{"naive","bank128_k32","cublas_pedantic","cublas_fp32_no_tf32","cublas_default","cublas_tf32"}};
const std::array<const char*,6> Precision{{"FP32_FMA","FP32_FMA","COMPUTE_32F_PEDANTIC","COMPUTE_32F_no_FAST","SGEMM_default_math","COMPUTE_32F_FAST_TF32"}};

class Library {
    cublasHandle_t handle_{};
public:
    Kind kind;
    int math_mode=0,version=0;
    Library(Kind which,cudaStream_t stream):kind(which){
        AUDIT(cublasCreate(&handle_));
        try {
            AUDIT(cublasSetStream(handle_,stream));
            AUDIT(cublasSetPointerMode(handle_,CUBLAS_POINTER_MODE_HOST));
            if(kind==Pedantic)AUDIT(cublasSetMathMode(handle_,CUBLAS_PEDANTIC_MATH));
            if(kind==Strict)AUDIT(cublasSetMathMode(handle_,CUBLAS_DEFAULT_MATH));
            if(kind==Tf32)AUDIT(cublasSetMathMode(handle_,CUBLAS_TF32_TENSOR_OP_MATH));
            cublasMath_t mode{};
            AUDIT(cublasGetMathMode(handle_,&mode));math_mode=static_cast<int>(mode);
            AUDIT(cublasGetVersion(handle_,&version));
            cudaStream_t observed{};AUDIT(cublasGetStream(handle_,&observed));
            if(observed!=stream)throw std::runtime_error("cuBLAS stream mismatch");
        }catch(...){const auto s=cublasDestroy(handle_);if(s!=CUBLAS_STATUS_SUCCESS)std::fprintf(stderr,"handle cleanup: %s\n",cublasGetStatusString(s));handle_=nullptr;throw;}
    }
    ~Library(){if(handle_){const auto s=cublasDestroy(handle_);if(s!=CUBLAS_STATUS_SUCCESS)std::fprintf(stderr,"handle cleanup: %s\n",cublasGetStatusString(s));}}
    cublasStatus_t launch(const float* a,const float* b,float* c,Shape s){
        const float one=1,zero=0;
        // Same row-major operation, independently mapped to column-major B^T*A^T.
        if(kind==Default)return cublasSgemm(handle_,CUBLAS_OP_N,CUBLAS_OP_N,s.n,s.m,s.k,
                                           &one,b,s.n,a,s.k,&zero,c,s.n);
        const auto compute=kind==Pedantic?CUBLAS_COMPUTE_32F_PEDANTIC:
                           kind==Tf32?CUBLAS_COMPUTE_32F_FAST_TF32:CUBLAS_COMPUTE_32F;
        return cublasGemmEx(handle_,CUBLAS_OP_N,CUBLAS_OP_N,s.n,s.m,s.k,&one,
                            b,CUDA_R_32F,s.n,a,CUDA_R_32F,s.k,&zero,c,CUDA_R_32F,s.n,
                            compute,CUBLAS_GEMM_DEFAULT);
    }
    void close(){AUDIT(cublasDestroy(handle_));handle_=nullptr;}
};

void fill(std::vector<float>& a,std::uint32_t seed){
    // Independent conversion, fresh seed per session, with no std distribution adapter.
    std::mt19937 rng(seed);
    for(auto& x:a)x=static_cast<float>(static_cast<int>(rng()%2000001)-1000000)/1000000.0f;
}
std::uint64_t fingerprint(const std::vector<float>& a){
    std::uint64_t hash=14695981039346656037ULL;
    const auto* bytes=reinterpret_cast<const unsigned char*>(a.data());
    for(std::size_t i=0;i<a.size()*sizeof(float);++i){hash^=bytes[i];hash*=1099511628211ULL;}
    return hash;
}

struct Reference {std::vector<std::size_t> indices;std::vector<double> values;bool full;};
Reference cpu_reference(const std::vector<float>& a,const std::vector<float>& b,Shape s,bool full,std::uint32_t seed){
    Reference r;r.full=full;
    if(full){
        r.values.assign(s.c_count(),0);
        r.indices.resize(s.c_count());std::iota(r.indices.begin(),r.indices.end(),0);
        // Independent i,p,j FP64 oracle, rather than the project's i,j,p oracle.
        for(int i=0;i<s.m;++i)for(int p=0;p<s.k;++p){
            const double av=a[std::size_t(i)*s.k+p];
            for(int j=0;j<s.n;++j)r.values[std::size_t(i)*s.n+j]+=av*double(b[std::size_t(p)*s.n+j]);
        }
    }else{
        std::set<std::size_t> indices{0,std::size_t(s.n-1),s.c_count()-s.n,s.c_count()-1,s.c_count()/2};
        std::mt19937 rng(seed);
        while(indices.size()<std::min<std::size_t>(256,s.c_count()))indices.insert(std::size_t(rng())%s.c_count());
        r.indices.assign(indices.begin(),indices.end());
        for(const auto index:r.indices){
            const auto row=index/s.n,col=index%s.n;
            double sum=0;
            for(int p=0;p<s.k;++p)sum+=double(a[row*s.k+p])*double(b[std::size_t(p)*s.n+col]);
            r.values.push_back(sum);
        }
    }
    return r;
}

struct Metrics {
    double max_abs=0,error2=0,reference2=0;
    std::size_t bad_fp32=0,bad_mode=0,nonfinite=0,count=0;
    void add(float value,double expected,bool reduced){
        ++count;
        if(!std::isfinite(value)||!std::isfinite(expected)){++nonfinite;++bad_fp32;++bad_mode;max_abs=std::numeric_limits<double>::infinity();error2=std::numeric_limits<double>::infinity();return;}
        const double error=std::abs(double(value)-expected);
        max_abs=std::max(max_abs,error);error2+=error*error;reference2+=expected*expected;
        // Fixed audit criteria, independent of observed results or project tolerances.
        if(error>2e-3+2e-5*std::abs(expected))++bad_fp32;
        if(error>(reduced?2e-2+2e-3*std::abs(expected):2e-3+2e-5*std::abs(expected)))++bad_mode;
    }
    double relative()const{return reference2?std::sqrt(error2/reference2):(error2?std::numeric_limits<double>::infinity():0);}
    bool fp32_ok()const{return !nonfinite&&!bad_fp32&&relative()<=1e-4;}
    bool mode_ok(bool reduced)const{return !nonfinite&&!bad_mode&&relative()<=(reduced?2e-3:1e-4);}
};
Metrics compare_all(const std::vector<float>& values,const std::vector<float>& ref,bool reduced){
    if(values.size()!=ref.size())throw std::runtime_error("Comparison size mismatch");
    Metrics m;for(std::size_t i=0;i<values.size();++i)m.add(values[i],ref[i],reduced);return m;
}
Metrics compare_cpu(const std::vector<float>& values,const Reference& ref,bool reduced){
    Metrics m;
    // Scan ALL entries for sentinels, not just the CPU sample set.
    for(const auto x:values)if(!std::isfinite(x)){m.add(x,0,reduced);return m;}
    for(std::size_t i=0;i<ref.indices.size();++i)m.add(values.at(ref.indices[i]),ref.values[i],reduced);
    return m;
}
std::vector<float> download(const Buffer& buffer,cudaStream_t stream){
    std::vector<float> result(buffer.count);
    std::array<float,2*Buffer::Guard> guard{};
    AUDIT(cudaMemcpyAsync(result.data(),buffer.data(),buffer.count*sizeof(float),cudaMemcpyDeviceToHost,stream));
    AUDIT(cudaMemcpyAsync(guard.data(),buffer.allocation,Buffer::Guard*sizeof(float),cudaMemcpyDeviceToHost,stream));
    AUDIT(cudaMemcpyAsync(guard.data()+Buffer::Guard,buffer.data()+buffer.count,Buffer::Guard*sizeof(float),cudaMemcpyDeviceToHost,stream));
    AUDIT(cudaStreamSynchronize(stream));
    for(const auto x:guard)if(!std::isnan(x))throw std::runtime_error("Output guard was overwritten");
    return result;
}
void validator_selftest(){
    for(float x:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),0.0f}){
        const auto m=compare_all({x},{1},false);
        if(m.mode_ok(false))throw std::runtime_error("Independent validator accepted invalid/stale test value");
    }
}
double quantile(std::vector<float> values,double fraction){
    std::sort(values.begin(),values.end());const double index=fraction*(values.size()-1);
    const auto lo=static_cast<std::size_t>(index),hi=std::min(lo+1,values.size()-1);
    return values[lo]+(index-lo)*(values[hi]-values[lo]);
}
long long timestamp_us(){return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();}

void run(Shape s,std::uint32_t seed,int session,int warmup,int iterations,bool timed,
         std::ofstream& results,std::ofstream& samples,std::ofstream& checks,Library& pedantic,
         Library& strict,Library& defaults,Library& tf32,cudaStream_t stream,bool blocked=false){
    std::vector<float>a(s.a_count()),b(s.b_count());fill(a,seed);fill(b,seed^0xb781cd37u);
    const auto input_a_hash=fingerprint(a),input_b_hash=fingerprint(b);
    const bool full=std::uint64_t(s.m)*s.n*s.k<=150000000ULL;
    const auto cpu=cpu_reference(a,b,s,full,seed^0x4619ab01u);
    Buffer da(a.size()),db(b.size());
    if(reinterpret_cast<std::uintptr_t>(da.data())%256 || reinterpret_cast<std::uintptr_t>(db.data())%256)
        throw std::runtime_error("Audit must preserve original 256-byte input alignment");
    AUDIT(cudaMemcpyAsync(da.data(),a.data(),a.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    AUDIT(cudaMemcpyAsync(db.data(),b.data(),b.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    std::array<Buffer,6> outputs{{Buffer(s.c_count()),Buffer(s.c_count()),Buffer(s.c_count()),Buffer(s.c_count()),Buffer(s.c_count()),Buffer(s.c_count())}};
    const auto bank=cuda_lab::find_gemm_kernel("bank128_k32").launch;
    for(const auto& buffer:outputs)if(reinterpret_cast<std::uintptr_t>(buffer.data())%256)
        throw std::runtime_error("Audit must preserve original 256-byte output alignment");
    auto launch=[&](int which){
        if(which==Naive){cuda_lab::gemm_naive(da.data(),db.data(),outputs[which].data(),s.original(),stream);return CUBLAS_STATUS_SUCCESS;}
        if(which==Bank){bank(da.data(),db.data(),outputs[which].data(),s.original(),stream);return CUBLAS_STATUS_SUCCESS;}
        return (which==Pedantic?pedantic:which==Strict?strict:which==Default?defaults:tf32).launch(da.data(),db.data(),outputs[which].data(),s);
    };
    outputs[Pedantic].poison(stream);AUDIT(launch(Pedantic));
    const auto anchor=download(outputs[Pedantic],stream);
    if(!compare_cpu(anchor,cpu,false).mode_ok(false))throw std::runtime_error("Independent CPU check rejected pedantic anchor");
    std::array<bool,6> supported{{true,true,true,true,true,true}};
    std::array<Metrics,6> cpu_errors{},gpu_errors{};
    bool all_ok=true;
    auto verify=[&](int which,const char* phase){
        const auto values=download(outputs[which],stream);
        const auto gpu=compare_all(values,anchor,which==Tf32);
        const auto cpu_error=compare_cpu(values,cpu,which==Tf32);
        const bool ok=gpu.mode_ok(which==Tf32)&&cpu_error.mode_ok(which==Tf32);
        checks<<session<<','<<s.m<<','<<s.n<<','<<s.k<<','<<Names[which]<<','<<phase<<','<<gpu.count
              <<','<<gpu.max_abs<<','<<gpu.relative()<<','<<cpu.indices.size()<<','<<(cpu.full?"full_fp64":"sampled_fp64")
              <<','<<cpu_error.max_abs<<','<<cpu_error.relative()<<','<<gpu.bad_fp32<<','<<gpu.bad_mode<<','<<gpu.nonfinite
              <<','<<(ok?"PASS":"FAIL")<<','<<(gpu.fp32_ok()&&cpu_error.fp32_ok()?"PASS":"FAIL")<<'\n';
        cpu_errors[which]=cpu_error;gpu_errors[which]=gpu;
        // TF32 is an explicitly different-precision diagnostic control. Preserve
        // its FAIL records without preventing the FP32 performance audit.
        all_ok=all_ok&&(ok||which==Tf32);
    };
    for(int which=0;which<6;++which){
        outputs[which].poison(stream);const auto status=launch(which);
        if(which==Tf32&&status==CUBLAS_STATUS_NOT_SUPPORTED){supported[which]=false;continue;}
        AUDIT(status);verify(which,"pre_poisoned");
    }
    checks.flush();
    if(!all_ok)throw std::runtime_error("Pre-timing audit correctness failure; see checks.csv");
    std::array<std::vector<float>,6> times;
    if(timed){
        Event start,stop;
        std::mt19937 order_rng(seed^0x9a10fe31u);
        std::array<int,6> order{{0,1,2,3,4,5}};
        auto measure_one=[&](int which,int round,int position,bool poison){
            if(poison)outputs[which].poison(stream);
            const auto host_start=timestamp_us();
            AUDIT(cudaEventRecord(start.value,stream));AUDIT(launch(which));
            AUDIT(cudaEventRecord(stop.value,stream));AUDIT(cudaEventSynchronize(stop.value));
            const auto host_stop=timestamp_us();
            if(round>=0){
                float milliseconds=0;AUDIT(cudaEventElapsedTime(&milliseconds,start.value,stop.value));
                if(!std::isfinite(milliseconds)||milliseconds<=0)throw std::runtime_error("Invalid audit event interval");
                times[which].push_back(milliseconds);
                samples<<session<<','<<s.m<<','<<s.n<<','<<s.k<<','<<Names[which]<<','<<round<<','<<position
                       <<','<<milliseconds<<','<<host_start<<','<<host_stop<<'\n';
            }
        };
        auto shuffle=[&]{for(int i=5;i>0;--i)std::swap(order[i],order[order_rng()%static_cast<unsigned>(i+1)]);};
        if(blocked){
            // Independent replay of the original resident-output, consecutive timing policy.
            // Only block order changes across sessions; kernels and precision do not.
            shuffle();
            for(int position=0;position<6;++position){
                const int which=order[position];if(!supported[which])continue;
                outputs[which].poison(stream);
                for(int i=0;i<warmup;++i)AUDIT(launch(which));
                AUDIT(cudaStreamSynchronize(stream));
                for(int round=0;round<iterations;++round)measure_one(which,round,position,false);
            }
        }else{
            for(int round=-warmup;round<iterations;++round){
                shuffle();
                for(int position=0;position<6;++position){
                    const int which=order[position];if(!supported[which])continue;
                    measure_one(which,round,position,true);
                }
            }
        }
        stop.close();start.close();
        // Validate the final timed output before any subsequent launch can hide it.
        for(int which=0;which<6;++which)if(supported[which])verify(which,"last_timed_poisoned");
        // A second separately poisoned execution detects stale/reused buffers too.
        for(int which=0;which<6;++which)if(supported[which]){
            outputs[which].poison(stream);AUDIT(launch(which));verify(which,"post_fresh_poisoned");
        }
        const double naive_median=quantile(times[Naive],.5),pedantic_median=quantile(times[Pedantic],.5);
        for(int which=0;which<6;++which){
            if(!supported[which]){results<<session<<','<<s.m<<','<<s.n<<','<<s.k<<','<<Names[which]<<",UNSUPPORTED\n";continue;}
            const auto& t=times[which];const auto& e=cpu_errors[which];const auto& g=gpu_errors[which];
            const double median=quantile(t,.5),iqr=quantile(t,.75)-quantile(t,.25);
            const int math=which==Pedantic?pedantic.math_mode:which==Strict?strict.math_mode:which==Default?defaults.math_mode:which==Tf32?tf32.math_mode:-1;
            const bool correct=e.mode_ok(which==Tf32)&&g.mode_ok(which==Tf32);
            results<<session<<','<<s.m<<','<<s.n<<','<<s.k<<','<<Names[which]<<','<<(correct?"PASS":"FAIL")
                   <<','<<Precision[which]<<','<<math<<','<<seed<<','<<warmup<<','<<iterations
                   <<','<<median<<','<<iqr<<','<<*std::min_element(t.begin(),t.end())<<','<<*std::max_element(t.begin(),t.end())
                   <<','<<2.0*s.m*s.n*s.k/(median*1e9)<<','<<naive_median/median<<','<<100*pedantic_median/median
                   <<','<<g.max_abs<<','<<g.relative()<<','<<g.bad_fp32<<','<<g.bad_mode<<','<<(g.fp32_ok()?"PASS":"FAIL")
                   <<','<<e.max_abs<<','<<e.relative()<<','<<cpu.indices.size()<<','<<(cpu.full?"full_fp64":"sampled_fp64")
                   <<','<<input_a_hash<<','<<input_b_hash<<','<<(blocked?"blocked_reuse":"interleaved_poisoned")<<'\n';
            std::cout<<"session="<<session<<' '<<Names[which]<<" M="<<s.m<<" N="<<s.n<<" K="<<s.k
                     <<" median_ms="<<median<<" IQR="<<iqr<<" pedantic_percent="<<100*pedantic_median/median
                     <<" CPU_error="<<e.relative()<<' '<<(correct?"PASS":"FAIL")<<std::endl;
        }
    }
    // Verify that input buffers were not modified by any implementation.
    std::vector<float> a_back(a.size()),b_back(b.size());
    AUDIT(cudaMemcpyAsync(a_back.data(),da.data(),a.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
    AUDIT(cudaMemcpyAsync(b_back.data(),db.data(),b.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
    AUDIT(cudaStreamSynchronize(stream));
    if(a_back!=a||b_back!=b)throw std::runtime_error("Input buffers were modified");
    for(auto& buffer:outputs)buffer.close();
    db.close();da.close();
    results.flush();samples.flush();checks.flush();
    if(!all_ok)throw std::runtime_error("Post-timing audit correctness failure; results retained");
}
} // namespace

int main(int argc,char** argv){
    try{
        if(argc<3||argc>4)throw std::invalid_argument("Usage: gemm_performance_audit OUTPUT_DIRECTORY SESSION [--check-only|--blocked]");
        const std::filesystem::path directory(argv[1]);
        const int session=std::stoi(argv[2]);
        if(session<1)throw std::invalid_argument("Session must be positive");
        const bool check_only=argc==4&&std::string(argv[3])=="--check-only";
        const bool blocked=argc==4&&std::string(argv[3])=="--blocked";
        if(argc==4&&!check_only&&!blocked)throw std::invalid_argument("Unknown option");
        if(std::filesystem::exists(directory))throw std::runtime_error("Refusing to overwrite an existing audit directory");
        std::filesystem::create_directories(directory);
        std::ofstream results(directory/"results.csv"),samples(directory/"samples.csv"),checks(directory/"checks.csv");
        for(auto* f:{&results,&samples,&checks}){f->exceptions(std::ios::failbit|std::ios::badbit);*f<<std::setprecision(12);}
        results<<"session,M,N,K,implementation,status,precision,math_mode,seed,warmup,iterations,median_ms,iqr_ms,min_ms,max_ms,tflops,speedup_naive,pedantic_percent,gpu_max_abs,gpu_relative_frobenius,gpu_bad_fp32_elements,gpu_bad_mode_elements,gpu_fp32_criteria,cpu_max_abs,cpu_relative_frobenius,cpu_elements,cpu_scope,input_a_fnv64,input_b_fnv64,schedule\n";
        samples<<"session,M,N,K,implementation,round,position,ms,host_start_us,host_stop_us\n";
        checks<<"session,M,N,K,implementation,phase,gpu_elements,gpu_max_abs,gpu_relative,cpu_elements,cpu_scope,cpu_max_abs,cpu_relative,gpu_bad_fp32_elements,gpu_bad_mode_elements,nonfinite,status,fp32_criteria\n";
        validator_selftest();AUDIT(cudaSetDevice(0));Stream stream;
        Library pedantic(Pedantic,stream.value),strict(Strict,stream.value),defaults(Default,stream.value),tf32(Tf32,stream.value);
        cudaDeviceProp prop{};AUDIT(cudaGetDeviceProperties(&prop,0));
        int driver=0,runtime=0;AUDIT(cudaDriverGetVersion(&driver));AUDIT(cudaRuntimeGetVersion(&runtime));
        std::ofstream env(directory/"device.txt");
        env<<"GPU="<<prop.name<<"\ncompute_capability="<<prop.major<<'.'<<prop.minor<<"\nCUDA_driver_api="<<driver
           <<"\nCUDA_runtime="<<runtime<<"\ncuBLAS="<<pedantic.version<<"\nBuffer_prefix_bytes="<<Buffer::Guard*sizeof(float)<<"\nSchedule="<<(blocked?"blocked_reuse":"interleaved_poisoned")<<"\n";
        for(const auto* name:{"NVIDIA_TF32_OVERRIDE","CUBLAS_WORKSPACE_CONFIG","CUBLAS_DEFAULT_MATH_MODE","CUBLAS_FP32_EMULATED_BF16X9_MATH"}){
            const auto* value=std::getenv(name);env<<name<<'='<<(value?value:"<unset>")<<'\n';
        }
        const std::uint32_t seed=0x51a70000u+static_cast<unsigned>(session)*7919u;
        for(const auto s:{Shape{1,1,1},{2,3,4},{67,71,37},{129,132,35},{193,257,131}})
            run(s,seed,session,10,30,false,results,samples,checks,pedantic,strict,defaults,tf32,stream.value);
        if(!check_only){
            std::array<Shape,4> shapes{{{4096,4096,4096},{1024,1024,1024},{2048,2048,2048},{513,769,257}}};
            std::rotate(shapes.begin(),shapes.begin()+((session-1)%4),shapes.end());
            for(const auto s:shapes)run(s,seed,session,10,30,true,results,samples,checks,pedantic,strict,defaults,tf32,stream.value,blocked);
        }
        tf32.close();defaults.close();strict.close();pedantic.close();stream.close();
        std::cout<<"Independent audit session completed; inspect per-mode status (TF32 diagnostic failures are retained).\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"AUDIT FAILURE: "<<e.what()<<'\n';return 1;}
}
