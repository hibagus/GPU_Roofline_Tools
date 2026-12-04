#include <argparse/argparse.hpp>
#include <ctime>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_launch_vector.sycl.h>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_launch_xmx.sycl.h>
#include <GPU_Roofline_Tools/launcher/oneapi/onemkl_launch.sycl.h>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_device_init.sycl.h>
#include <GPU_Roofline_Tools/utils/common/optype.h>
#include <GPU_Roofline_Tools/utils/common/ptype.h>
#include <GPU_Roofline_Tools/utils/common/metrics.h>
#include <GPU_Roofline_Tools/utils/common/global.h>

int main(int argc, char *argv[])
{
    std::cout << "[INFO] GPU Roofline Tools \n";
    std::cout << "[INFO] Version 1.0.0 (C)2024 Bagus Hanindhito \n";
    std::cout << "[INFO] Built for Intel ARC Pro B70 (Xe2-HPG, 256 XVEs, 256 XMX, 22.94 TFLOPS FP32)\n";

    initSYCLDevice();

    // ================== Argument Parser ==================
    argparse::ArgumentParser program(argv[0], "1.0.0", argparse::default_arguments::help);

    program.add_argument("--device")
            .help("Select Intel GPU device index.")
            .scan<'i', int>()
            .default_value(0)
            .metavar("DEVICE");

    program.add_argument("--operations")
            .help("Select operation: V_ADD1, V_ADD2, V_MUL1, V_MUL2, V_FMA3, V_FMA2, V_FMA1, M_WMMA, M_BLAS")
            .default_value(std::string("V_FMA3"))
            .metavar("ops");

    // ================== Vector data type ==================
    program.add_argument("--vector-data-type")
            .help("Vector data type: fp64, fp32, fp16, bf16 (used for V_* ops).")
            .default_value(std::string("fp32"))
            .metavar("v_dtype");

    program.add_argument("--ilp")
            .help("Independent dependency chains: per work-item for V_* ops (1, 2, 4, 8, 16), accumulator tiles per "
                  "sub-group for M_WMMA (1, 2, 4, 8). 1 = one chain, latency exposed (the CDNA3-paper kernel).")
            .scan<'i', int>()
            .default_value(1)
            .metavar("ILP");

    program.add_argument("--subgroup-size")
            .help("Sub-group size for V_* ops: 16 (native fp32/fp64 SIMD16) or 32 (fp16 needs SIMD32 for full rate). "
                  "M_WMMA always uses 16.")
            .scan<'i', int>()
            .default_value(16)
            .metavar("SG_SIZE");

    // ================== Matrix data type (XMX / oneMKL) ==================
    program.add_argument("--matrix-mult-type")
            .help("Multiply (A/B) type: bf16, fp16, tf32, int8 (M_WMMA); fp64, fp32, tf32, fp16, bf16, int8 (M_BLAS).")
            .default_value(std::string("bf16"))
            .metavar("m_multype");
    program.add_argument("--matrix-accum-type")
            .help("M_BLAS output (C) type, as in the ROCm benchmark: fp64, fp32, fp16, bf16, int32.")
            .default_value(std::string("fp32"))
            .metavar("m_acctype");
    program.add_argument("--matrix-scale-type")
            .help("M_BLAS alpha/beta type, as in the ROCm benchmark: fp64, fp32, fp16, int32 (int8 maps to fp32).")
            .default_value(std::string("fp32"))
            .metavar("m_scaletype");
    program.add_argument("--blas-iters")
            .help("M_BLAS: minimum number of timed GEMM calls (after one warm-up).")
            .scan<'i', int>()
            .default_value(NUM_LOOPS_BLAS)
            .metavar("ITERS");
    program.add_argument("--blas-min-time")
            .help("M_BLAS: keep calling until the summed timed duration reaches this many seconds (0 = off).")
            .scan<'g', double>()
            .default_value(0.0)
            .metavar("SECONDS");

    // ================== GEMM dimensions (M_BLAS only) ==================
    program.add_argument("--dim-M")
            .help("M dimension for oneMKL GEMM.")
            .scan<'i', uint64_t>()
            .default_value(4096UL)
            .metavar("M_DIM");
    program.add_argument("--dim-K")
            .help("K dimension for oneMKL GEMM.")
            .scan<'i', uint64_t>()
            .default_value(4096UL)
            .metavar("K_DIM");
    program.add_argument("--dim-N")
            .help("N dimension for oneMKL GEMM.")
            .scan<'i', uint64_t>()
            .default_value(4096UL)
            .metavar("N_DIM");

    // ================== Sub-group (wavefront equivalent) control ==================
    program.add_argument("--min-subgroup")
            .help("Minimum sub-groups per work-group (V_* and M_WMMA ops).")
            .scan<'i', int>()
            .default_value(1)
            .metavar("MIN_SG");
    program.add_argument("--max-subgroup")
            .help("Maximum sub-groups per work-group. Must be >= MIN_SG.")
            .scan<'i', int>()
            .default_value(1)
            .metavar("MAX_SG");
    program.add_argument("--step-subgroup")
            .help("Increment step for sub-group sweep.")
            .scan<'i', int>()
            .default_value(1)
            .metavar("STEP_SG");

    // ================== Work-group control ==================
    program.add_argument("--min-workgroup")
            .help("Minimum work-groups in the NDRange.")
            .scan<'i', int>()
            .default_value(1)
            .metavar("MIN_WG");
    program.add_argument("--max-workgroup")
            .help("Maximum work-groups in the NDRange. Must be >= MIN_WG.")
            .scan<'i', int>()
            .default_value(1)
            .metavar("MAX_WG");
    program.add_argument("--step-workgroup")
            .help("Increment step for work-group sweep.")
            .scan<'i', int>()
            .default_value(1)
            .metavar("STEP_WG");

    // ================== Parse ==================
    try {
        program.parse_args(argc, argv);
    } catch (const std::exception& err) {
        std::cerr << "[ERR!] Argument parsing error: " << err.what()
                  << std::endl << std::endl;
        std::cerr << program;
        std::exit(1);
    }

    // ================== Retrieve arguments ==================
    int         device         = program.get<int>("--device");
    std::string str_operations = program.get<std::string>("--operations");
    std::string str_v_dtype    = program.get<std::string>("--vector-data-type");
    std::string str_m_multype  = program.get<std::string>("--matrix-mult-type");
    std::string str_m_acctype  = program.get<std::string>("--matrix-accum-type");
    std::string str_m_scltype  = program.get<std::string>("--matrix-scale-type");
    int         blas_iters     = program.get<int>("--blas-iters");
    double      blas_min_time  = program.get<double>("--blas-min-time");

    uint64_t dim_M = program.get<uint64_t>("--dim-M");
    uint64_t dim_K = program.get<uint64_t>("--dim-K");
    uint64_t dim_N = program.get<uint64_t>("--dim-N");

    int ilp           = program.get<int>("--ilp");
    int sg_size_opt   = program.get<int>("--subgroup-size");
    int min_subgroup  = program.get<int>("--min-subgroup");
    int max_subgroup  = program.get<int>("--max-subgroup");
    int step_subgroup = program.get<int>("--step-subgroup");

    int min_workgroup  = program.get<int>("--min-workgroup");
    int max_workgroup  = program.get<int>("--max-workgroup");
    int step_workgroup = program.get<int>("--step-workgroup");

    // ================== Validate and set device ==================
    setSYCLDevice(device);
    uint32_t dev_max_wg_sz = getMaxWorkgroupSize();
    uint32_t dev_sg_sz     = getSubGroupSize();
    if (sg_size_opt != 16 && sg_size_opt != 32) { std::cerr << "[ERR!] Sub-group size must be 16 or 32!\n"; exit(1); }
    if (sg_size_opt == 32 && str_operations.rfind("V_", 0) != 0) { std::cerr << "[ERR!] Sub-group size 32 is for V_* ops only!\n"; exit(1); }
    if (str_operations.rfind("V_", 0) == 0) dev_sg_sz = (uint32_t)sg_size_opt;

    // Numerical validation
    if (min_workgroup  < 1) { std::cerr << "[ERR!] MIN_WG must be positive!\n";   exit(1); }
    if (max_workgroup  < 1) { std::cerr << "[ERR!] MAX_WG must be positive!\n";   exit(1); }
    if (step_workgroup < 1) { std::cerr << "[ERR!] STEP_WG must be positive!\n";  exit(1); }
    if (min_subgroup   < 1) { std::cerr << "[ERR!] MIN_SG must be positive!\n";   exit(1); }
    if (max_subgroup   < 1) { std::cerr << "[ERR!] MAX_SG must be positive!\n";   exit(1); }
    if (step_subgroup  < 1) { std::cerr << "[ERR!] STEP_SG must be positive!\n";  exit(1); }
    if (ilp != 1 && ilp != 2 && ilp != 4 && ilp != 8 && !(ilp == 16 && str_operations.rfind("V_", 0) == 0)) { std::cerr << "[ERR!] ILP must be 1, 2, 4, 8 or 16!\n"; exit(1); }

    // Vector data type
    ptype v_dtype;
    if      (str_v_dtype == "fp64") { v_dtype = FP64; }
    else if (str_v_dtype == "fp32") { v_dtype = FP32; }
    else if (str_v_dtype == "fp16") { v_dtype = FP16; }
    else if (str_v_dtype == "bf16") { v_dtype = BF16; }
    else { std::cerr << "[ERR!] Unsupported vector data type!\n"; exit(1); }

    // Matrix multiply type
    ptype m_multype;
    if      (str_m_multype == "fp64") { m_multype = FP64; }
    else if (str_m_multype == "fp32") { m_multype = FP32; }
    else if (str_m_multype == "fp16") { m_multype = FP16; }
    else if (str_m_multype == "bf16") { m_multype = BF16; }
    else if (str_m_multype == "tf32") { m_multype = TF32; }
    else if (str_m_multype == "int8") { m_multype = INT8; }
    else { std::cerr << "[ERR!] Unsupported matrix multiply type!\n"; exit(1); }

    // Operation type
    optype operations;
    if      (str_operations == "V_ADD1") { operations = V_ADD1; }
    else if (str_operations == "V_ADD2") { operations = V_ADD2; }
    else if (str_operations == "V_MUL1") { operations = V_MUL1; }
    else if (str_operations == "V_MUL2") { operations = V_MUL2; }
    else if (str_operations == "V_FMA3") { operations = V_FMA3; }
    else if (str_operations == "V_FMA2") { operations = V_FMA2; }
    else if (str_operations == "V_FMA1") { operations = V_FMA1; }
    else if (str_operations == "M_WMMA") { operations = M_WMMA; }
    else if (str_operations == "M_BLAS") { operations = M_BLAS; }
    else { std::cerr << "[ERR!] Unsupported operation!\n"; exit(1); }

    // ================== Sweep and run ==================
    std::vector<metrics> all_metrics;

    if (operations == M_BLAS)
    {
        // oneMKL GEMM — no sub-group / work-group sweep
        if (blas_iters < 1 || blas_min_time < 0) { std::cerr << "[ERR!] --blas-iters must be >= 1 and --blas-min-time >= 0!\n"; exit(1); }
        std::cout << "[INFO] (" << std::time(nullptr)
                  << ") Running oneMKL GEMM " << dim_M << "x" << dim_N << "x" << dim_K
                  << " (mult/accum/scale " << str_m_multype << "/" << str_m_acctype << "/" << str_m_scltype << ")\n";

        metrics run_metrics = onemkl_launch_gemm(str_m_multype, str_m_acctype, str_m_scltype,
                                                 dim_M, dim_N, dim_K, (uint32_t)blas_iters, blas_min_time);
        all_metrics.push_back(run_metrics);
    }
    else if (operations == M_WMMA)
    {
        // XMX Joint Matrix — sweep sub-groups and work-groups
        for (int num_wg = min_workgroup; num_wg <= max_workgroup; num_wg += step_workgroup)
        {
            for (int num_sg = min_subgroup; num_sg <= max_subgroup; num_sg += step_subgroup)
            {
                std::cout << "[INFO] (" << std::time(nullptr)
                          << ") Running XMX " << str_m_multype
                          << " with " << num_sg << " sub-group(s)/WG and "
                          << num_wg << " work-group(s), ILP " << ilp << "\n";

                uint32_t wg_sz = num_sg * dev_sg_sz;
                if (wg_sz > dev_max_wg_sz) {
                    std::cerr << "[ERR!] " << num_sg << " SG × " << dev_sg_sz
                              << " = " << wg_sz << " threads/WG exceeds device max ("
                              << dev_max_wg_sz << "). Run skipped.\n";
                    continue;
                }

                metrics run_metrics;
                if      (m_multype == BF16) {
                    run_metrics = kernel_launch_xmx_sycl_f32_8x16x16_bf16(num_sg, num_wg, dev_sg_sz, ilp);
                } else if (m_multype == FP16) {
                    run_metrics = kernel_launch_xmx_sycl_f32_8x16x16_fp16(num_sg, num_wg, dev_sg_sz, ilp);
                } else if (m_multype == TF32) {
                    run_metrics = kernel_launch_xmx_sycl_f32_8x16x8_tf32(num_sg, num_wg, dev_sg_sz, ilp);
                } else if (m_multype == INT8) {
                    run_metrics = kernel_launch_xmx_sycl_i32_8x16x32_int8(num_sg, num_wg, dev_sg_sz, ilp);
                } else {
                    std::cerr << "[ERR!] M_WMMA on ARC Pro B70 supports bf16, fp16, tf32, int8 only.\n";
                    exit(1);
                }
                all_metrics.push_back(run_metrics);
            }
        }
    }
    else
    {
        // Vector operation sweep
        for (int num_wg = min_workgroup; num_wg <= max_workgroup; num_wg += step_workgroup)
        {
            for (int num_sg = min_subgroup; num_sg <= max_subgroup; num_sg += step_subgroup)
            {
                std::cout << "[INFO] (" << std::time(nullptr)
                          << ") Running with " << num_sg
                          << " sub-group(s) per work-group, " << num_wg
                          << " work-group(s), ILP " << ilp << "\n";

                uint32_t wg_sz = num_sg * dev_sg_sz;
                if (wg_sz > dev_max_wg_sz) {
                    std::cerr << "[ERR!] " << num_sg
                              << " sub-groups × " << dev_sg_sz
                              << " = " << wg_sz
                              << " threads/WG exceeds device max ("
                              << dev_max_wg_sz << "). Run skipped.\n";
                    continue;
                }

                metrics run_metrics;
                if      (v_dtype == FP64) { run_metrics = kernel_launch_vector_sycl_fp64(num_sg, num_wg, dev_sg_sz, operations, ilp); }
                else if (v_dtype == FP32) { run_metrics = kernel_launch_vector_sycl_fp32(num_sg, num_wg, dev_sg_sz, operations, ilp); }
                else if (v_dtype == FP16) { run_metrics = kernel_launch_vector_sycl_fp16(num_sg, num_wg, dev_sg_sz, operations, ilp); }
                else if (v_dtype == BF16) { run_metrics = kernel_launch_vector_sycl_bf16(num_sg, num_wg, dev_sg_sz, operations, ilp); }

                all_metrics.push_back(run_metrics);
            }
        }
    }

    // ================== Print results ==================
    std::cout << "Result " << str_operations << " with "
              << (operations == M_WMMA || operations == M_BLAS ? str_m_multype : str_v_dtype);
    if (operations == M_BLAS) std::cout << "/" << str_m_acctype << "/" << str_m_scltype;
    if (operations != M_BLAS) std::cout << " ILP " << ilp;
    std::cout << "\n";
    metrics::print_csv_header();
    for (metrics item : all_metrics)
        item.print_csv();

    return 0;
}
