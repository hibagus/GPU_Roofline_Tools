#include <argparse/argparse.hpp>
#include <ctime>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_launch_vector.sycl.h>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_device_init.sycl.h>
#include <GPU_Roofline_Tools/utils/common/optype.h>
#include <GPU_Roofline_Tools/utils/common/ptype.h>
#include <GPU_Roofline_Tools/utils/common/metrics.h>

int main(int argc, char *argv[])
{
    std::cout << "[INFO] GPU Roofline Tools \n";
    std::cout << "[INFO] Version 1.0.0 (C)2024 Bagus Hanindhito \n";
    std::cout << "[INFO] Built for Intel ARC Pro B70 (Xe2-HPG, 256 XVEs, 22.94 TFLOPS FP32)\n";

    initSYCLDevice();

    // ================== Argument Parser ==================
    argparse::ArgumentParser program(argv[0], "1.0.0", argparse::default_arguments::help);

    program.add_argument("--device")
            .help("Select Intel GPU device index.")
            .scan<'i', int>()
            .default_value(0)
            .metavar("DEVICE");

    program.add_argument("--operations")
            .help("Select operation type: V_ADD1, V_ADD2, V_MUL1, V_MUL2, V_FMA3, V_FMA2, V_FMA1")
            .default_value(std::string("V_FMA3"))
            .metavar("ops");

    program.add_argument("--vector-data-type")
            .help("Select vector data type: fp64, fp32, fp16, or bf16.")
            .default_value(std::string("fp32"))
            .metavar("v_dtype");

    // ================== Sub-group (wavefront equivalent) control ==================
    program.add_argument("--min-subgroup")
            .help("Minimum number of sub-groups per work-group. Must be a positive integer.")
            .scan<'i', int>()
            .default_value(1)
            .metavar("MIN_SG");
    program.add_argument("--max-subgroup")
            .help("Maximum number of sub-groups per work-group. Must be >= MIN_SG.")
            .scan<'i', int>()
            .default_value(1)
            .metavar("MAX_SG");
    program.add_argument("--step-subgroup")
            .help("Increment step for sub-group sweep between MIN_SG and MAX_SG.")
            .scan<'i', int>()
            .default_value(1)
            .metavar("STEP_SG");

    // ================== Work-group control ==================
    program.add_argument("--min-workgroup")
            .help("Minimum number of work-groups (blocks) in the NDRange.")
            .scan<'i', int>()
            .default_value(1)
            .metavar("MIN_WG");
    program.add_argument("--max-workgroup")
            .help("Maximum number of work-groups in the NDRange. Must be >= MIN_WG.")
            .scan<'i', int>()
            .default_value(1)
            .metavar("MAX_WG");
    program.add_argument("--step-workgroup")
            .help("Increment step for work-group sweep between MIN_WG and MAX_WG.")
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

    // Numerical validation
    if (min_workgroup  < 1) { std::cerr << "[ERR!] MIN_WG must be positive!\n";   exit(1); }
    if (max_workgroup  < 1) { std::cerr << "[ERR!] MAX_WG must be positive!\n";   exit(1); }
    if (step_workgroup < 1) { std::cerr << "[ERR!] STEP_WG must be positive!\n";  exit(1); }
    if (min_subgroup   < 1) { std::cerr << "[ERR!] MIN_SG must be positive!\n";   exit(1); }
    if (max_subgroup   < 1) { std::cerr << "[ERR!] MAX_SG must be positive!\n";   exit(1); }
    if (step_subgroup  < 1) { std::cerr << "[ERR!] STEP_SG must be positive!\n";  exit(1); }

    // Data type
    ptype v_dtype;
    if      (str_v_dtype == "fp64") { v_dtype = FP64; }
    else if (str_v_dtype == "fp32") { v_dtype = FP32; }
    else if (str_v_dtype == "fp16") { v_dtype = FP16; }
    else if (str_v_dtype == "bf16") { v_dtype = BF16; }
    else { std::cerr << "[ERR!] Unsupported vector data type!\n"; exit(1); }

    // Operation type (vector only — matrix ops require a future Intel extension)
    optype operations;
    if      (str_operations == "V_ADD1") { operations = V_ADD1; }
    else if (str_operations == "V_ADD2") { operations = V_ADD2; }
    else if (str_operations == "V_MUL1") { operations = V_MUL1; }
    else if (str_operations == "V_MUL2") { operations = V_MUL2; }
    else if (str_operations == "V_FMA3") { operations = V_FMA3; }
    else if (str_operations == "V_FMA2") { operations = V_FMA2; }
    else if (str_operations == "V_FMA1") { operations = V_FMA1; }
    else { std::cerr << "[ERR!] Unsupported operation (M_WMMA / M_BLAS not yet implemented for Intel)!\n"; exit(1); }

    // ================== Sweep and run ==================
    std::vector<metrics> all_metrics;

    for (int num_wg = min_workgroup; num_wg <= max_workgroup; num_wg += step_workgroup)
    {
        for (int num_sg = min_subgroup; num_sg <= max_subgroup; num_sg += step_subgroup)
        {
            std::cout << "[INFO] (" << std::time(nullptr)
                      << ") Running with " << num_sg
                      << " sub-group(s) per work-group and " << num_wg
                      << " work-group(s)\n";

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
            if      (v_dtype == FP64) { run_metrics = kernel_launch_vector_sycl_fp64(num_sg, num_wg, dev_sg_sz, operations); }
            else if (v_dtype == FP32) { run_metrics = kernel_launch_vector_sycl_fp32(num_sg, num_wg, dev_sg_sz, operations); }
            else if (v_dtype == FP16) { run_metrics = kernel_launch_vector_sycl_fp16(num_sg, num_wg, dev_sg_sz, operations); }
            else if (v_dtype == BF16) { run_metrics = kernel_launch_vector_sycl_bf16(num_sg, num_wg, dev_sg_sz, operations); }

            all_metrics.push_back(run_metrics);
        }
    }

    // ================== Print results ==================
    std::cout << "Result " << str_operations << " with " << str_v_dtype << "\n";
    metrics::print_csv_header();
    for (metrics item : all_metrics)
        item.print_csv();

    return 0;
}
