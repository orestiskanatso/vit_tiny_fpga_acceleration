# =============================================================================
# run_hls_int4.tcl -- Vitis HLS 2024.2 automation for INT4 GEMM kernel
# =============================================================================
#
# Windows usage (from Command Prompt, run from vit_gemm/ directory):
#   call C:\Xilinx\Vitis_HLS\2024.2\settings64.bat
#   vitis_hls -f run_hls_int4.tcl -tclargs sim
#   vitis_hls -f run_hls_int4.tcl -tclargs syn
#   vitis_hls -f run_hls_int4.tcl -tclargs cosim
#   vitis_hls -f run_hls_int4.tcl -tclargs export
#   vitis_hls -f run_hls_int4.tcl -tclargs all
#
# =============================================================================

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
set project_name   "vit_gemm_accel_int4"
set solution_name  "kv260_solution"
set top_function   "gemm_accel_int4"

set part_number    "xck26-sfvc784-2LV-c"
set clock_period   "4.0"

set source_files   { gemm_kernel_int4.cpp }
set header_files   { gemm_kernel_int4.h   }
set tb_full        { gemm_tb_int4.cpp     }
set tb_cosim       { gemm_tb_int4_cosim.cpp }

# ---------------------------------------------------------------------------
# Parse action from argv
# ---------------------------------------------------------------------------
set action "all"
set _clean_argv {}
set _skip_next  0
foreach _arg $argv {
    if { $_skip_next } { set _skip_next 0; continue }
    if { $_arg eq "-f" || $_arg eq "-i" } { set _skip_next 1; continue }
    if { $_arg eq "-tclargs" } { continue }
    if { [string match "*.tcl" $_arg] } { continue }
    lappend _clean_argv $_arg
}
if { [llength $_clean_argv] > 0 } {
    set action [lindex $_clean_argv 0]
}

puts ""
puts "============================================================"
puts "  Vitis HLS 2024.2 - ViT-Tiny INT4 GEMM for KV260"
puts "  Action:   $action"
puts "  Part:     $part_number"
puts "  Clock:    $clock_period ns"
puts "============================================================"
puts ""

# ---------------------------------------------------------------------------
# Open project & solution
# ---------------------------------------------------------------------------
open_project -reset $project_name
set_top $top_function

foreach f $source_files { add_files $f }
foreach f $header_files { add_files $f }

# Use minimal cosim TB if available, otherwise fall back to full TB
if { $action eq "cosim" || $action eq "cosim_trace" } {
    if { [file exists [lindex $tb_cosim 0]] } {
        puts "INFO: Using MINIMAL testbench ($tb_cosim) for co-simulation"
        foreach f $tb_cosim { add_files -tb $f }
    } else {
        puts "INFO: gemm_tb_int4_cosim.cpp not found -- using full TB for co-sim"
        puts "      (if SIGSEGV occurs on Windows, create a minimal 1-test cosim TB)"
        foreach f $tb_full  { add_files -tb $f }
    }
} else {
    puts "INFO: Using FULL testbench ($tb_full)"
    foreach f $tb_full  { add_files -tb $f }
}

open_solution -reset $solution_name -flow_target vitis
set_part $part_number
create_clock -period $clock_period -name default

set_directive_top -name $top_function $top_function

# ---------------------------------------------------------------------------
# Action dispatch
# ---------------------------------------------------------------------------
switch $action {
    "sim" {
        puts "\n>>> Running C Simulation <<<\n"
        csim_design -ldflags "-Wl,--stack,10485760"
    }
    "syn" {
        puts "\n>>> Running C Synthesis <<<\n"
        csynth_design
    }
    "cosim" {
        puts "\n>>> Running C Synthesis + Co-Simulation <<<\n"
        csynth_design
        cosim_design -rtl verilog -trace_level none
    }
    "cosim_trace" {
        puts "\n>>> Running C Synthesis + Co-Simulation (with trace) <<<\n"
        csynth_design
        cosim_design -rtl verilog -trace_level all
    }
    "export" {
        puts "\n>>> Synthesis + Export XO <<<\n"
        csynth_design
        export_design -format xo -output ./gemm_accel_int4.xo
    }
    "export_ip" {
        puts "\n>>> Synthesis + Export IP Catalog (for Vivado) <<<\n"
        csynth_design
        export_design -format ip_catalog -output ./gemm_accel_int4_ip
    }
    "export_both" {
        puts "\n>>> Synthesis + Export XO + IP Catalog <<<\n"
        csynth_design
        export_design -format xo         -output ./gemm_accel_int4.xo
        export_design -format ip_catalog -output ./gemm_accel_int4_ip
    }
    "all" {
        puts "\n>>> Running C Sim + Synthesis + Export XO + IP Catalog <<<\n"
        csim_design -ldflags "-Wl,--stack,10485760"
        csynth_design
        export_design -format xo         -output ./gemm_accel_int4.xo
        export_design -format ip_catalog -output ./gemm_accel_int4_ip
    }
    default {
        puts "ERROR: Unknown action '$action'"
        puts "Valid: sim, syn, cosim, cosim_trace, export, export_ip, export_both, all"
        exit 1
    }
}

puts ""
puts "============================================================"
puts "  DONE: $action"
puts "============================================================"
puts ""

exit
