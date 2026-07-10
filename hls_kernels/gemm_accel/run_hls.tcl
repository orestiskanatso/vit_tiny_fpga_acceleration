# =============================================================================
# run_hls.tcl -- Vitis HLS 2024.2 automation for ViT-Tiny GEMM kernel
# =============================================================================
#
# Windows usage (from Command Prompt):
#   call C:\Xilinx\Vitis_HLS\2024.2\settings64.bat
#   cd C:\Users\%USERNAME%\vit_gemm
#   vitis_hls -f run_hls.tcl -tclargs sim
#   vitis_hls -f run_hls.tcl -tclargs syn
#   vitis_hls -f run_hls.tcl -tclargs cosim     <-- uses minimal TB automatically
#   vitis_hls -f run_hls.tcl -tclargs export
#   vitis_hls -f run_hls.tcl -tclargs all       <-- sim + syn + export (no cosim)
#
# Linux usage (same, with source instead of call):
#   source /tools/Xilinx/Vitis_HLS/2024.2/settings64.sh
#   vitis_hls -f run_hls.tcl -tclargs sim
#   ...
#
# KEY DESIGN CHOICE:
#   This script auto-swaps between gemm_tb.cpp (full, 7 tests) and
#   gemm_tb_cosim.cpp (minimal, 1 static test) depending on the action.
#   This is the single most effective mitigation for co-sim SIGSEGV
#   crashes on Windows.
#
# =============================================================================

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
set project_name   "vit_gemm_accel"
set solution_name  "kv260_solution"
set top_function   "gemm_accel"

# KV260 SOM part. If HLS 2024.2 doesn't recognize this exact string,
# fall back to the raw die: xczu5ev-sfvc784-1LV-i
set part_number    "xck26-sfvc784-2LV-c"

# 4.0 ns = 250 MHz target. If timing fails by <10%, raise to 4.5 ns.
set clock_period   "4.0"

set source_files   { gemm_kernel.cpp }
set header_files   { gemm_kernel.h   }
set tb_full        { gemm_tb.cpp     }
set tb_cosim       { gemm_tb_cosim.cpp }

# ---------------------------------------------------------------------------
# Parse action from argv
#
# Vitis HLS 2024.2 puts ALL command-line tokens (including -f, the script
# name, and -tclargs) into $argv. Filter out those meta-tokens so we see
# only the actual user-supplied action argument.
# ---------------------------------------------------------------------------
set action "all"
set _clean_argv {}
set _skip_next  0
foreach _arg $argv {
    if { $_skip_next } { set _skip_next 0; continue }
    # -f <file> and -i consume the next token (the script path)
    if { $_arg eq "-f" || $_arg eq "-i" } { set _skip_next 1; continue }
    # -tclargs is a separator; skip it but keep what follows
    if { $_arg eq "-tclargs" } { continue }
    # skip the script file itself
    if { [string match "*.tcl" $_arg] } { continue }
    lappend _clean_argv $_arg
}
if { [llength $_clean_argv] > 0 } {
    set action [lindex $_clean_argv 0]
}

puts ""
puts "============================================================"
puts "  Vitis HLS 2024.2 - ViT-Tiny GEMM for KV260"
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

# Design files
foreach f $source_files { add_files $f }
foreach f $header_files { add_files $f }

# Testbench: minimal for cosim, full for everything else
if { $action == "cosim" } {
    puts "INFO: Using MINIMAL testbench ($tb_cosim) for co-simulation"
    foreach f $tb_cosim { add_files -tb $f }
} else {
    puts "INFO: Using FULL testbench ($tb_full)"
    foreach f $tb_full  { add_files -tb $f }
}

open_solution -reset $solution_name -flow_target vitis
set_part $part_number
create_clock -period $clock_period -name default

# ---------------------------------------------------------------------------
# Compile-time flags
# ---------------------------------------------------------------------------
# -std=c++14 is Vitis HLS 2024.2 default; include current dir for the header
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
        # Same as cosim but with waveform dump (much slower, but useful for debug)
        puts "\n>>> Running C Synthesis + Co-Simulation (with waveform trace) <<<\n"
        csynth_design
        cosim_design -rtl verilog -trace_level all
    }
    "export" {
        puts "\n>>> Synthesis + Export XO <<<\n"
        csynth_design
        export_design -format xo -output ./gemm_accel.xo
    }
    "export_ip" {
        # Exports a Vivado IP Catalog package (.zip) that can be added directly
        # to any Vivado project via IP Catalog -> Add Repository.
        # The zip contains the RTL sources, xci, and all metadata Vivado needs
        # to instantiate gemm_accel as a block-design IP core.
        puts "\n>>> Synthesis + Export IP Catalog (for Vivado) <<<\n"
        csynth_design
        export_design -format ip_catalog -output ./gemm_accel_ip
    }
    "export_both" {
        # Produces both the XO (for Vitis/v++ linking) and the IP zip (for Vivado).
        puts "\n>>> Synthesis + Export XO + IP Catalog <<<\n"
        csynth_design
        export_design -format xo         -output ./gemm_accel.xo
        export_design -format ip_catalog -output ./gemm_accel_ip
    }
    "all" {
        puts "\n>>> Running C Sim + Synthesis + Export XO + IP Catalog <<<\n"
        csim_design -ldflags "-Wl,--stack,10485760"
        csynth_design
        export_design -format xo         -output ./gemm_accel.xo
        export_design -format ip_catalog -output ./gemm_accel_ip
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
