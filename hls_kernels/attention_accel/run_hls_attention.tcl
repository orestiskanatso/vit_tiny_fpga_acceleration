# =============================================================================
# run_hls_attention.tcl -- Vitis HLS 2024.2 automation for Attention kernel
# =============================================================================
#
# Mirrors run_hls.tcl: auto-swaps the full TB (attention_tb.cpp, 4 tests)
# for the minimal one (attention_tb_cosim.cpp, 1 test) when the action is
# "cosim" or "cosim_trace". This is the standard mitigation for Windows
# co-sim SIGSEGV crashes -- do NOT run the full TB through cosim_design.
#
# Usage:
#   vitis_hls -f run_hls_attention.tcl -tclargs sim
#   vitis_hls -f run_hls_attention.tcl -tclargs syn
#   vitis_hls -f run_hls_attention.tcl -tclargs cosim
#   vitis_hls -f run_hls_attention.tcl -tclargs cosim_trace
#   vitis_hls -f run_hls_attention.tcl -tclargs export
#   vitis_hls -f run_hls_attention.tcl -tclargs export_ip
#   vitis_hls -f run_hls_attention.tcl -tclargs export_both
#   vitis_hls -f run_hls_attention.tcl -tclargs all
# =============================================================================

set project_name   "vit_attention_accel"
set solution_name  "kv260_solution"
set top_function   "attention_accel"

set part_number    "xck26-sfvc784-2LV-c"
set clock_period   "4.0"

set source_files   { attention_kernel.cpp }
set header_files   { attention_kernel.h   }
set tb_full        { attention_tb.cpp     }
set tb_cosim       { attention_tb_cosim.cpp }

# ---------------------------------------------------------------------------
# Parse action from argv (Vitis HLS 2024.2 compatible)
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
puts "  Vitis HLS 2024.2 - ViT-Tiny Attention (fused MHA) for KV260"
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

# Auto-swap TB based on action -- minimal for cosim, full for everything else
if { $action == "cosim" || $action == "cosim_trace" } {
    puts "INFO: Using MINIMAL testbench ($tb_cosim) for co-simulation"
    foreach f $tb_cosim { add_files -tb $f }
} else {
    puts "INFO: Using FULL testbench ($tb_full)"
    foreach f $tb_full  { add_files -tb $f }
}

open_solution -reset $solution_name -flow_target vitis
set_part $part_number
create_clock -period $clock_period -name default

config_interface -m_axi_latency 64 \
                 -m_axi_alignment_byte_size 64 \
                 -m_axi_max_widen_bitwidth 512
config_rtl -register_reset_num 3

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
        puts "\n>>> Running C Synthesis + Co-Simulation (with waveform trace) <<<\n"
        csynth_design
        cosim_design -rtl verilog -trace_level all
    }
    "export" {
        puts "\n>>> Synthesis + Export XO <<<\n"
        csynth_design
        export_design -format xo -output ./attention_accel.xo
    }
    "export_ip" {
        puts "\n>>> Synthesis + Export IP Catalog (for Vivado) <<<\n"
        csynth_design
        export_design -format ip_catalog -output ./attention_accel_ip
    }
    "export_both" {
        puts "\n>>> Synthesis + Export XO + IP Catalog <<<\n"
        csynth_design
        export_design -format xo         -output ./attention_accel.xo
        export_design -format ip_catalog -output ./attention_accel_ip
    }
    "all" {
        puts "\n>>> Running C Sim + Synthesis + Export XO + IP Catalog <<<\n"
        csim_design -ldflags "-Wl,--stack,10485760"
        csynth_design
        export_design -format xo         -output ./attention_accel.xo
        export_design -format ip_catalog -output ./attention_accel_ip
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
