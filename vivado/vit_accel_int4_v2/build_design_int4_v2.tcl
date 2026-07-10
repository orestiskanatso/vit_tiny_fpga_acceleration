# =============================================================================
# build_design_int4_v2.tcl
#
# Creates a NEW, separate Vivado project for the KV260 with the INT4 GEMM
# accelerator only (gemm_accel_int4).  Builds the block design, runs synthesis
# and implementation (place + route), writes the bitstream, and exports the XSA.
#
# This is an isolated sibling of vit_accel_int4/ -- it never touches that
# project.  The only functional differences vs build_design_int4.tcl are:
#   * project_name = vit_accel_int4_v2   (separate folder / xpr / runs / xsa)
#   * PL clock trimmed 250 -> 240 MHz so timing closes with margin
#   * Vivado default impl strategy (the one that reached WNS -0.017 ns;
#     Performance_ExplorePostRoutePhysOpt regressed it to -0.090 ns)
#
# Usage (from this directory):
#   vivado -mode batch -source build_design_int4_v2.tcl
#
# Re-run synth/impl without rebuilding the block design:
#   set SKIP_BD_REBUILD=1
#   vivado -mode batch -source build_design_int4_v2.tcl
#
# Target:  KV260 SOM -- xck26-sfvc784-2LV-c
# Clock:   220 MHz PL (Clocking Wizard from pl_clk0 ~100 MHz input)
# =============================================================================

set script_dir  [file normalize [file dirname [info script]]]
set project_dir $script_dir
set project_name "vit_accel_int4_v2"
set project_xpr  [file join $project_dir "${project_name}.xpr"]
set bd_name      "design_1"

set skip_bd_rebuild 0
if {[info exists env(SKIP_BD_REBUILD)] && $env(SKIP_BD_REBUILD) == "1"} {
    set skip_bd_rebuild 1
}

# Path to the INT4 GEMM HLS IP repository (shared, resolves from any sibling dir)
set ip_repo_gemm_int4 [file normalize \
    [file join $project_dir ".." "vit_gemm" "vit_gemm_accel_int4" "kv260_solution" "impl" "ip"]]

puts "============================================================"
puts "  Vivado INT4 GEMM Block Design for KV260 (v2 -- 220 MHz)"
puts "  Project:  $project_xpr"
puts "  IP repo:  $ip_repo_gemm_int4"
puts "============================================================"

# Verify the IP repo exists before doing any work
if {![file isdirectory $ip_repo_gemm_int4]} {
    puts "ERROR: INT4 GEMM IP repo not found at:"
    puts "  $ip_repo_gemm_int4"
    puts "Run:  vitis_hls -f run_hls_int4.tcl -tclargs export_ip"
    puts "from vit_gemm/ first."
    exit 1
}

# -----------------------------------------------------------------------------
# Create or open the Vivado project
# -----------------------------------------------------------------------------
if {[file exists $project_xpr]} {
    puts "INFO: Opening existing project $project_xpr"
    open_project $project_xpr
} else {
    puts "INFO: Creating new project $project_xpr"
    create_project $project_name $project_dir \
        -part xck26-sfvc784-2LV-c \
        -force
    # Set KV260 board so apply_bd_automation can apply the PS preset
    set_property board_part xilinx.com:kv260_som:part0:1.4 [current_project]
}

# Limit Vivado to a single thread for IP generation and synthesis.
# On this Windows host, parallel slave interpreter creation fails with
# "Error initializing slave interpreter" when multiple IPs are generated
# concurrently.  Serialising everything avoids the failure at the cost of
# slightly longer wall-clock time.
set_param general.maxThreads 1

# -----------------------------------------------------------------------------
# Register the INT4 GEMM IP repository and refresh the catalog
# -----------------------------------------------------------------------------
set current_repos [get_property ip_repo_paths [current_project]]
if {[lsearch -exact $current_repos $ip_repo_gemm_int4] == -1} {
    set_property ip_repo_paths [concat $current_repos $ip_repo_gemm_int4] [current_project]
}
update_ip_catalog -rebuild
puts "INFO: IP catalog refreshed."

# =============================================================================
# Block design
# =============================================================================
if {!$skip_bd_rebuild} {

# Remove any existing BD with the same name
set existing_bd [get_files -quiet "${bd_name}.bd"]
if {[llength $existing_bd] > 0} {
    puts "INFO: Removing existing block design"
    catch {close_bd_design [current_bd_design]}
    export_ip_user_files -of_objects $existing_bd -no_script -reset -force -quiet
    remove_files -quiet $existing_bd
    file delete -force [file join $project_dir "${project_name}.srcs" "sources_1" "bd" $bd_name]
    file delete -force [file join $project_dir "${project_name}.gen"  "sources_1" "bd" $bd_name]
}

create_bd_design $bd_name
current_bd_design [get_bd_designs $bd_name]

# -----------------------------------------------------------------------------
# Zynq UltraScale+ MPSoC -- KV260 board preset
# -----------------------------------------------------------------------------
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset "1"} $ps

# Enable:
#   M_AXI_HPM0_FPD  -- PS master -> accelerator control registers
#   S_AXI_HP0_FPD   -- HP slave  -> accelerator data (A, B, bias, C)
#   IRQ0            -- PL interrupt -> PS
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0       {1} \
    CONFIG.PSU__USE__M_AXI_GP1       {0} \
    CONFIG.PSU__USE__M_AXI_GP2       {0} \
    CONFIG.PSU__USE__S_AXI_GP2       {1} \
    CONFIG.PSU__USE__S_AXI_GP3       {0} \
    CONFIG.PSU__USE__S_AXI_GP4       {0} \
    CONFIG.PSU__USE__IRQ0            {1} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH  {128} \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH  {32} \
] $ps

# -----------------------------------------------------------------------------
# INT4 GEMM accelerator
# -----------------------------------------------------------------------------
set gemm [create_bd_cell -type ip -vlnv xilinx.com:hls:gemm_accel_int4:1.0 gemm_accel_int4_0]

# -----------------------------------------------------------------------------
# Processor-System Reset
# -----------------------------------------------------------------------------
set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset proc_sys_reset_0]

# -----------------------------------------------------------------------------
# SmartConnects
#
#   sc_ctrl  : PS M_AXI_HPM0_FPD (1 slave) -> 1 master (gemm s_axi_control)
#   sc_data0 : 4 gemm m_axi_gmem* (4 slaves) -> PS S_AXI_HP0_FPD (1 master)
#
# All four GEMM data ports (A, B, bias, C) share one HP port.  The
# SmartConnect arbitrates between them; peak bandwidth is ~6.4 GB/s at
# 240 MHz on a 128-bit bus, which exceeds the DDR4 bandwidth of the KV260.
# Splitting into two HP ports is an option if implementation timing is tight.
# -----------------------------------------------------------------------------
set sc_ctrl  [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smartconnect_ctrl]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $sc_ctrl

set sc_data0 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smartconnect_data0]
set_property -dict [list CONFIG.NUM_SI {4} CONFIG.NUM_MI {1}] $sc_data0

# -----------------------------------------------------------------------------
# Clocking Wizard: pl_clk0 (~100 MHz) -> 240 MHz
# -----------------------------------------------------------------------------
set pl_clk_ref [get_bd_pins $ps/pl_clk0]
set pl_resetn  [get_bd_pins $ps/pl_resetn0]

set clkw [create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz clk_wiz_0]
set_property -dict [list \
    CONFIG.PRIM_SOURCE                {Global_buffer} \
    CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {220.000} \
    CONFIG.USE_LOCKED                 {true} \
    CONFIG.USE_RESET                  {true} \
    CONFIG.RESET_TYPE                 {ACTIVE_LOW} \
    CONFIG.RESET_PORT                 {resetn} \
] $clkw

connect_bd_net $pl_clk_ref [get_bd_pins $clkw/clk_in1]
connect_bd_net $pl_resetn  [get_bd_pins $clkw/resetn]

set sync_clk [get_bd_pins $clkw/clk_out1]

# proc_sys_reset: locked from clk_wiz, ext_reset from pl_resetn0
connect_bd_net $sync_clk                   [get_bd_pins $rst/slowest_sync_clk]
connect_bd_net $pl_resetn                  [get_bd_pins $rst/ext_reset_in]
connect_bd_net [get_bd_pins $clkw/locked]  [get_bd_pins $rst/dcm_locked]

set periph_rstn    [get_bd_pins $rst/peripheral_aresetn]
set interconn_rstn [get_bd_pins $rst/interconnect_aresetn]

# Drive all PL-side AXI clock pins from the 240 MHz net
foreach p [list \
    $ps/maxihpm0_fpd_aclk \
    $ps/saxihp0_fpd_aclk  \
    $sc_ctrl/aclk         \
    $sc_data0/aclk        \
    $gemm/ap_clk          ] {
    connect_bd_net $sync_clk [get_bd_pins $p]
}

# Resets
connect_bd_net $periph_rstn    [get_bd_pins $gemm/ap_rst_n]
connect_bd_net $interconn_rstn [get_bd_pins $sc_ctrl/aresetn]
connect_bd_net $interconn_rstn [get_bd_pins $sc_data0/aresetn]

# -----------------------------------------------------------------------------
# AXI interface connections
# -----------------------------------------------------------------------------
# Control: PS HPM0_FPD -> sc_ctrl -> gemm s_axi_control
connect_bd_intf_net [get_bd_intf_pins $ps/M_AXI_HPM0_FPD]   [get_bd_intf_pins $sc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins $sc_ctrl/M00_AXI]      [get_bd_intf_pins $gemm/s_axi_control]

# Data: gemm gmem0..3 -> sc_data0 -> S_AXI_HP0_FPD
connect_bd_intf_net [get_bd_intf_pins $gemm/m_axi_gmem0]     [get_bd_intf_pins $sc_data0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins $gemm/m_axi_gmem1]     [get_bd_intf_pins $sc_data0/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins $gemm/m_axi_gmem2]     [get_bd_intf_pins $sc_data0/S02_AXI]
connect_bd_intf_net [get_bd_intf_pins $gemm/m_axi_gmem3]     [get_bd_intf_pins $sc_data0/S03_AXI]
connect_bd_intf_net [get_bd_intf_pins $sc_data0/M00_AXI]     [get_bd_intf_pins $ps/S_AXI_HP0_FPD]

# -----------------------------------------------------------------------------
# Interrupt: gemm ap_done -> pl_ps_irq0[0]
# (single interrupt -- no xlconcat needed, wire directly)
# -----------------------------------------------------------------------------
connect_bd_net [get_bd_pins $gemm/interrupt] [get_bd_pins $ps/pl_ps_irq0]

# -----------------------------------------------------------------------------
# Address map
# -----------------------------------------------------------------------------
# PS master (control) -> gemm control registers
assign_bd_address -target_address_space /zynq_ultra_ps_e_0/Data \
    [get_bd_addr_segs $gemm/s_axi_control/Reg] -force

# Gemm data masters -> PS DDR (via HP0)
foreach m [list \
    $gemm/Data_m_axi_gmem0 \
    $gemm/Data_m_axi_gmem1 \
    $gemm/Data_m_axi_gmem2 \
    $gemm/Data_m_axi_gmem3 ] {
    set space [get_bd_addr_spaces $m]
    foreach seg [get_bd_addr_segs -of_objects [get_bd_intf_pins $ps/S_AXI_HP0_FPD]] {
        catch {assign_bd_address -target_address_space $space $seg -force}
    }
}

# Auto-assign anything still unresolved
catch {assign_bd_address}

# -----------------------------------------------------------------------------
# Finalise the block design
# -----------------------------------------------------------------------------
regenerate_bd_layout
validate_bd_design
save_bd_design

set bd_file [get_files "${bd_name}.bd"]
make_wrapper -files $bd_file -top -force
set wrapper_v [file join $project_dir "${project_name}.gen" "sources_1" \
                         "bd" $bd_name "hdl" "${bd_name}_wrapper.v"]
if {[file exists $wrapper_v]} {
    add_files -norecurse $wrapper_v
}
set_property top "${bd_name}_wrapper" [current_fileset]
update_compile_order -fileset sources_1

} ;# end if {!$skip_bd_rebuild}

# =============================================================================
# Synthesis, implementation, bitstream, XSA export
# =============================================================================

# Run each OOC (out-of-context) synthesis sub-run sequentially, one at a
# time.  This avoids the "Could not create slave interpreter / rodin:slave"
# failure that occurs when Vivado tries to evaluate IP ttcl customisation
# scripts in parallel Tcl sub-interpreters.  OOC synthesis runs are separate
# Vivado child *processes* (not slave interpreters) so they are immune to the
# slave-interpreter resource limit.  When synth_1 launches it will see all
# OOC dependencies already complete and skip them.
set ooc_runs [get_runs -filter {IS_SYNTHESIS == 1 && NAME != "synth_1"}]
puts "INFO: Found [llength $ooc_runs] OOC synthesis run(s): $ooc_runs"
foreach _r $ooc_runs {
    puts "INFO: Resetting OOC run: $_r"
    reset_run $_r
}
foreach _r $ooc_runs {
    puts "INFO: Launching OOC run sequentially: $_r"
    launch_runs $_r -jobs 1
    wait_on_run $_r
    set _prog [get_property PROGRESS [get_runs $_r]]
    set _stat [get_property STATUS   [get_runs $_r]]
    puts "INFO: $_r done -- progress=$_prog  status=$_stat"
    if {$_prog != "100%"} {
        puts "ERROR: OOC run $_r did not complete (progress=$_prog)"
        exit 1
    }
}
puts "INFO: All OOC runs complete."

# Launch synth_1 with automatic retry for transient slave-interpreter failures.
# Even with sequential OOC pre-runs, launch_runs synth_1 still evaluates ttcl
# for SmartConnect sub-IPs (s00_b_node, s02_axi2sc, etc.) using slave Tcl
# interpreters in the current process.  On this Windows host those interpreter
# creations sometimes fail transiently.  A short wait + reset + retry resolves it.
set _synth_max 5
set _synth_ok  0
for {set _attempt 1} {$_attempt <= $_synth_max} {incr _attempt} {
    puts "INFO: Launching synth_1 (attempt $_attempt of $_synth_max) ..."
    reset_run synth_1
    set _launch_err [catch {launch_runs synth_1 -jobs 1} _launch_msg]
    if {$_launch_err} {
        puts "WARNING: launch_runs synth_1 failed (attempt $_attempt): $_launch_msg"
        if {$_attempt < $_synth_max} {
            puts "INFO: Waiting 60s before retry ..."
            after 60000
        }
        continue
    }
    wait_on_run synth_1
    set _synth_prog   [get_property PROGRESS [get_runs synth_1]]
    set _synth_status [get_property STATUS   [get_runs synth_1]]
    puts "INFO: synth_1 attempt $_attempt done -- progress=$_synth_prog  status=$_synth_status"
    if {$_synth_prog == "100%"} {
        set _synth_ok 1
        break
    }
    if {$_attempt < $_synth_max} {
        puts "INFO: synth_1 did not complete (progress=$_synth_prog), waiting 60s before retry ..."
        after 60000
    }
}
if {!$_synth_ok} {
    puts "ERROR: synth_1 did not complete after $_synth_max attempts"
    exit 1
}
set _synth_prog   [get_property PROGRESS [get_runs synth_1]]
set _synth_status [get_property STATUS   [get_runs synth_1]]

# ---------------------------------------------------------------------------
# Strategy: Vivado default.
#
# On the original vit_accel_int4 build the default strategy reached
# WNS = -0.017 ns at 250 MHz (17 ps short).  Performance_ExplorePostRoutePhysOpt
# regressed it to -0.090 ns.  Here the PL clock is 240 MHz, which adds
# +0.167 ns of budget to every path in the domain, so the default flow is
# expected to close with comfortable positive slack.
# ---------------------------------------------------------------------------
puts "INFO: impl_1 using Vivado default strategy"

puts "INFO: Launching impl_1 -to_step write_bitstream (jobs=1) ..."
launch_runs impl_1 -to_step write_bitstream -jobs 1
wait_on_run impl_1

set _impl_prog   [get_property PROGRESS [get_runs impl_1]]
set _impl_status [get_property STATUS   [get_runs impl_1]]
puts "INFO: impl_1 done -- progress=$_impl_prog  status=$_impl_status"
if {$_impl_prog != "100%"} {
    puts "ERROR: impl_1 did not complete (progress=$_impl_prog  status=$_impl_status)"
    exit 1
}

# ---------------------------------------------------------------------------
# Report the worst negative slack so the timing result is visible in the log
# ---------------------------------------------------------------------------
open_run impl_1
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "============================================================"
puts "  Post-route setup WNS = $wns ns"
if {$wns >= 0} {
    puts "  TIMING MET."
} else {
    puts "  WARNING: TIMING NOT MET (WNS < 0).  Consider 230 MHz fallback."
}
puts "============================================================"

set xsa_out [file join $project_dir "${project_name}.xsa"]
write_hw_platform -fixed -include_bit -force -file $xsa_out

puts "============================================================"
puts "  INT4 GEMM (v2, 240 MHz) bitstream flow complete."
puts "  Bitstream : [file join $project_dir ${project_name}.runs impl_1 ${bd_name}_wrapper.bit]"
puts "  XSA       : $xsa_out"
puts "============================================================"
close_project
