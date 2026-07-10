# =============================================================================
# build_design.tcl
#
# Rebuilds the Vivado block design for the vit_accel project from scratch,
# wiring the Vitis HLS IPs (gemm_accel, layernorm_accel) to a Zynq UltraScale+
# PS on the KV260, then validates the design, generates outputs, synthesizes,
# implements, writes the bitstream and exports the XSA for Vitis / PetaLinux.
#
# Usage (from the directory containing vit_accel.xpr):
#   vivado -mode batch -source build_design.tcl
# =============================================================================

set script_dir  [file normalize [file dirname [info script]]]
set project_dir $script_dir
set project_xpr [file join $project_dir "vit_accel.xpr"]
set bd_name     "design_1"

# When SKIP_BD_REBUILD=1, assume the block design is already built and jump
# straight to synthesis/impl. Useful when retrying after a run failure.
set skip_bd_rebuild 0
if {[info exists env(SKIP_BD_REBUILD)] && $env(SKIP_BD_REBUILD) == "1"} {
    set skip_bd_rebuild 1
}

# Paths to the packaged Vitis HLS IP repositories
set ip_repo_gemm      [file normalize [file join $project_dir ".." "vit_gemm" "vit_gemm_accel"      "kv260_solution" "impl" "ip"]]
set ip_repo_layernorm [file normalize [file join $project_dir ".." "vit_gemm" "vit_layernorm_accel" "kv260_solution" "impl" "ip"]]
set ip_repo_attention [file normalize [file join $project_dir ".." "vit_gemm" "vit_attention_accel" "kv260_solution" "impl" "ip"]]

puts "INFO: Opening project $project_xpr"
open_project $project_xpr

# -----------------------------------------------------------------------------
# Register IP repositories and refresh the IP catalog
# -----------------------------------------------------------------------------
set current_repos [get_property ip_repo_paths [current_project]]
set new_repos {}
foreach p [list $ip_repo_attention $ip_repo_layernorm $ip_repo_gemm] {
    if {[lsearch -exact $current_repos $p] == -1} {
        lappend new_repos $p
    }
}
if {[llength $new_repos] > 0} {
    set_property ip_repo_paths [concat $current_repos $new_repos] [current_project]
}
update_ip_catalog -rebuild

if {!$skip_bd_rebuild} {

# -----------------------------------------------------------------------------
# Remove any existing block design with the same name and start fresh
# -----------------------------------------------------------------------------
set existing_bd [get_files -quiet "${bd_name}.bd"]
if {[llength $existing_bd] > 0} {
    puts "INFO: Removing existing block design $existing_bd"
    catch {close_bd_design [current_bd_design]}
    export_ip_user_files -of_objects $existing_bd -no_script -reset -force -quiet
    remove_files -quiet $existing_bd
    file delete -force [file join $project_dir "vit_accel.srcs"   "sources_1" "bd" $bd_name]
    file delete -force [file join $project_dir "vit_accel.gen"    "sources_1" "bd" $bd_name]
}

# -----------------------------------------------------------------------------
# Create the block design
# -----------------------------------------------------------------------------
create_bd_design $bd_name
current_bd_design [get_bd_designs $bd_name]

# -----------------------------------------------------------------------------
# Zynq UltraScale+ MPSoC with the KV260 board preset
# -----------------------------------------------------------------------------
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset "1"} $ps

# Enable:
#   - One master for accelerator control (M_AXI_HPM0_FPD == MAXIGP0)
#   - Three HP slave ports for accelerator data traffic:
#       S_AXI_HP0_FPD (SAXIGP2), S_AXI_HP1_FPD (SAXIGP3), S_AXI_HP2_FPD (SAXIGP4)
#   - PL-to-PS interrupt (IRQ0)
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0       {1} \
    CONFIG.PSU__USE__M_AXI_GP1       {0} \
    CONFIG.PSU__USE__M_AXI_GP2       {0} \
    CONFIG.PSU__USE__S_AXI_GP2       {1} \
    CONFIG.PSU__USE__S_AXI_GP3       {1} \
    CONFIG.PSU__USE__S_AXI_GP4       {1} \
    CONFIG.PSU__USE__IRQ0            {1} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH  {128} \
    CONFIG.PSU__SAXIGP3__DATA_WIDTH  {128} \
    CONFIG.PSU__SAXIGP4__DATA_WIDTH  {128} \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH  {32} \
] $ps

# -----------------------------------------------------------------------------
# Add the three Vitis HLS accelerators
# -----------------------------------------------------------------------------
set gemm      [create_bd_cell -type ip -vlnv xilinx.com:hls:gemm_accel:1.0      gemm_accel_0]
set lnorm     [create_bd_cell -type ip -vlnv xilinx.com:hls:layernorm_accel:1.0 layernorm_accel_0]
set attention [create_bd_cell -type ip -vlnv xilinx.com:hls:attention_accel:1.0  attention_accel_0]

# -----------------------------------------------------------------------------
# Processor-System Reset
# -----------------------------------------------------------------------------
set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset proc_sys_reset_0]

# -----------------------------------------------------------------------------
# Smartconnects
#   sc_ctrl  : PS HPM0_FPD (1 S) -> 3 masters (gemm/layernorm/attention s_axi_control)
#   sc_data0 : 4 gemm  m_axi_gmem* -> PS S_AXI_HP0_FPD
#   sc_data1 : 4 lnorm m_axi_gmem* -> PS S_AXI_HP1_FPD
#   sc_data2 : 2 attn  m_axi_gmem* -> PS S_AXI_HP2_FPD
# -----------------------------------------------------------------------------
set sc_ctrl  [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smartconnect_ctrl]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {3}] $sc_ctrl

set sc_data0 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smartconnect_data0]
set_property -dict [list CONFIG.NUM_SI {4} CONFIG.NUM_MI {1}] $sc_data0

set sc_data1 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smartconnect_data1]
set_property -dict [list CONFIG.NUM_SI {4} CONFIG.NUM_MI {1}] $sc_data1

set sc_data2 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smartconnect_data2]
set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] $sc_data2

# -----------------------------------------------------------------------------
# Clock and reset distribution
# -----------------------------------------------------------------------------
# The KV260 board preset wires pl_clk0 at ~100 MHz, which is far below
# what the HLS kernels are synthesized for (4.0 ns / 250 MHz target).
# Run pl_clk0 through a Clocking Wizard to synthesize a 250 MHz clock
# and use that single clock everywhere in the PL: both HLS IPs, all
# smartconnects, and the PS-side AXI clock pins (maxihpm0_fpd_aclk,
# saxihp0_fpd_aclk, saxihp1_fpd_aclk). The PS internally bridges its
# AXI clock to its DDR domain, so we don't need a multi-clock
# smartconnect setup.
#
# If post-place-and-route timing fails at 250 MHz, lower
# CLKOUT1_REQUESTED_OUT_FREQ here (e.g. 222.22 for 4.5 ns) and bump
# clock_period in run_hls.tcl to match before re-exporting the IP.
set pl_clk_ref [get_bd_pins $ps/pl_clk0]
set pl_resetn  [get_bd_pins $ps/pl_resetn0]

# Clocking Wizard: pl_clk0 -> 250 MHz (clk_out1)
set clkw [create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz clk_wiz_0]
set_property -dict [list \
    CONFIG.PRIM_SOURCE                {Global_buffer} \
    CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {250.000} \
    CONFIG.USE_LOCKED                 {true} \
    CONFIG.USE_RESET                  {true} \
    CONFIG.RESET_TYPE                 {ACTIVE_LOW} \
    CONFIG.RESET_PORT                 {resetn} \
] $clkw

connect_bd_net $pl_clk_ref [get_bd_pins $clkw/clk_in1]
connect_bd_net $pl_resetn  [get_bd_pins $clkw/resetn]

# 250 MHz is the single PL clock for the rest of the design.
set sync_clk [get_bd_pins $clkw/clk_out1]

# proc_sys_reset gates on Clocking Wizard locked AND pl_resetn0.
connect_bd_net $sync_clk   [get_bd_pins $rst/slowest_sync_clk]
connect_bd_net $pl_resetn  [get_bd_pins $rst/ext_reset_in]
connect_bd_net [get_bd_pins $clkw/locked] [get_bd_pins $rst/dcm_locked]

set periph_rstn    [get_bd_pins $rst/peripheral_aresetn]
set interconn_rstn [get_bd_pins $rst/interconnect_aresetn]

# Drive every PL-side AXI clock pin from the synthesized 250 MHz net.
foreach p [list \
    $ps/maxihpm0_fpd_aclk \
    $ps/saxihp0_fpd_aclk \
    $ps/saxihp1_fpd_aclk \
    $ps/saxihp2_fpd_aclk \
    $sc_ctrl/aclk \
    $sc_data0/aclk \
    $sc_data1/aclk \
    $sc_data2/aclk \
    $gemm/ap_clk \
    $lnorm/ap_clk \
    $attention/ap_clk] {
    connect_bd_net $sync_clk [get_bd_pins $p]
}

# Resets
connect_bd_net $periph_rstn [get_bd_pins $gemm/ap_rst_n]
connect_bd_net $periph_rstn [get_bd_pins $lnorm/ap_rst_n]
connect_bd_net $periph_rstn [get_bd_pins $attention/ap_rst_n]
connect_bd_net $interconn_rstn [get_bd_pins $sc_ctrl/aresetn]
connect_bd_net $interconn_rstn [get_bd_pins $sc_data0/aresetn]
connect_bd_net $interconn_rstn [get_bd_pins $sc_data1/aresetn]
connect_bd_net $interconn_rstn [get_bd_pins $sc_data2/aresetn]

# -----------------------------------------------------------------------------
# AXI interface nets
# -----------------------------------------------------------------------------
# Control path: PS HPM0_FPD -> sc_ctrl -> each accelerator's s_axi_control
connect_bd_intf_net [get_bd_intf_pins $ps/M_AXI_HPM0_FPD]  [get_bd_intf_pins $sc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins $sc_ctrl/M00_AXI]    [get_bd_intf_pins $gemm/s_axi_control]
connect_bd_intf_net [get_bd_intf_pins $sc_ctrl/M01_AXI]    [get_bd_intf_pins $lnorm/s_axi_control]
connect_bd_intf_net [get_bd_intf_pins $sc_ctrl/M02_AXI]    [get_bd_intf_pins $attention/s_axi_control]

# Data path for gemm: gmem0..3 -> sc_data0 -> S_AXI_HP0_FPD
connect_bd_intf_net [get_bd_intf_pins $gemm/m_axi_gmem0]   [get_bd_intf_pins $sc_data0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins $gemm/m_axi_gmem1]   [get_bd_intf_pins $sc_data0/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins $gemm/m_axi_gmem2]   [get_bd_intf_pins $sc_data0/S02_AXI]
connect_bd_intf_net [get_bd_intf_pins $gemm/m_axi_gmem3]   [get_bd_intf_pins $sc_data0/S03_AXI]
connect_bd_intf_net [get_bd_intf_pins $sc_data0/M00_AXI]   [get_bd_intf_pins $ps/S_AXI_HP0_FPD]

# Data path for layernorm: gmem0..3 -> sc_data1 -> S_AXI_HP1_FPD
connect_bd_intf_net [get_bd_intf_pins $lnorm/m_axi_gmem0]  [get_bd_intf_pins $sc_data1/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins $lnorm/m_axi_gmem1]  [get_bd_intf_pins $sc_data1/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins $lnorm/m_axi_gmem2]  [get_bd_intf_pins $sc_data1/S02_AXI]
connect_bd_intf_net [get_bd_intf_pins $lnorm/m_axi_gmem3]  [get_bd_intf_pins $sc_data1/S03_AXI]
connect_bd_intf_net [get_bd_intf_pins $sc_data1/M00_AXI]   [get_bd_intf_pins $ps/S_AXI_HP1_FPD]

# Data path for attention: gmem0..1 -> sc_data2 -> S_AXI_HP2_FPD
connect_bd_intf_net [get_bd_intf_pins $attention/m_axi_gmem0] [get_bd_intf_pins $sc_data2/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins $attention/m_axi_gmem1] [get_bd_intf_pins $sc_data2/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins $sc_data2/M00_AXI]      [get_bd_intf_pins $ps/S_AXI_HP2_FPD]

# -----------------------------------------------------------------------------
# Interrupts: OR the three ap_done interrupts into pl_ps_irq0[0]
# -----------------------------------------------------------------------------
set irq_concat [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat xlconcat_irq]
set_property -dict [list CONFIG.NUM_PORTS {3}] $irq_concat
connect_bd_net [get_bd_pins $gemm/interrupt]      [get_bd_pins $irq_concat/In0]
connect_bd_net [get_bd_pins $lnorm/interrupt]     [get_bd_pins $irq_concat/In1]
connect_bd_net [get_bd_pins $attention/interrupt] [get_bd_pins $irq_concat/In2]
connect_bd_net [get_bd_pins $irq_concat/dout]     [get_bd_pins $ps/pl_ps_irq0]

# -----------------------------------------------------------------------------
# Address map
# -----------------------------------------------------------------------------
assign_bd_address -target_address_space /zynq_ultra_ps_e_0/Data \
    [get_bd_addr_segs $gemm/s_axi_control/Reg]      -force
assign_bd_address -target_address_space /zynq_ultra_ps_e_0/Data \
    [get_bd_addr_segs $lnorm/s_axi_control/Reg]     -force
assign_bd_address -target_address_space /zynq_ultra_ps_e_0/Data \
    [get_bd_addr_segs $attention/s_axi_control/Reg] -force

# Accelerator masters see the PS DDR through the HP ports
foreach m [list \
    $gemm/Data_m_axi_gmem0 \
    $gemm/Data_m_axi_gmem1 \
    $gemm/Data_m_axi_gmem2 \
    $gemm/Data_m_axi_gmem3 \
    $lnorm/Data_m_axi_gmem0 \
    $lnorm/Data_m_axi_gmem1 \
    $lnorm/Data_m_axi_gmem2 \
    $lnorm/Data_m_axi_gmem3 \
    $attention/Data_m_axi_gmem0 \
    $attention/Data_m_axi_gmem1] {
    set space [get_bd_addr_spaces $m]
    foreach seg [get_bd_addr_segs -of_objects [get_bd_intf_pins $ps/S_AXI_HP0_FPD]] {
        catch {assign_bd_address -target_address_space $space $seg -force}
    }
    foreach seg [get_bd_addr_segs -of_objects [get_bd_intf_pins $ps/S_AXI_HP1_FPD]] {
        catch {assign_bd_address -target_address_space $space $seg -force}
    }
    foreach seg [get_bd_addr_segs -of_objects [get_bd_intf_pins $ps/S_AXI_HP2_FPD]] {
        catch {assign_bd_address -target_address_space $space $seg -force}
    }
}

# Fall back: have Vivado auto-assign anything still unassigned
catch {assign_bd_address}

# -----------------------------------------------------------------------------
# Validate, save, regenerate layout, create HDL wrapper
# -----------------------------------------------------------------------------
regenerate_bd_layout
validate_bd_design
save_bd_design

set bd_file [get_files "${bd_name}.bd"]
make_wrapper -files $bd_file -top -force
set wrapper_v [file join $project_dir "vit_accel.gen" "sources_1" "bd" $bd_name "hdl" "${bd_name}_wrapper.v"]
if {[file exists $wrapper_v]} {
    add_files -norecurse $wrapper_v
}
set_property top "${bd_name}_wrapper" [current_fileset]
update_compile_order -fileset sources_1

} ;# end if {!$skip_bd_rebuild}

# -----------------------------------------------------------------------------
# Synthesis, implementation, bitstream, hardware handoff
# -----------------------------------------------------------------------------
# Reset ALL synthesis runs (top-level synth_1 + every per-IP OOC sub-run).
# This is required when some OOC runs are stale (e.g. from a crashed prior
# session) — Vivado won't re-queue them unless they are explicitly reset.
foreach _r [get_runs -filter {IS_SYNTHESIS == 1}] {
    puts "INFO: Resetting synthesis run: $_r"
    reset_run $_r
}

# Synthesise first, separately, with jobs=1.
# gemm_accel OOC synthesis peaks at ~3.5 GB RAM; running two OOC jobs in
# parallel on a 7.9 GB machine risks an OOM/JVM crash (as seen previously).
puts "INFO: Launching synth_1 (jobs=1) ..."
launch_runs synth_1 -jobs 1
wait_on_run synth_1

set _synth_prog   [get_property PROGRESS [get_runs synth_1]]
set _synth_status [get_property STATUS   [get_runs synth_1]]
puts "INFO: synth_1 finished — progress=$_synth_prog  status=$_synth_status"
if {$_synth_prog != "100%"} {
    puts "ERROR: synth_1 did not reach 100%"
    exit 1
}

# Implementation + bitstream; jobs=2 is safe here (impl is less RAM-hungry).
puts "INFO: Launching impl_1 -to_step write_bitstream (jobs=2) ..."
launch_runs impl_1 -to_step write_bitstream -jobs 2
wait_on_run impl_1

if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    puts "ERROR: impl_1 did not reach 100% - status: [get_property STATUS [get_runs impl_1]]"
    exit 1
}

open_run impl_1
set xsa_out [file join $project_dir "vit_accel.xsa"]
write_hw_platform -fixed -include_bit -force -file $xsa_out

puts "INFO: Flow complete."
puts "INFO: Bitstream: [file join $project_dir vit_accel.runs impl_1 ${bd_name}_wrapper.bit]"
puts "INFO: Hardware handoff (XSA): $xsa_out"
close_project
