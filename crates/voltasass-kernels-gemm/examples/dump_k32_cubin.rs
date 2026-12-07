use std::fs;
use voltasass_kernels_gemm::{select_w4a16_qpn_k32_gemv_cubin, build_w4a16_qpn_k32_gemv_add_cubin};

fn main() {
    let (m_store, cubin_store, cfg_store) = select_w4a16_qpn_k32_gemv_cubin(16480, 5120, false);
    let (m_paired, cubin_paired, cfg_paired) = select_w4a16_qpn_k32_gemv_cubin(34816, 5120, true);
    let (m_res, cubin_res, cfg_res) = build_w4a16_qpn_k32_gemv_add_cubin(5120, 17408);

    fs::create_dir_all("results").unwrap();
    fs::write("results/wave16_k32_gdn_store.cubin", &cubin_store).unwrap();
    fs::write("results/wave16_k32_paired_swiglu.cubin", &cubin_paired).unwrap();
    fs::write("results/wave16_k32_down_residual.cubin", &cubin_res).unwrap();

    println!("store  (16480x5120): name={} regs={} cfg={:?} size={}", m_store.name, m_store.reg_count, cfg_store, cubin_store.len());
    println!("paired (34816x5120): name={} regs={} cfg={:?} size={}", m_paired.name, m_paired.reg_count, cfg_paired, cubin_paired.len());
    println!("resid  (5120x17408): name={} regs={} cfg={:?} size={}", m_res.name, m_res.reg_count, cfg_res, cubin_res.len());
}
