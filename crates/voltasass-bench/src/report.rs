use crate::{
    kernel::{Mode, BLOCK, GRID},
    BenchResult, NOP_BATCH, WARMUP,
};
use std::{fmt::Write as _, process::Command};
use voltasass_runtime::DeviceInfo;

use voltasass_core::sha256;

#[derive(Debug)]
pub struct Measurement {
    pub name: &'static str,
    pub median_us: f64,
    pub p95_us: f64,
    pub effective_gbs: Option<f64>,
    pub useful_bytes: usize,
    pub samples_us: Vec<f64>,
    mode: Option<Mode>,
    registers: i32,
    sha256: String,
}
impl Measurement {
    pub(crate) fn new(
        name: &'static str,
        mode: Option<Mode>,
        registers: i32,
        samples_us: Vec<f64>,
        image: &[u8],
    ) -> BenchResult<Self> {
        let mut sorted = samples_us.clone();
        sorted.sort_by(f64::total_cmp);
        let median_us = sorted[sorted.len() / 2];
        let p95_us = sorted[(sorted.len() * 95).div_ceil(100) - 1];
        let useful_bytes = mode.map_or(0, Mode::bytes);
        Ok(Self {
            name,
            median_us,
            p95_us,
            effective_gbs: mode.map(|_| useful_bytes as f64 / median_us / 1000.),
            useful_bytes,
            samples_us,
            mode,
            registers,
            sha256: sha256::sha256_hex(image),
        })
    }
}
#[derive(Debug)]
pub struct GateCReport {
    pub gpu: DeviceInfo,
    pub driver_api_version: i32,
    pub measurements: Vec<Measurement>,
    smi: Option<Vec<String>>,
}
fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c < ' ' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
impl GateCReport {
    pub(crate) fn new(
        gpu: DeviceInfo,
        driver_api_version: i32,
        measurements: Vec<Measurement>,
    ) -> Self {
        // Never assume CUDA ordinals and nvidia-smi indices agree. Attribute
        // the post-suite snapshot only if this model matches uniquely.
        let smi=Command::new("nvidia-smi").args(["--query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu","--format=csv,noheader,nounits"]).output().ok().filter(|o|o.status.success()).and_then(|o|{
            let rows:Vec<Vec<String>>=String::from_utf8_lossy(&o.stdout).lines().map(|s|s.split(',').map(|s|s.trim().into()).collect::<Vec<_>>()).filter(|r|r.len()==8 && r[0]==gpu.name).collect();
            (rows.len()==1).then(||rows.into_iter().next().unwrap())
        });
        Self {
            gpu,
            driver_api_version,
            measurements,
            smi,
        }
    }
    pub fn to_json(&self) -> String {
        let field = |i: usize| self.smi.as_ref().map_or("null".into(), |r| quote(&r[i]));
        let number = |i: usize| {
            self.smi
                .as_ref()
                .and_then(|r| r[i].parse::<f64>().ok())
                .filter(|n| n.is_finite())
                .map_or("null".into(), |n| n.to_string())
        };
        let mut rows = vec![];
        for m in &self.measurements {
            let mode = m.mode;
            let value = |x: Option<f64>| x.map_or("null".into(), |v| v.to_string());
            rows.push(format!(r#"    {{
      "kind": "gpu_measurement", "benchmark": {},
      "gpu": {{"name": {}, "uuid": {}, "sm": 70, "multiprocessors": {}, "total_mem_bytes": {}}},
      "driver": {}, "driver_api_version": {}, "tools": {{"emitter": "voltasass-toolchain", "timer": "cuEventElapsedTime"}},
      "kernel_sha256": {}, "weight_layout_hash": null, "baseline_id": null,
      "shape": {{"grid_x": {}, "source_bytes": {}, "in_kernel_iterations": {}}},
      "execution_mode": "eager", "resources": {{"threads": {}, "registers": {}, "shared_bytes": 0}},
      "clock_power_temperature": {{"sample": "post_suite", "sm_mhz": {}, "memory_mhz": {}, "power_w": {}, "power_limit_w": {}, "temperature_c": {}}},
      "timing": {{"warmup": {}, "repeats": {}, "launches_per_sample": {}, "median_us": {}, "p95_us": {}, "samples_us": {:?}}},
      "work": {{"useful_bytes": {}, "actual_HBM_bytes": null, "useful_flops": 0, "executed_flops": 0}},
      "effective_GB_s": {}, "precision_contract": {}, "verified": true
    }}"#,quote(m.name),quote(&self.gpu.name),field(1),self.gpu.multiprocessor_count,self.gpu.total_mem_bytes,field(2),self.driver_api_version,quote(&m.sha256),
                mode.map_or(1,|_|GRID),mode.map_or(0,Mode::size),mode.map_or(0,Mode::iterations),mode.map_or(1,|_|BLOCK),m.registers,
                number(3),number(4),number(5),number(6),number(7),
                WARMUP,m.samples_us.len(),if mode.is_some(){1}else{NOP_BATCH},m.median_us,m.p95_us,m.samples_us,m.useful_bytes,value(m.effective_gbs),
                quote(match mode {None=>"no parameters or outputs",Some(Mode::Copy)=>"bit-exact f32 copy",_=>"per-thread wrapping u32 sum over f32 bits"})));
        }
        format!(
            "{{\n  \"gate\": \"C\",\n  \"measurements\": [\n{}\n  ]\n}}\n",
            rows.join(",\n")
        )
    }
}
