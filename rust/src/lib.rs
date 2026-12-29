//! Monte Carlo paths for one bank's revenue and expense.
//!
//! Each quarter, log growth = average growth + surprise + carry-over * last surprise.
//! This is the ARIMA(0,1,1) model from bank_forecaster/intervals.py, run forward many times
//! with surprises drawn from the past.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

/// Index 0 is revenue and index 1 is expense.
type Pair = [f64; 2];

/// Paths that share one random stream.
const BLOCK: usize = 1000;

struct Model {
    level: Pair,             // log of the latest quarter
    growth: Pair,            // average quarterly growth
    carry_over: Pair,        // share of last quarter's surprise that affects this one
    last_surprise: Pair,     // surprise in the latest quarter
    normal: Vec<Pair>,       // past surprises
    stress: Vec<Pair>,       // surprises from stress quarters
    stress_probability: f64, // chance that a quarter draws from `stress`
    shock: Pair,             // permanent change in log level in the first quarter
    quarters: usize,
}

/// Simulate one path and return its total revenue and total expense.
fn simulate_path(model: &Model, rng: &mut ChaCha8Rng) -> Pair {
    let mut level = model.level;
    let mut previous = model.last_surprise;
    let mut total = [0.0, 0.0];
    for quarter in 0..model.quarters {
        let stressed = rng.random_bool(model.stress_probability);
        let pool = if stressed {
            &model.stress
        } else {
            &model.normal
        };
        // One draw supplies both surprises, so revenue and expense stay linked.
        let surprise = pool[rng.random_range(0..pool.len())];
        for i in 0..2 {
            level[i] += model.growth[i] + surprise[i] + model.carry_over[i] * previous[i];
            if quarter == 0 {
                level[i] += model.shock[i];
            }
            total[i] += level[i].exp();
        }
        previous = surprise;
    }
    total
}

/// Return an array with one row per path: total revenue, total expense.
#[pyfunction]
#[pyo3(signature = (*, level, growth, carry_over, last_surprise, normal, stress,
                    stress_probability, shock, quarters, paths, seed))]
#[allow(clippy::too_many_arguments)]
fn simulate<'py>(
    py: Python<'py>,
    level: Pair,
    growth: Pair,
    carry_over: Pair,
    last_surprise: Pair,
    normal: Vec<Pair>,
    stress: Vec<Pair>,
    stress_probability: f64,
    shock: Pair,
    quarters: usize,
    paths: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if normal.is_empty() || stress.is_empty() {
        return Err(PyValueError::new_err(
            "normal and stress need at least one surprise",
        ));
    }
    if !(0.0..=1.0).contains(&stress_probability) {
        return Err(PyValueError::new_err(
            "stress_probability must be between 0 and 1",
        ));
    }
    if paths == 0 || quarters == 0 {
        return Err(PyValueError::new_err("paths and quarters must be positive"));
    }
    let model = Model {
        level,
        growth,
        carry_over,
        last_surprise,
        normal,
        stress,
        stress_probability,
        shock,
        quarters,
    };
    // Let other Python threads run while Rust uses every core.
    let totals = py.detach(|| {
        let mut totals = vec![[0.0, 0.0]; paths];
        totals
            .par_chunks_mut(BLOCK)
            .enumerate()
            .for_each(|(number, block)| {
                // Each block has its own random stream, so results do not depend on core count.
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                rng.set_stream(number as u64);
                for total in block {
                    *total = simulate_path(&model, &mut rng);
                }
            });
        totals
    });
    Ok(Array2::from(totals).into_pyarray(py))
}

#[pymodule]
fn bank_simulator(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(simulate, module)?)
}
