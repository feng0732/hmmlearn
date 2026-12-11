#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cfenv>
#include <limits>
#include <vector>

namespace py = pybind11;
using ssize_t = Py_ssize_t;

namespace {

double logaddexp(double a, double b)
{
  return
    a == -std::numeric_limits<double>::infinity() ? b
    : b == -std::numeric_limits<double>::infinity() ? a
    : std::max(a, b) + std::log1p(std::exp(-std::abs(b - a)));
}

double logsumexp(double const* v, ssize_t n)
{
  auto max = *std::max_element(v, v + n);
  if (std::isinf(max)) {
    return max;
  }
  auto acc = 0.;
  for (auto i = 0; i < n; ++i) {
    acc += std::exp(v[i] - max);
  }
  return std::log(acc) + max;
}

// Per-sequence kernels.  All matrices are row-major and contiguous;
// "ns" is the number of samples in the sequence, "nc" the number of
// components.  These perform exactly the same operations, in the same
// order, as the historical per-sequence entry points, so batched results
// are bit-identical to looping over sequences one at a time.

double forward_log_kernel(
  double const* log_startprob, double const* log_transmat,
  double const* log_frameprob, ssize_t ns, ssize_t nc,
  double* fwd, double* buf)
{
  for (auto i = 0; i < nc; ++i) {
    fwd[i] = log_startprob[i] + log_frameprob[i];
  }
  for (auto t = 1; t < ns; ++t) {
    for (auto j = 0; j < nc; ++j) {
      for (auto i = 0; i < nc; ++i) {
        buf[i] = fwd[(t - 1) * nc + i] + log_transmat[i * nc + j];
      }
      fwd[t * nc + j] = logsumexp(buf, nc) + log_frameprob[t * nc + j];
    }
  }
  return logsumexp(fwd + (ns - 1) * nc, nc);
}

void backward_log_kernel(
  double const* log_transmat, double const* log_frameprob,
  ssize_t ns, ssize_t nc, double* bwd, double* buf)
{
  for (auto i = 0; i < nc; ++i) {
    bwd[(ns - 1) * nc + i] = 0;
  }
  for (auto t = ns - 2; t >= 0; --t) {
    for (auto i = 0; i < nc; ++i) {
      for (auto j = 0; j < nc; ++j) {
        buf[j] = log_transmat[i * nc + j]
                 + log_frameprob[(t + 1) * nc + j]
                 + bwd[(t + 1) * nc + j];
      }
      bwd[t * nc + i] = logsumexp(buf, nc);
    }
  }
}

constexpr double min_sum = 1e-300;

double forward_scaling_kernel(
  double const* startprob, double const* transmat,
  double const* frameprob, ssize_t ns, ssize_t nc,
  double* fwd, double* scaling)
{
  auto log_prob = 0.;
  std::fill_n(fwd, ns * nc, 0);
  for (auto i = 0; i < nc; ++i) {
    fwd[i] = startprob[i] * frameprob[i];
  }
  auto sum = std::accumulate(fwd, fwd + nc, 0.);
  if (sum < min_sum) {
    throw std::range_error{"forward pass failed with underflow; "
                           "consider using implementation='log' instead"};
  }
  auto scale = scaling[0] = 1. / sum;
  log_prob -= std::log(scale);
  for (auto i = 0; i < nc; ++i) {
    fwd[i] *= scale;
  }
  for (auto t = 1; t < ns; ++t) {
    for (auto j = 0; j < nc; ++j) {
      for (auto i = 0; i < nc; ++i) {
        fwd[t * nc + j] += fwd[(t - 1) * nc + i] * transmat[i * nc + j];
      }
      fwd[t * nc + j] *= frameprob[t * nc + j];
    }
    auto sum = std::accumulate(fwd + t * nc, fwd + (t + 1) * nc, 0.);
    if (sum < min_sum) {
      throw std::range_error{"forward pass failed with underflow; "
                             "consider using implementation='log' instead"};
    }
    auto scale = scaling[t] = 1. / sum;
    log_prob -= std::log(scale);
    for (auto j = 0; j < nc; ++j) {
      fwd[t * nc + j] *= scale;
    }
  }
  return log_prob;
}

void backward_scaling_kernel(
  double const* transmat, double const* frameprob, double const* scaling,
  ssize_t ns, ssize_t nc, double* bwd)
{
  std::fill_n(bwd, ns * nc, 0);
  for (auto i = 0; i < nc; ++i) {
    bwd[(ns - 1) * nc + i] = scaling[ns - 1];
  }
  for (auto t = ns - 2; t >= 0; --t) {
    for (auto i = 0; i < nc; ++i) {
      for (auto j = 0; j < nc; ++j) {
        bwd[t * nc + i] += transmat[i * nc + j]
                           * frameprob[(t + 1) * nc + j]
                           * bwd[(t + 1) * nc + j];
      }
      bwd[t * nc + i] *= scaling[t];
    }
  }
}

double viterbi_kernel(
  double const* log_startprob, double const* log_transmat,
  double const* log_frameprob, ssize_t ns, ssize_t nc,
  double* viterbi_lattice, ssize_t* state_sequence)
{
  for (auto i = 0; i < nc; ++i) {
    viterbi_lattice[i] = log_startprob[i] + log_frameprob[i];
  }
  for (auto t = 1; t < ns; ++t) {
    for (auto i = 0; i < nc; ++i) {
      auto max = -std::numeric_limits<double>::infinity();
      for (auto j = 0; j < nc; ++j) {
        max = std::max(max, viterbi_lattice[(t - 1) * nc + j]
                            + log_transmat[j * nc + i]);
      }
      viterbi_lattice[t * nc + i] = max + log_frameprob[t * nc + i];
    }
  }
  auto row = viterbi_lattice + (ns - 1) * nc;
  auto prev = state_sequence[ns - 1] = std::max_element(row, row + nc) - row;
  for (auto t = ns - 2; t >= 0; --t) {
    auto max = std::make_pair(-std::numeric_limits<double>::infinity(), 0);
    for (auto i = 0; i < nc; ++i) {
      max = std::max(max, {viterbi_lattice[t * nc + i]
                           + log_transmat[i * nc + prev], (int)i});
    }
    state_sequence[t] = prev = max.second;
  }
  return viterbi_lattice[(ns - 1) * nc + state_sequence[ns - 1]];
}

void scaling_xi_sum_kernel(
  double const* fwd, double const* transmat, double const* bwd,
  double const* frameprob, ssize_t ns, ssize_t nc, double* xi_sum)
{
  std::fill_n(xi_sum, nc * nc, 0);
  for (auto t = 0; t < ns - 1; ++t) {
    for (auto i = 0; i < nc; ++i) {
      for (auto j = 0; j < nc; ++j) {
        xi_sum[i * nc + j] += fwd[t * nc + i]
                              * transmat[i * nc + j]
                              * frameprob[(t + 1) * nc + j]
                              * bwd[(t + 1) * nc + j];
      }
    }
  }
}

void log_xi_sum_kernel(
  double const* fwd, double const* log_transmat, double const* bwd,
  double const* log_frameprob, ssize_t ns, ssize_t nc, double* log_xi_sum)
{
  auto log_prob = logsumexp(fwd + (ns - 1) * nc, nc);
  std::fill_n(log_xi_sum, nc * nc, -std::numeric_limits<double>::infinity());
  for (auto t = 0; t < ns - 1; ++t) {
    for (auto i = 0; i < nc; ++i) {
      for (auto j = 0; j < nc; ++j) {
        auto log_xi = fwd[t * nc + i]
                      + log_transmat[i * nc + j]
                      + log_frameprob[(t + 1) * nc + j]
                      + bwd[(t + 1) * nc + j]
                      - log_prob;
        log_xi_sum[i * nc + j] = logaddexp(log_xi_sum[i * nc + j], log_xi);
      }
    }
  }
}

using d_array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using i_array = py::array_t<ssize_t, py::array::c_style | py::array::forcecast>;

void check_shapes(ssize_t nc, d_array const& startprob, d_array const& transmat)
{
  if (startprob.ndim() != 1 || startprob.shape(0) != nc
      || transmat.ndim() != 2
      || transmat.shape(0) != nc || transmat.shape(1) != nc) {
    throw std::invalid_argument{"shape mismatch"};
  }
}

// Validate the lengths array and return the number of sequences.
ssize_t check_lengths(i_array const& lengths, ssize_t ns)
{
  if (lengths.ndim() != 1) {
    throw std::invalid_argument{"lengths must be a 1D array"};
  }
  auto total = ssize_t{0};
  for (auto i = 0; i < lengths.shape(0); ++i) {
    if (lengths.data()[i] < 0) {
      throw std::invalid_argument{"lengths must be non-negative"};
    }
    total += lengths.data()[i];
  }
  if (total != ns) {
    throw std::invalid_argument{"lengths do not sum to the number of samples"};
  }
  return lengths.shape(0);
}

}  // namespace

py::array_t<double> log(d_array x_)
{
  auto n = x_.size();
  auto ptr = x_.data();
  auto log = py::array_t<double>{{n}};
  auto log_ptr = log.mutable_data();
  for (auto i = 0; i < n; ++i) {
    *(log_ptr++) = std::log(*(ptr++));
  }
  if (std::fetestexcept(FE_DIVBYZERO)) {
    std::feclearexcept(FE_DIVBYZERO);  // log(0) = -inf, ignore exception.
  }
  return log.reshape(std::vector<ssize_t>(x_.shape(), x_.shape() + x_.ndim()));
}

std::tuple<double, py::array_t<double>, py::array_t<double>> forward_scaling(
  d_array startprob_, d_array transmat_, d_array frameprob_)
{
  auto nc = frameprob_.shape(1), ns = frameprob_.shape(0);
  check_shapes(nc, startprob_, transmat_);
  auto fwdlattice_ = py::array_t<double>{{ns, nc}};
  auto scaling_ = py::array_t<double>{{ns}};
  auto log_prob = forward_scaling_kernel(
    startprob_.data(), transmat_.data(), frameprob_.data(), ns, nc,
    fwdlattice_.mutable_data(), scaling_.mutable_data());
  return {log_prob, fwdlattice_, scaling_};
}

std::tuple<double, py::array_t<double>> forward_log(
  d_array startprob_, d_array transmat_, d_array log_frameprob_)
{
  auto log_startprob_ = log(startprob_);
  auto log_transmat_ = log(transmat_);
  auto nc = log_frameprob_.shape(1), ns = log_frameprob_.shape(0);
  check_shapes(nc, log_startprob_, log_transmat_);
  auto buf = std::vector<double>(nc);
  auto fwdlattice_ = py::array_t<double>{{ns, nc}};
  auto log_prob = forward_log_kernel(
    log_startprob_.data(), log_transmat_.data(), log_frameprob_.data(),
    ns, nc, fwdlattice_.mutable_data(), buf.data());
  return {log_prob, fwdlattice_};
}

py::array_t<double> backward_scaling(
  d_array startprob_, d_array transmat_, d_array frameprob_,
  d_array scaling_)
{
  auto ns = frameprob_.shape(0), nc = frameprob_.shape(1);
  check_shapes(nc, startprob_, transmat_);
  if (scaling_.ndim() != 1 || scaling_.shape(0) != ns) {
    throw std::invalid_argument{"shape mismatch"};
  }
  auto bwdlattice_ = py::array_t<double>{{ns, nc}};
  backward_scaling_kernel(
    transmat_.data(), frameprob_.data(), scaling_.data(), ns, nc,
    bwdlattice_.mutable_data());
  return bwdlattice_;
}

py::array_t<double> backward_log(
  d_array startprob_, d_array transmat_, d_array log_frameprob_)
{
  auto log_startprob_ = log(startprob_);
  auto log_transmat_ = log(transmat_);
  auto ns = log_frameprob_.shape(0), nc = log_frameprob_.shape(1);
  check_shapes(nc, log_startprob_, log_transmat_);
  auto buf = std::vector<double>(nc);
  auto bwdlattice_ = py::array_t<double>{{ns, nc}};
  backward_log_kernel(
    log_transmat_.data(), log_frameprob_.data(), ns, nc,
    bwdlattice_.mutable_data(), buf.data());
  return bwdlattice_;
}

py::array_t<double> compute_scaling_xi_sum(
  d_array fwdlattice_, d_array transmat_, d_array bwdlattice_,
  d_array frameprob_)
{
  auto ns = frameprob_.shape(0), nc = frameprob_.shape(1);
  if (fwdlattice_.ndim() != 2 || fwdlattice_.shape(0) != ns
      || fwdlattice_.shape(1) != nc
      || bwdlattice_.ndim() != 2 || bwdlattice_.shape(0) != ns
      || bwdlattice_.shape(1) != nc
      || transmat_.ndim() != 2
      || transmat_.shape(0) != nc || transmat_.shape(1) != nc) {
    throw std::invalid_argument{"shape mismatch"};
  }
  auto xi_sum_ = py::array_t<double>{{nc, nc}};
  scaling_xi_sum_kernel(
    fwdlattice_.data(), transmat_.data(), bwdlattice_.data(),
    frameprob_.data(), ns, nc, xi_sum_.mutable_data());
  return xi_sum_;
}

py::array_t<double> compute_log_xi_sum(
  d_array fwdlattice_, d_array transmat_, d_array bwdlattice_,
  d_array log_frameprob_)
{
  auto log_transmat_ = log(transmat_);
  auto ns = log_frameprob_.shape(0), nc = log_frameprob_.shape(1);
  if (fwdlattice_.ndim() != 2 || fwdlattice_.shape(0) != ns
      || fwdlattice_.shape(1) != nc
      || bwdlattice_.ndim() != 2 || bwdlattice_.shape(0) != ns
      || bwdlattice_.shape(1) != nc
      || log_transmat_.ndim() != 2
      || log_transmat_.shape(0) != nc || log_transmat_.shape(1) != nc) {
    throw std::invalid_argument{"shape mismatch"};
  }
  auto log_xi_sum_ = py::array_t<double>{{nc, nc}};
  log_xi_sum_kernel(
    fwdlattice_.data(), log_transmat_.data(), bwdlattice_.data(),
    log_frameprob_.data(), ns, nc, log_xi_sum_.mutable_data());
  return log_xi_sum_;
}

std::tuple<double, py::array_t<ssize_t>> viterbi(
  d_array startprob_, d_array transmat_, d_array log_frameprob_)
{
  auto log_startprob_ = log(startprob_);
  auto log_transmat_ = log(transmat_);
  auto ns = log_frameprob_.shape(0), nc = log_frameprob_.shape(1);
  check_shapes(nc, log_startprob_, log_transmat_);
  auto state_sequence_ = py::array_t<ssize_t>{{ns}};
  auto viterbi_lattice = std::vector<double>(ns * nc);
  auto log_prob = viterbi_kernel(
    log_startprob_.data(), log_transmat_.data(), log_frameprob_.data(),
    ns, nc, viterbi_lattice.data(), state_sequence_.mutable_data());
  return {log_prob, state_sequence_};
}

// Batched entry points.  These process many independent sequences
// (concatenated into a single frame array, with per-sequence lengths)
// in one call, eliminating the per-sequence Python/C++ round-trips.
// Each sequence is still treated as independent: its forward/backward
// passes, scaling factors, and Viterbi backtraces start and end at the
// sequence boundaries, exactly as if the sequences had been processed
// one at a time.

std::tuple<double, py::array_t<double>, py::array_t<double>>
forward_scaling_batch(
  d_array startprob_, d_array transmat_, d_array frameprob_,
  i_array lengths_)
{
  auto ns = frameprob_.shape(0), nc = frameprob_.shape(1);
  check_shapes(nc, startprob_, transmat_);
  auto n_seqs = check_lengths(lengths_, ns);
  auto fwdlattice_ = py::array_t<double>{{ns, nc}};
  auto scaling_ = py::array_t<double>{{ns}};
  auto log_prob = 0.;
  {
    py::gil_scoped_release nogil;
    auto offset = ssize_t{0};
    for (auto s = 0; s < n_seqs; ++s) {
      auto len = lengths_.data()[s];
      if (len == 0) {
        continue;
      }
      log_prob += forward_scaling_kernel(
        startprob_.data(), transmat_.data(),
        frameprob_.data() + offset * nc, len, nc,
        fwdlattice_.mutable_data() + offset * nc,
        scaling_.mutable_data() + offset);
      offset += len;
    }
  }
  return {log_prob, fwdlattice_, scaling_};
}

std::tuple<double, py::array_t<double>> forward_log_batch(
  d_array startprob_, d_array transmat_, d_array log_frameprob_,
  i_array lengths_)
{
  auto log_startprob_ = log(startprob_);
  auto log_transmat_ = log(transmat_);
  auto ns = log_frameprob_.shape(0), nc = log_frameprob_.shape(1);
  check_shapes(nc, log_startprob_, log_transmat_);
  auto n_seqs = check_lengths(lengths_, ns);
  auto fwdlattice_ = py::array_t<double>{{ns, nc}};
  auto buf = std::vector<double>(nc);
  auto log_prob = 0.;
  {
    py::gil_scoped_release nogil;
    auto offset = ssize_t{0};
    for (auto s = 0; s < n_seqs; ++s) {
      auto len = lengths_.data()[s];
      if (len == 0) {
        continue;
      }
      log_prob += forward_log_kernel(
        log_startprob_.data(), log_transmat_.data(),
        log_frameprob_.data() + offset * nc, len, nc,
        fwdlattice_.mutable_data() + offset * nc, buf.data());
      offset += len;
    }
  }
  return {log_prob, fwdlattice_};
}

py::array_t<double> backward_scaling_batch(
  d_array startprob_, d_array transmat_, d_array frameprob_,
  d_array scaling_, i_array lengths_)
{
  auto ns = frameprob_.shape(0), nc = frameprob_.shape(1);
  check_shapes(nc, startprob_, transmat_);
  if (scaling_.ndim() != 1 || scaling_.shape(0) != ns) {
    throw std::invalid_argument{"shape mismatch"};
  }
  auto n_seqs = check_lengths(lengths_, ns);
  auto bwdlattice_ = py::array_t<double>{{ns, nc}};
  {
    py::gil_scoped_release nogil;
    auto offset = ssize_t{0};
    for (auto s = 0; s < n_seqs; ++s) {
      auto len = lengths_.data()[s];
      if (len == 0) {
        continue;
      }
      backward_scaling_kernel(
        transmat_.data(), frameprob_.data() + offset * nc,
        scaling_.data() + offset, len, nc,
        bwdlattice_.mutable_data() + offset * nc);
      offset += len;
    }
  }
  return bwdlattice_;
}

py::array_t<double> backward_log_batch(
  d_array startprob_, d_array transmat_, d_array log_frameprob_,
  i_array lengths_)
{
  auto log_startprob_ = log(startprob_);
  auto log_transmat_ = log(transmat_);
  auto ns = log_frameprob_.shape(0), nc = log_frameprob_.shape(1);
  check_shapes(nc, log_startprob_, log_transmat_);
  auto n_seqs = check_lengths(lengths_, ns);
  auto bwdlattice_ = py::array_t<double>{{ns, nc}};
  auto buf = std::vector<double>(nc);
  {
    py::gil_scoped_release nogil;
    auto offset = ssize_t{0};
    for (auto s = 0; s < n_seqs; ++s) {
      auto len = lengths_.data()[s];
      if (len == 0) {
        continue;
      }
      backward_log_kernel(
        log_transmat_.data(), log_frameprob_.data() + offset * nc, len, nc,
        bwdlattice_.mutable_data() + offset * nc, buf.data());
      offset += len;
    }
  }
  return bwdlattice_;
}

py::array_t<double> compute_scaling_xi_sum_batch(
  d_array fwdlattice_, d_array transmat_, d_array bwdlattice_,
  d_array frameprob_, i_array lengths_)
{
  auto ns = frameprob_.shape(0), nc = frameprob_.shape(1);
  if (fwdlattice_.ndim() != 2 || fwdlattice_.shape(0) != ns
      || fwdlattice_.shape(1) != nc
      || bwdlattice_.ndim() != 2 || bwdlattice_.shape(0) != ns
      || bwdlattice_.shape(1) != nc
      || transmat_.ndim() != 2
      || transmat_.shape(0) != nc || transmat_.shape(1) != nc) {
    throw std::invalid_argument{"shape mismatch"};
  }
  auto n_seqs = check_lengths(lengths_, ns);
  auto xi_sum_ = py::array_t<double>{{nc, nc}};
  std::fill_n(xi_sum_.mutable_data(), nc * nc, 0);
  auto buf = std::vector<double>(nc * nc);
  {
    py::gil_scoped_release nogil;
    auto offset = ssize_t{0};
    for (auto s = 0; s < n_seqs; ++s) {
      auto len = lengths_.data()[s];
      if (len == 0) {
        continue;
      }
      scaling_xi_sum_kernel(
        fwdlattice_.data() + offset * nc, transmat_.data(),
        bwdlattice_.data() + offset * nc, frameprob_.data() + offset * nc,
        len, nc, buf.data());
      for (auto i = 0; i < nc * nc; ++i) {
        xi_sum_.mutable_data()[i] += buf[i];
      }
      offset += len;
    }
  }
  return xi_sum_;
}

py::array_t<double> compute_log_xi_sum_batch(
  d_array fwdlattice_, d_array transmat_, d_array bwdlattice_,
  d_array log_frameprob_, i_array lengths_)
{
  auto log_transmat_ = log(transmat_);
  auto ns = log_frameprob_.shape(0), nc = log_frameprob_.shape(1);
  if (fwdlattice_.ndim() != 2 || fwdlattice_.shape(0) != ns
      || fwdlattice_.shape(1) != nc
      || bwdlattice_.ndim() != 2 || bwdlattice_.shape(0) != ns
      || bwdlattice_.shape(1) != nc
      || log_transmat_.ndim() != 2
      || log_transmat_.shape(0) != nc || log_transmat_.shape(1) != nc) {
    throw std::invalid_argument{"shape mismatch"};
  }
  auto n_seqs = check_lengths(lengths_, ns);
  // The returned array is the element-wise sum over sequences of
  // exp(log_xi_sum), accumulated in sequence order, matching the
  // per-sequence Python accumulation exactly.
  auto xi_sum_ = py::array_t<double>{{nc, nc}};
  std::fill_n(xi_sum_.mutable_data(), nc * nc, 0);
  auto buf = std::vector<double>(nc * nc);
  {
    py::gil_scoped_release nogil;
    auto offset = ssize_t{0};
    for (auto s = 0; s < n_seqs; ++s) {
      auto len = lengths_.data()[s];
      if (len == 0) {
        continue;
      }
      log_xi_sum_kernel(
        fwdlattice_.data() + offset * nc, log_transmat_.data(),
        bwdlattice_.data() + offset * nc, log_frameprob_.data() + offset * nc,
        len, nc, buf.data());
      for (auto i = 0; i < nc * nc; ++i) {
        xi_sum_.mutable_data()[i] += std::exp(buf[i]);
      }
      offset += len;
    }
  }
  return xi_sum_;
}

std::tuple<double, py::array_t<ssize_t>> viterbi_batch(
  d_array startprob_, d_array transmat_, d_array log_frameprob_,
  i_array lengths_)
{
  auto log_startprob_ = log(startprob_);
  auto log_transmat_ = log(transmat_);
  auto ns = log_frameprob_.shape(0), nc = log_frameprob_.shape(1);
  check_shapes(nc, log_startprob_, log_transmat_);
  auto n_seqs = check_lengths(lengths_, ns);
  auto state_sequence_ = py::array_t<ssize_t>{{ns}};
  auto max_len = ssize_t{0};
  for (auto s = 0; s < n_seqs; ++s) {
    max_len = std::max(max_len, lengths_.data()[s]);
  }
  auto viterbi_lattice = std::vector<double>(max_len * nc);
  auto log_prob = 0.;
  {
    py::gil_scoped_release nogil;
    auto offset = ssize_t{0};
    for (auto s = 0; s < n_seqs; ++s) {
      auto len = lengths_.data()[s];
      if (len == 0) {
        continue;
      }
      log_prob += viterbi_kernel(
        log_startprob_.data(), log_transmat_.data(),
        log_frameprob_.data() + offset * nc, len, nc,
        viterbi_lattice.data(), state_sequence_.mutable_data() + offset);
      offset += len;
    }
  }
  return {log_prob, state_sequence_};
}

PYBIND11_MODULE(_hmmc, m) {
  m
    .def("forward_scaling", forward_scaling)
    .def("forward_log", forward_log)
    .def("backward_scaling", backward_scaling)
    .def("backward_log", backward_log)
    .def("compute_scaling_xi_sum", compute_scaling_xi_sum)
    .def("compute_log_xi_sum", compute_log_xi_sum)
    .def("viterbi", viterbi)
    .def("forward_scaling_batch", forward_scaling_batch)
    .def("forward_log_batch", forward_log_batch)
    .def("backward_scaling_batch", backward_scaling_batch)
    .def("backward_log_batch", backward_log_batch)
    .def("compute_scaling_xi_sum_batch", compute_scaling_xi_sum_batch)
    .def("compute_log_xi_sum_batch", compute_log_xi_sum_batch)
    .def("viterbi_batch", viterbi_batch)
    ;
}
