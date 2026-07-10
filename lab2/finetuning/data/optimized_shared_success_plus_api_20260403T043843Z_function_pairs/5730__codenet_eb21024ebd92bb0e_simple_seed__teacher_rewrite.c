/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5730
 * Dataset record id: teacher::codenet_eb21024ebd92bb0e_simple_seed::grounded_direct_v1
 * sample_id: codenet_eb21024ebd92bb0e_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_fp
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
double binary_search_lower_double(const double *arr, int n, double x) {
  int lo = 0;
  int hi = n;
  while (lo < hi) {
    int mid = lo + ((hi - lo) >> 1);
    double v = arr[mid];
    if (v < x) lo = mid + 1;
    else hi = mid;
  }
  return (lo < n) ? arr[lo] : x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double binary_search_lower_double(const double *arr, int n, double x)
{
    if (n <= 0) {
        return x;
    }

    __SIZE_TYPE__ vlmax = __riscv_vsetvlmax_e64m1();
    if (vlmax <= 1) {
        int lo = 0;
        int hi = n;
        while (lo < hi) {
            int mid = lo + ((hi - lo) >> 1);
            double v = arr[mid];
            if (v < x) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return (lo < n) ? arr[lo] : x;
    }

    const int block_size = (int)vlmax;
    const int blocks = (n + block_size - 1) / block_size;

    int lo = 0;
    int hi = blocks;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        int last = (mid + 1) * block_size - 1;
        if (last >= n) {
            last = n - 1;
        }
        double v = arr[last];
        if (v < x) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    if (lo >= blocks) {
        return x;
    }

    const int start = lo * block_size;
    int len = n - start;
    if (len > block_size) {
        len = block_size;
    }

    __SIZE_TYPE__ vl = __riscv_vsetvl_e64m1((__SIZE_TYPE__)len);
    vfloat64m1_t v = __riscv_vle64_v_f64m1(arr + start, vl);
    vbool64_t m_lt = __riscv_vmflt_vf_f64m1_b64(v, x, vl);
    __SIZE_TYPE__ cnt = __riscv_vcpop_m_b64(m_lt, vl);

    int idx = start + (int)cnt;
    return (idx < n) ? arr[idx] : x;
}
