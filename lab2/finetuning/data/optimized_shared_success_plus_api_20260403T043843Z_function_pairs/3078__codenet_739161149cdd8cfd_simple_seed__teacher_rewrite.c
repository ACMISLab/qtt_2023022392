/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3078
 * Dataset record id: teacher::codenet_739161149cdd8cfd_simple_seed::grounded_direct_v1
 * sample_id: codenet_739161149cdd8cfd_simple_seed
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
void simple_seed_topA_mean_and_lower_desc_fp(const double *v, int n, int A, double *mean_out, int *first_idx_out) {
    if (!v || !mean_out || !first_idx_out || n <= 0) return;
    int a = A;
    a = (a < 1) ? 1 : a;
    a = (a > n) ? n : a;
    double s = 0.0;
    for (int i = 0; i < a; ++i) s += v[i];
    double kth = v[a - 1];
    int l = 0;
    for (; l < n && v[l] > kth; ++l) {}
    *mean_out = s / (double)a;
    *first_idx_out = l;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_topA_mean_and_lower_desc_fp(const double *v, int n, int A, double *mean_out, int *first_idx_out)
{
    if (!v || !mean_out || !first_idx_out || n <= 0) return;

    int a = A;
    a = (a < 1) ? 1 : a;
    a = (a > n) ? n : a;

    size_t avl = (size_t)a;
    size_t vl = __riscv_vsetvl_e64m1(avl);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vl);

    size_t idx = 0;
    for (; idx + vl <= avl; idx += vl) {
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(v + idx, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vx, vl);
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vl);
    double sumd = __riscv_vfmv_f_s_f64m1_f64(vred);
    for (; idx < avl; ++idx) {
        sumd += v[idx];
    }

    double kth = v[a - 1];
    int l = 0;
    for (; l < n && v[l] > kth; ++l) {}

    *mean_out = sumd / (double)a;
    *first_idx_out = l;
}
