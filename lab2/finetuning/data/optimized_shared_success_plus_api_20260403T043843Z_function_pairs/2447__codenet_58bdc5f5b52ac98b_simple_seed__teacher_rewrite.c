/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2447
 * Dataset record id: teacher::codenet_58bdc5f5b52ac98b_simple_seed::grounded_direct_v1
 * sample_id: codenet_58bdc5f5b52ac98b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void rvv_seed_segtree_update_affine_double(int n, int k, double a_first, double a_second,
                                          double *restrict node_first,
                                          double *restrict node_second) {
    k += n;
    node_first[k] = a_first;
    node_second[k] = a_second;

    while (k > 1) {
        k = k / 2;
        int l = k * 2;
        int r = l + 1;

        double lf = node_first[l];
        double rf = node_first[r];
        double ls = node_second[l];
        double rs = node_second[r];

        node_first[k] = lf * rf;
        node_second[k] = ls * rf + rs;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_segtree_update_affine_double(int n, int k, double a_first, double a_second, double *restrict node_first, double *restrict node_second)
{
    k += n;
    node_first[k] = a_first;
    node_second[k] = a_second;

    const size_t vl = __riscv_vsetvl_e64m2((size_t)2);

    while (k > 1) {
        k = k / 2;
        int l = k * 2;
        int r = l + 1;

        const double rf = node_first[r];
        const double rs = node_second[r];

        double pair[2];
        pair[0] = node_first[l];
        pair[1] = node_second[l];

        double add[2];
        add[0] = 0.0;
        add[1] = rs;

        const vfloat64m2_t vpair = __riscv_vle64_v_f64m2(pair, vl);
        const vfloat64m2_t vscaled = __riscv_vfmul_vf_f64m2(vpair, rf, vl);
        const vfloat64m2_t vadd = __riscv_vle64_v_f64m2(add, vl);
        const vfloat64m2_t vout = __riscv_vfadd_vv_f64m2(vscaled, vadd, vl);

        double out[2];
        __riscv_vse64_v_f64m2(out, vout, vl);
        node_first[k] = out[0];
        node_second[k] = out[1];
    }
}
