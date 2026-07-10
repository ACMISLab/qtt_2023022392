/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5835
 * Dataset record id: teacher::codenet_f4b43bd1dc334025_simple_seed::grounded_direct_v1
 * sample_id: codenet_f4b43bd1dc334025_simple_seed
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
double rvv_simple_seed_fp_v1(double *restrict cost, unsigned char *restrict used, int n, int s) {
    double res = 0.0;
    if (n <= 0) return 0.0;

    if ((unsigned)s < (unsigned)n) used[s] = 1u;

    int i = 0;
    while (i < n) {
        unsigned char u = used[i];
        double c = cost[i];
        res += u ? 0.0 : c;
        used[i] = 1u;
        ++i;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_simple_seed_fp_v1(double *restrict cost, unsigned char *restrict used, int n, int s)
{
    if (n <= 0) return 0.0;

    if ((unsigned)s < (unsigned)n) used[s] = 1u;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vacc = vzero;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vuint8mf8_t vu = __riscv_vle8_v_u8mf8((const uint8_t *)(used + i), vl);
        vbool64_t mask_unused = __riscv_vmseq_vx_u8mf8_b64(vu, (uint8_t)0, vl);

        vuint8mf8_t vones = __riscv_vmv_v_x_u8mf8((uint8_t)1, vl);
        __riscv_vse8_v_u8mf8((uint8_t *)(used + i), vones, vl);

        vfloat64m1_t vc = __riscv_vle64_v_f64m1((const double *)(cost + i), vl);
        vfloat64m1_t vsel = __riscv_vmerge_vvm_f64m1(vzero, vc, mask_unused, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vsel, vl);

        i += (int)vl;
    }

    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
