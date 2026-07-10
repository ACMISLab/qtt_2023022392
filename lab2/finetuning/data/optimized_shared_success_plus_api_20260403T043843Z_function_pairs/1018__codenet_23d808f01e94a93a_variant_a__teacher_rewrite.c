/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1018
 * Dataset record id: teacher::codenet_23d808f01e94a93a_variant_a::grounded_direct_v1
 * sample_id: codenet_23d808f01e94a93a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int pairwise_gcd_score(const int *a, const int *b, int *gcd_out, int n, int stride, int cutoff) {
    int i = 0;
    int score = 0;

    if (n <= 0 || stride <= 0) {
        return 0;
    }

    while (i < n) {
        int x = a[i * stride];
        int y = b[i * stride];
        int t;

        if (x < 0) {
            x = -x;
        }
        if (y < 0) {
            y = -y;
        }

        if (x < y) {
            t = x;
            x = y;
            y = t;
        }

        while (y != 0) {
            t = x % y;
            x = y;
            y = t;
        }

        gcd_out[i] = x;

        if (x >= cutoff) {
            score += x;
        } else {
            score -= (cutoff - x);
        }

        i++;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pairwise_gcd_score(const int *a, const int *b, int *gcd_out, int n, int stride, int cutoff)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vscore = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vlse32_v_i32m1(a + i * stride, byte_stride, vl);
        vint32m1_t vy = __riscv_vlse32_v_i32m1(b + i * stride, byte_stride, vl);

        vbool32_t xneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
        vint32m1_t vxneg = __riscv_vsub_vv_i32m1(vzero, vx, vl);
        vx = __riscv_vmerge_vvm_i32m1(vx, vxneg, xneg, vl);

        vbool32_t yneg = __riscv_vmslt_vx_i32m1_b32(vy, 0, vl);
        vint32m1_t vyneg = __riscv_vsub_vv_i32m1(vzero, vy, vl);
        vy = __riscv_vmerge_vvm_i32m1(vy, vyneg, yneg, vl);

        vbool32_t swap = __riscv_vmslt_vv_i32m1_b32(vx, vy, vl);
        vint32m1_t tmp = vx;
        vx = __riscv_vmerge_vvm_i32m1(vx, vy, swap, vl);
        vy = __riscv_vmerge_vvm_i32m1(vy, tmp, swap, vl);

        vbool32_t my = __riscv_vmsne_vx_i32m1_b32(vy, 0, vl);
        while (__riscv_vcpop_m_b32(my, vl) != 0) {
            vint32m1_t vt = __riscv_vrem_vv_i32m1(vx, vy, vl);
            vx = __riscv_vmerge_vvm_i32m1(vx, vy, my, vl);
            vy = __riscv_vmerge_vvm_i32m1(vy, vt, my, vl);
            my = __riscv_vmsne_vx_i32m1_b32(vy, 0, vl);
        }

        __riscv_vse32_v_i32m1(gcd_out + i, vx, vl);

        vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(vx, cutoff, vl);
        vint32m1_t vsub = __riscv_vsub_vx_i32m1(vx, cutoff, vl);
        vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vx, vsub, lt, vl);
        vscore = __riscv_vadd_vv_i32m1(vscore, vdelta, vl);

        i += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vscore, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
