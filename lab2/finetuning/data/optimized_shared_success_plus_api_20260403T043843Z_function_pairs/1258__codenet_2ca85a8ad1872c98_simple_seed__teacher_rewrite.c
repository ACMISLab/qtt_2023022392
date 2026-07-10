/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1258
 * Dataset record id: teacher::codenet_2ca85a8ad1872c98_simple_seed::grounded_direct_v1
 * sample_id: codenet_2ca85a8ad1872c98_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int bt(const int *s, int r, int c, int depth) {
    if (depth != r) {
        return 0;
    }

    int sum = 0;
    for (int cj = 0; cj < c; cj++) {
        int cnt_1 = 0;
        int cnt_m1 = 0;
        for (int ri = 0; ri < r; ri++) {
            if (s[ri * c + cj] == 1) {
                cnt_1++;
            } else {
                cnt_m1++;
            }
        }
        sum += (cnt_1 > cnt_m1) ? cnt_1 : cnt_m1;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bt(const int *s, int r, int c, int depth)
{
    if (depth != r) {
        return 0;
    }
    if (r <= 0 || c <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    const vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vlmax);

    vint32m1_t vsum = vzero;

    for (int cj = 0; cj < c; cj += (int)vlmax) {
        const int rem = c - cj;
        const vbool32_t mcol = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

        vint32m1_t vcnt1 = vzero;
        for (int ri = 0; ri < r; ++ri) {
            const int32_t *rowp = (const int32_t *)(s + (size_t)ri * (size_t)c + (size_t)cj);
            const vint32m1_t v = __riscv_vle32_v_i32m1_m(mcol, rowp, vlmax);
            const vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, 1, vlmax);
            const vint32m1_t inc = __riscv_vmerge_vvm_i32m1(vzero, vone, meq, vlmax);
            vcnt1 = __riscv_vadd_vv_i32m1(vcnt1, inc, vlmax);
        }

        const vint32m1_t vother = __riscv_vsub_vv_i32m1(vr, vcnt1, vlmax);
        const vint32m1_t vbest = __riscv_vmax_vv_i32m1(vcnt1, vother, vlmax);
        vsum = __riscv_vadd_vv_i32m1_m(mcol, vsum, vbest, vlmax);
    }

    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int32_t sum = 0;
    const size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&sum, vred, vl1);
    return (int)sum;
}
