/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4621
 * Dataset record id: teacher::codenet_b2c9a836813153b9_variant_b::grounded_direct_v1
 * sample_id: codenet_b2c9a836813153b9_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int block_overlap_score(const int *a, const int *b, int rows, int cols, int stride) {
    if (a == 0 || b == 0 || rows < 2 || cols < 2 || stride < cols) {
        return 0;
    }

    int score = 0;
    for (int r = 0; r < rows - 1; ++r) {
        const int *a0 = a + r * stride;
        const int *a1 = a + (r + 1) * stride;
        const int *b0 = b + r * stride;
        const int *b1 = b + (r + 1) * stride;

        for (int c = 0; c < cols - 1; ++c) {
            int sum_a = a0[c] + a0[c + 1] + a1[c] + a1[c + 1];
            int sum_b = b0[c] + b0[c + 1] + b1[c] + b1[c + 1];

            if (sum_a == sum_b) {
                score += 2;
            } else {
                int match_count = 0;
                if (a0[c] == b0[c]) ++match_count;
                if (a0[c + 1] == b0[c + 1]) ++match_count;
                if (a1[c] == b1[c]) ++match_count;
                if (a1[c + 1] == b1[c + 1]) ++match_count;
                score += match_count;
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_overlap_score(const int *a, const int *b, int rows, int cols, int stride)
{
    if (a == 0 || b == 0 || rows < 2 || cols < 2 || stride < cols) {
        return 0;
    }

    const int count = cols - 1;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows - 1; ++r) {
        const int *a0 = a + (ptrdiff_t)r * (ptrdiff_t)stride;
        const int *a1 = a + (ptrdiff_t)(r + 1) * (ptrdiff_t)stride;
        const int *b0 = b + (ptrdiff_t)r * (ptrdiff_t)stride;
        const int *b1 = b + (ptrdiff_t)(r + 1) * (ptrdiff_t)stride;

        for (int c = 0; c < count; ) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - c));

            const vint32m1_t va0  = __riscv_vle32_v_i32m1((const int32_t *)(a0 + c), vl);
            const vint32m1_t va0n = __riscv_vle32_v_i32m1((const int32_t *)(a0 + c + 1), vl);
            const vint32m1_t va1  = __riscv_vle32_v_i32m1((const int32_t *)(a1 + c), vl);
            const vint32m1_t va1n = __riscv_vle32_v_i32m1((const int32_t *)(a1 + c + 1), vl);

            const vint32m1_t vb0  = __riscv_vle32_v_i32m1((const int32_t *)(b0 + c), vl);
            const vint32m1_t vb0n = __riscv_vle32_v_i32m1((const int32_t *)(b0 + c + 1), vl);
            const vint32m1_t vb1  = __riscv_vle32_v_i32m1((const int32_t *)(b1 + c), vl);
            const vint32m1_t vb1n = __riscv_vle32_v_i32m1((const int32_t *)(b1 + c + 1), vl);

            const vint32m1_t vsa =
                __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(va0, va0n, vl),
                                      __riscv_vadd_vv_i32m1(va1, va1n, vl), vl);
            const vint32m1_t vsb =
                __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vb0, vb0n, vl),
                                      __riscv_vadd_vv_i32m1(vb1, vb1n, vl), vl);

            const vbool32_t m_sumeq = __riscv_vmseq_vv_i32m1_b32(vsa, vsb, vl);

            vint32m1_t vhit = __riscv_vmv_v_x_i32m1(0, vl);
            vhit = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vv_i32m1_b32(va0, vb0, vl), vhit, 1, vl);
            vhit = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vv_i32m1_b32(va0n, vb0n, vl), vhit, 1, vl);
            vhit = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vv_i32m1_b32(va1, vb1, vl), vhit, 1, vl);
            vhit = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vv_i32m1_b32(va1n, vb1n, vl), vhit, 1, vl);

            const vint32m1_t vtwo = __riscv_vmv_v_x_i32m1(2, vl);
            const vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vhit, vtwo, m_sumeq, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

            c += (int)vl;
        }
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t tmp[1];
    const size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(tmp, vred, vl1);
    return (int)tmp[0];
}
