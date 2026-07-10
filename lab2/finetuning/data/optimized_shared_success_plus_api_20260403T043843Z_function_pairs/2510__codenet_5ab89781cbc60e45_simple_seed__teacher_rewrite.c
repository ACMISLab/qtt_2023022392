/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2510
 * Dataset record id: teacher::codenet_5ab89781cbc60e45_simple_seed::grounded_direct_v1
 * sample_id: codenet_5ab89781cbc60e45_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void sink_zero_down_5cols(int *b, int h) {
    for (int j = 0; j + 1 < h; ++j) {
        int p = j * 5;
        int q = p + 5;
        int v0 = b[p + 0], w0 = b[q + 0], s0 = (v0 == 0);
        b[p + 0] = s0 ? w0 : v0;
        b[q + 0] = s0 ? v0 : w0;
        int v1 = b[p + 1], w1 = b[q + 1], s1 = (v1 == 0);
        b[p + 1] = s1 ? w1 : v1;
        b[q + 1] = s1 ? v1 : w1;
        int v2 = b[p + 2], w2 = b[q + 2], s2 = (v2 == 0);
        b[p + 2] = s2 ? w2 : v2;
        b[q + 2] = s2 ? v2 : w2;
        int v3 = b[p + 3], w3 = b[q + 3], s3 = (v3 == 0);
        b[p + 3] = s3 ? w3 : v3;
        b[q + 3] = s3 ? v3 : w3;
        int v4 = b[p + 4], w4 = b[q + 4], s4 = (v4 == 0);
        b[p + 4] = s4 ? w4 : v4;
        b[q + 4] = s4 ? v4 : w4;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sink_zero_down_5cols(int *b, int h)
{
    int32_t *row0 = (int32_t *)b;
    size_t vl = __riscv_vsetvl_e32m1((size_t)5);

    for (int j = 0; j + 1 < h; ++j, row0 += 5) {
        int32_t *row1 = row0 + 5;

        vint32m1_t v0 = __riscv_vle32_v_i32m1(row0, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1(row1, vl);

        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v0, (int32_t)0, vl);

        vint32m1_t out0 = __riscv_vmerge_vvm_i32m1(v0, v1, m, vl);
        vint32m1_t out1 = __riscv_vmerge_vvm_i32m1(v1, v0, m, vl);

        __riscv_vse32_v_i32m1(row0, out0, vl);
        __riscv_vse32_v_i32m1(row1, out1, vl);
    }
}
