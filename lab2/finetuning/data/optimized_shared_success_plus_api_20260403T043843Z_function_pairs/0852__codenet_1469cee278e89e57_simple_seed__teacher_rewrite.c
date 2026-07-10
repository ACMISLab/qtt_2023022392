/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0852
 * Dataset record id: teacher::codenet_1469cee278e89e57_simple_seed::grounded_direct_v1
 * sample_id: codenet_1469cee278e89e57_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void build_bit_count_table(int *bitCount) {
    for (int i = 0; i < 1024; i++) {
        int c = 0;
        int v = i;
        while (v) {
            c += v & 1;
            v >>= 1;
        }
        bitCount[i] = c;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_bit_count_table(int *bitCount)
{
    for (int i = 0; i < 1024; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(1024 - i));

        vuint32m1_t v = __riscv_vid_v_u32m1(vl);
        v = __riscv_vadd_vx_u32m1(v, (uint32_t)i, vl);

        vuint32m1_t t = __riscv_vsrl_vx_u32m1(v, 1, vl);
        t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
        v = __riscv_vsub_vv_u32m1(v, t, vl);

        t = __riscv_vand_vx_u32m1(v, 0x33333333u, vl);
        vuint32m1_t t2 = __riscv_vsrl_vx_u32m1(v, 2, vl);
        t2 = __riscv_vand_vx_u32m1(t2, 0x33333333u, vl);
        v = __riscv_vadd_vv_u32m1(t, t2, vl);

        t = __riscv_vsrl_vx_u32m1(v, 4, vl);
        v = __riscv_vadd_vv_u32m1(v, t, vl);
        v = __riscv_vand_vx_u32m1(v, 0x0f0f0f0fu, vl);

        t = __riscv_vsrl_vx_u32m1(v, 8, vl);
        v = __riscv_vadd_vv_u32m1(v, t, vl);

        t = __riscv_vsrl_vx_u32m1(v, 16, vl);
        v = __riscv_vadd_vv_u32m1(v, t, vl);

        v = __riscv_vand_vx_u32m1(v, 0x3fu, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(bitCount + i), v, vl);
        i += (int)vl;
    }
}
