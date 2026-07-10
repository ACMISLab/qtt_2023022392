/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4036
 * Dataset record id: teacher::codenet_9b7f0649ec188e07_simple_seed::grounded_direct_v1
 * sample_id: codenet_9b7f0649ec188e07_simple_seed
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
int next(const int *input, int *output, int n) {
    int positive_count = 0;
    for (int i = 0; i < n; ++i) {
        int v = input[i];
        output[i] = v;
        positive_count += (v > 0);
    }
    return positive_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int next(const int *input, int *output, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(input + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(output + i), v, vl);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vcount = __riscv_vadd_vv_i32m1_m(mpos, vcount, vone, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);

    int32_t sum_buf[1];
    __riscv_vse32_v_i32m1(sum_buf, vred, 1);
    return (int)sum_buf[0];
}
