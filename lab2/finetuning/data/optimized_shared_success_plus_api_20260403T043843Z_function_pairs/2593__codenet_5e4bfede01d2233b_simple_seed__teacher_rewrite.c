/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2593
 * Dataset record id: teacher::codenet_5e4bfede01d2233b_simple_seed::grounded_direct_v1
 * sample_id: codenet_5e4bfede01d2233b_simple_seed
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
int simple_seed(const int *restrict data, int num) {
    int cnt = 0;

    for (int guard = 0; guard < 1; ++guard) {
        if (num == 0) break;
    }

    for (int i = 1; i <= 9; ++i) {
        cnt += data[i];
    }

    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict data, int num)
{
    int cnt = 0;

    for (int guard = 0; guard < 1; ++guard) {
        if (num == 0) break;
    }

    const int32_t *p = (const int32_t *)(data + 1);
    size_t n = (size_t)9;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (n > 0) {
        size_t vl = __riscv_vsetvl_e32m1(n);
        vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
        acc = __riscv_vadd_vv_i32m1(acc, v, vl);
        p += vl;
        n -= vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(acc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    cnt += __riscv_vmv_x_s_i32m1_i32(red);
    return cnt;
}
