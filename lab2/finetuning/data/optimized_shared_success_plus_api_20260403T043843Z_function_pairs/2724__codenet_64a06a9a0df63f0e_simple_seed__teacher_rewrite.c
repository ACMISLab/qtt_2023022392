/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2724
 * Dataset record id: teacher::codenet_64a06a9a0df63f0e_simple_seed::grounded_direct_v1
 * sample_id: codenet_64a06a9a0df63f0e_simple_seed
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
void split_sum(const int *restrict in, int n, int idx, int *restrict out1, int *restrict out2) {
    int s1 = *out1;
    int s2 = *out2;
    int i;

    for (i = 0; i < idx; ++i) {
        s1 += in[i];
    }
    for (; i < n; ++i) {
        s2 += in[i];
    }

    *out1 = s1;
    *out2 = s2;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void split_sum(const int *restrict in, int n, int idx, int *restrict out1, int *restrict out2)
{
    int32_t s1 = (int32_t)*out1;
    int32_t s2 = (int32_t)*out2;

    int split = idx;
    if (split < 0) split = 0;
    if (split > n) split = n;

    const int32_t *in32 = (const int32_t *)(const void *)in;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t zmax = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    vint32m1_t acc = zmax;
    for (; i < (size_t)split; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)split - i);
        vint32m1_t v = __riscv_vle32_v_i32m1(in32 + i, vl);
        acc = __riscv_vadd_vv_i32m1_tu(acc, acc, v, vl);
        i += vl;
    }
    vint32m1_t s1v = __riscv_vredsum_vs_i32m1_i32m1(acc, zmax, vlmax);
    s1 = (int32_t)(s1 + __riscv_vmv_x_s_i32m1_i32(s1v));

    acc = zmax;
    for (; i < (size_t)n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n - i);
        vint32m1_t v = __riscv_vle32_v_i32m1(in32 + i, vl);
        acc = __riscv_vadd_vv_i32m1_tu(acc, acc, v, vl);
        i += vl;
    }
    vint32m1_t s2v = __riscv_vredsum_vs_i32m1_i32m1(acc, zmax, vlmax);
    s2 = (int32_t)(s2 + __riscv_vmv_x_s_i32m1_i32(s2v));

    *out1 = (int)s1;
    *out2 = (int)s2;
}
